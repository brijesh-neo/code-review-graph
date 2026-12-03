"""Incremental graph update logic.

Detects changed files via git diff, re-parses only changed + impacted files,
and updates the graph accordingly. Also supports CLI invocation for hooks.
"""

from __future__ import annotations

import concurrent.futures
import fnmatch
import hashlib
import json
import logging
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
from collections import deque
from contextlib import contextmanager, nullcontext
from functools import lru_cache, partial, wraps
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, NamedTuple, Optional

from . import install_plan
from .build_state import advance_to_postprocess_pending
from .constants import GIT_TIMEOUT as _GIT_TIMEOUT
from .constants import (
    IMPORT_CONTEXT_DEFERRED,
    IMPORT_CONTEXT_KEY,
    discovery_timeout,
    env_float,
    env_int,
    normalize_file_path,
    read_only_requested,
)
from .csharp_resolver import restore_csharp_references
from .errors import ChangeDiscoveryError, GraphRootMismatchError, GraphStoreError
from .graph import GraphStore
from .locking import WriteLock, write_lock_path
from .relpaths import EXTRA_MODE_KEY, MOVED_FROM_KEY, PATH_MODE_RELATIVE

if TYPE_CHECKING:
    from .parser import CodeParser


def _get_code_parser_cls():
    cls = globals().get("CodeParser")
    if cls is None:
        from .parser import CodeParser

        globals()["CodeParser"] = CodeParser
        return CodeParser
    return cls


def __getattr__(name: str):
    if name == "CodeParser":
        from .parser import CodeParser
        globals()["CodeParser"] = CodeParser
        return CodeParser
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

STORE_BATCH_FILES = 50
_MAX_PARSE_WORKERS = env_int("CRG_PARSE_WORKERS", min(os.cpu_count() or 4, 8))

# Set only while the in-process FastMCP server is using stdio transport.
# This is deliberately separate from ``sys.stdin.isatty()``: CI, cron, and
# redirected CLI builds also have non-TTY stdin, but do not share the MCP
# transport's file-descriptor lifetime problem.
_MCP_STDIO_ACTIVE = False

# Each process-pool worker runs this module in its own process, while each
# thread-pool worker needs isolated parser state.  A thread-local cache covers
# both cases and avoids rebuilding CodeParser (including its grammar probes and
# parser caches) for every file in a parallel build.
_PARSE_WORKER_STATE = threading.local()
# What every parse worker of this build would otherwise compute alike at its
# start (see ``CodeParser.worker_setup``). The pool initializer sets it.
_SHARED_WORKER_SETUP: dict[str, Any] = {}
# Chunks in flight per worker when parse workers share module caches. One
# keeps each chunk's cache entries as fresh as possible; a feeder thread sends
# the next chunk the moment one returns, so workers do not wait for it.
_SHARED_PARSE_WINDOW = 1


def _windows_console_handle(fileno: int) -> bool:
    """Return True when ``fileno`` is a real Windows console.

    On Windows, ``isatty()`` is True for any character device, including the
    ``NUL`` device that ``subprocess`` uses for ``stdin=DEVNULL`` and that
    Node uses for ``stdio: "ignore"``. Only a console handle accepts
    ``GetConsoleMode``, so that call tells the two apart.
    """
    if sys.platform != "win32":
        return False
    # Any failure means "not shown to be a console", which picks threads: a
    # slower build at worst, never a crash. A Python built without ctypes, or
    # a handle too large for ctypes to pass as a C int, must not stop a build.
    try:
        import ctypes
        import msvcrt
    except ImportError:
        return False
    try:
        handle = msvcrt.get_osfhandle(fileno)
        mode = ctypes.c_uint32()
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
    except (AttributeError, OSError, ValueError, ctypes.ArgumentError):
        return False


def _stdin_is_interactive() -> bool:
    """Return True only when stdin is an interactive terminal."""
    try:
        if not sys.stdin.isatty():
            return False
        if sys.platform == "win32":
            return _windows_console_handle(sys.stdin.fileno())
    except (AttributeError, OSError, ValueError):
        return False
    return True


def _select_executor_kind() -> str:
    """Return 'process' or 'thread' for parallel parsing.

    Defaults to ``process`` (the original behavior, fastest on Linux/macOS).
    Auto-switches to ``thread`` for an active MCP stdio server on every
    platform, where ``ProcessPoolExecutor`` workers can inherit the transport
    pipe/socket and prevent EOF shutdown. The older Windows non-TTY fallback
    remains for direct integrations that predate the explicit transport flag
    (issues #46, #136, PR #615). On Windows, stdin redirected from the
    ``NUL`` device counts as non-interactive even though ``isatty()`` is
    True for it, because a caller that kills such a run leaves its pool
    workers behind as orphans.

    Override explicitly with ``CRG_PARSE_EXECUTOR={process,thread}``.

    Tree-sitter parsing in the worker releases the GIL during native
    parsing, so the speedup loss for falling back to threads is small
    (typically <30% on the full-build path) and the trade is worth it
    to avoid the deadlock + zombie process accumulation.
    """
    explicit = os.environ.get("CRG_PARSE_EXECUTOR", "").strip().lower()
    if explicit in ("process", "thread"):
        return explicit
    if _MCP_STDIO_ACTIVE:
        return "thread"
    if sys.platform == "win32" and not _stdin_is_interactive():
        return "thread"
    return "process"


def _make_executor(max_workers: int):
    """Construct the parallel-parse executor selected by [_select_executor_kind]."""
    if _select_executor_kind() == "thread":
        return concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    # The parent probed the grammars this run needs (``_prewarm_parser_probes``);
    # a spawned worker would probe each of them again in a subprocess.
    from .parser import parser_probe_results, seed_parser_probe_results

    return concurrent.futures.ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=seed_parser_probe_results,
        initargs=(parser_probe_results(),),
    )


def _seed_probe_results_when_ready(queue: Any, timeout: float) -> None:
    """Worker initializer: take the parent's probe results once it has them.

    The worker imports its modules while the parent still probes grammars.
    Without results in time it seeds nothing and probes what it needs itself.
    The parent's worker setup (see ``CodeParser.worker_setup``) comes along.
    """
    import queue as queue_mod

    from .parser import seed_parser_probe_results

    try:
        results, setup = queue.get(timeout=timeout)
    except (queue_mod.Empty, OSError, EOFError, ValueError):
        return
    seed_parser_probe_results(results)
    _SHARED_WORKER_SETUP.clear()
    _SHARED_WORKER_SETUP.update(setup or {})


def _shared_worker_setup(parser: Any, rel_paths: list[str]) -> dict[str, Any]:
    """``worker_setup`` of a fresh parser like the workers', or ``{}``."""
    root = getattr(parser, "_repo_root", None)
    if root is None:
        return {}
    try:
        return dict(_get_code_parser_cls()(root).worker_setup(rel_paths))
    except Exception as exc:  # noqa: BLE001 - each worker computes its own instead
        logger.debug("No shared worker setup: %s", exc)
        return {}


def _new_worker_parser(repo_root_str: str) -> Any:
    """A parse worker's parser, seeded with the parent's setup for this repository."""
    parser = _get_code_parser_cls()(Path(repo_root_str))
    if _SHARED_WORKER_SETUP:
        parser.seed_worker_setup(_SHARED_WORKER_SETUP)
    return parser


class _StartedPool:
    """A process pool whose workers start before the files to parse are known.

    Each worker waits in its initializer for the probe results and the shared
    setup (see :func:`_seed_probe_results_when_ready`), so it can import its
    modules while the parent still collects the files. :func:`_probed_executor`
    takes the pool over; a pool nobody took is stopped with :meth:`discard`.
    """

    def __init__(self, max_workers: int, workers: int) -> None:
        import multiprocessing

        from .parser import _parser_load_timeout_seconds

        context = multiprocessing.get_context()
        self.max_workers = max_workers
        self.queue = context.Queue()
        # Every probe this run may start one after another, plus spare time.
        timeout = 2 * _parser_load_timeout_seconds() + 60.0
        self.executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=context,
            initializer=_seed_probe_results_when_ready,
            initargs=(self.queue, timeout),
        )
        try:
            # A pool starts a process per submitted task until it is full.
            for _ in range(workers):
                self.executor.submit(int)
        except BaseException:
            self.discard()
            raise

    def seed(self, results: Any, setup: dict[str, Any]) -> None:
        """Hand every worker the probe results and the shared setup."""
        for _ in range(self.max_workers):
            self.queue.put((results, setup))

    def close_queue(self) -> None:
        # The workers are gone; copies no worker took need not reach the pipe.
        self.queue.cancel_join_thread()
        self.queue.close()

    def discard(self) -> None:
        """Stop a pool that will parse nothing, without waiting for its workers."""
        try:
            for process in list(getattr(self.executor, "_processes", {}).values()):
                process.terminate()
            self.executor.shutdown(wait=False, cancel_futures=True)
        finally:
            self.close_queue()


# A build starts its parse workers while it checks the files when the
# inventory holds at least this many paths, so they are ready sooner.
_EARLY_POOL_MIN_CANDIDATES = 64


def _early_pool(box: list[_StartedPool], candidates: list[str]) -> None:
    """Start the parse pool into *box* if the parallel parse will likely run."""
    if (
        len(candidates) < _EARLY_POOL_MIN_CANDIDATES
        or os.environ.get("CRG_SERIAL_PARSE", "") == "1"
        or _select_executor_kind() != "process"
    ):
        return
    box.append(_StartedPool(_MAX_PARSE_WORKERS, _MAX_PARSE_WORKERS))


@contextmanager
def _probed_executor(
    parser: Any,
    rel_paths: list[str],
    max_workers: int,
    started: _StartedPool | None = None,
) -> Iterator[concurrent.futures.Executor]:
    """Probe the grammars *rel_paths* need, then hand out the parse executor.

    Process workers start before the probe and take its results through a
    queue, so the probe runs while they start up. *started* is a pool whose
    workers are already starting; this takes it over.
    """
    if _select_executor_kind() == "thread" or not rel_paths:
        if started is not None:
            started.discard()
        _prewarm_parser_probes(parser, rel_paths)
        with _make_executor(max_workers) as executor:
            yield executor
        return
    from .parser import parser_probe_results

    pool = started or _StartedPool(max_workers, min(max_workers, len(rel_paths)))
    try:
        with pool.executor as executor:
            # The probe waits on its own child process while this thread
            # works out the setup the workers share.
            failure: list[BaseException] = []

            def probe() -> None:
                try:
                    _prewarm_parser_probes(parser, rel_paths)
                except BaseException as exc:  # re-raised below
                    failure.append(exc)

            prober = threading.Thread(target=probe, name="crg-grammar-probe", daemon=True)
            prober.start()
            setup: dict[str, Any] = {}
            try:
                # While the workers start: what each would compute alike.
                setup = _shared_worker_setup(parser, rel_paths)
            finally:
                prober.join()
                pool.seed(parser_probe_results(), setup)
            if failure:
                raise failure[0]
            yield executor
            # Every result is in: the idle workers exit in the background
            # instead of holding up the store (the exit joins them).
            executor.shutdown(wait=False)
    finally:
        pool.close_queue()

logger = logging.getLogger(__name__)

# How many files a complete graph of this repository holds. Parseable files can
# yield no rows (generic YAML), so the inventory alone cannot say a graph is
# partial. Zero means nothing has confirmed it yet.
VERIFIED_FILE_COUNT_KEY = "verified_file_count"
CPP_IDENTITY_VERSION = "1"
_CPP_IDENTITY_METADATA_KEY = "cpp_identity_version"
CSHARP_IDENTITY_VERSION = "5"  # Namespace/call context, static and generic-arity evidence.
_CSHARP_IDENTITY_METADATA_KEY = "csharp_identity_version"
_CSHARP_PENDING_METADATA_KEY = "csharp_identity_pending_files"
# Nested class members take the full scope chain (#934). A graph built before
# holds leaf-scoped identities for them, and an importer re-parsed with
# unchanged bytes keeps its node rows, so its new edges would name nodes that
# do not exist. Files with nested classes reparse once instead.
NESTED_SCOPE_IDENTITY_VERSION = "1"
_NESTED_SCOPE_METADATA_KEY = "nested_scope_identity_version"
_NESTED_SCOPE_PENDING_KEY = "nested_scope_identity_pending_files"
# Which extraction engine wrote the graph. The native engine's rows may differ
# from the legacy parser's (they gain edges, never lose any), so a graph is
# rebuilt once when the engine that runs is not the one that built it. A graph
# without the key was built by the legacy engine. Set the native version when
# its output first differs from the legacy one, and bump it when it changes;
# None means the native engine stores the legacy graph.
FAST_EXTRACTION_VERSION: str | None = None
_EXTRACTION_ENGINE_KEY = "extraction_engine"
_LEGACY_EXTRACTION_ENGINE = "legacy"


def _running_extraction_engine() -> str:
    """The engine this process extracts with, as stored under the key."""
    from .parser import fast_engine_enabled

    if FAST_EXTRACTION_VERSION is not None and fast_engine_enabled():
        return f"fast:{FAST_EXTRACTION_VERSION}"
    return _LEGACY_EXTRACTION_ENGINE
# Python, C++ and Julia keep their own nested spellings; Ruby already took the
# chain (#1087) and C# has its own gate above.
_NESTED_SCOPE_UNCHANGED_LANGUAGES = ("python", "cpp", "julia", "ruby", "csharp")
_CPP_IDENTITY_PENDING_KEY = "cpp_identity_pending"
_DEPENDENTS_PENDING_KEY = "dependents_reparse_pending"


def _load_pending_paths(store: GraphStore, key: str) -> set[str]:
    """Repo-relative paths a metadata *key* holds for the next update to retry."""
    try:
        files = json.loads(store.get_metadata(key) or "[]")
    except (TypeError, ValueError):
        return set()
    if not isinstance(files, list):
        return set()
    return {
        path for path in files
        if isinstance(path, str)
        and path
        and not Path(path).is_absolute()
        and ".." not in Path(path).parts
    }


def _nested_scope_files(store: GraphStore, repo_root: Path) -> set[str]:
    """Files whose nested class members held leaf-scoped identities before #934."""
    placeholders = ",".join("?" for _ in _NESTED_SCOPE_UNCHANGED_LANGUAGES)
    rows = store._conn.execute(
        "SELECT DISTINCT file_path FROM nodes WHERE kind = 'Class' "  # nosec B608
        f"AND parent_name IS NOT NULL AND language NOT IN ({placeholders})",
        _NESTED_SCOPE_UNCHANGED_LANGUAGES,
    )
    return {
        Path(row[0]).relative_to(repo_root).as_posix()
        for row in rows
        if Path(row[0]).is_relative_to(repo_root)
    }


def _load_dependents_pending(store: GraphStore) -> set[str]:
    """Importers whose forced re-parse failed, for the next update to retry.

    Their seed's new hash is already stored, so nothing else would find them.
    """
    try:
        files = json.loads(store.get_metadata(_DEPENDENTS_PENDING_KEY) or "[]")
    except (TypeError, ValueError):
        return set()
    if not isinstance(files, list):
        return set()
    return {
        path for path in files
        if isinstance(path, str)
        and path
        and not Path(path).is_absolute()
        and ".." not in Path(path).parts
    }


def _load_cpp_identity_pending(store: GraphStore) -> set[str] | None:
    """Load failed paths from a complete attempt of this identity version.

    A missing/older checkpoint must still take the normal full migration path.
    Keep the global version stale until every recorded replacement succeeds.
    """
    try:
        state = json.loads(store.get_metadata(_CPP_IDENTITY_PENDING_KEY) or "null")
    except (TypeError, ValueError):
        return None
    if not isinstance(state, dict) or state.get("version") != CPP_IDENTITY_VERSION:
        return None
    files = state.get("files")
    if not isinstance(files, list) or any(
        not isinstance(path, str)
        or not path
        or Path(path).is_absolute()
        or ".." in Path(path).parts
        for path in files
    ):
        return None
    return set(files)


def _store_cpp_identity_pending(store: GraphStore, files: set[str]) -> None:
    # Publish completion before clearing retry state: interruption can cause
    # an extra retry, but cannot leave a stale version with no pending paths.
    if not files:
        store.set_metadata(_CPP_IDENTITY_METADATA_KEY, CPP_IDENTITY_VERSION)
    store.set_metadata(
        _CPP_IDENTITY_PENDING_KEY,
        json.dumps({"version": CPP_IDENTITY_VERSION, "files": sorted(files)}),
    )


def _run_python_resolver(store: GraphStore) -> Optional[dict]:
    """Run repository-wide Python import resolution without failing a build."""
    try:
        from .python_resolver import resolve_python_imports
        return resolve_python_imports(store)
    except Exception as exc:  # noqa: BLE001 - best-effort post-pass
        logger.warning("Python import resolver failed: %s", exc)
        return None


def _run_rescript_resolver(store: GraphStore) -> Optional[dict]:
    """Run the ReScript cross-module resolver, swallowing any failure so
    build never fails because of it. Returns stats or None on error.
    """
    try:
        from .rescript_resolver import resolve_rescript_cross_module
        return resolve_rescript_cross_module(store)
    except Exception as exc:  # noqa: BLE001 - best-effort post-pass
        logger.warning("ReScript cross-module resolver failed: %s", exc)
        return None


def _run_spring_resolver(store: GraphStore) -> Optional[dict]:
    """Run the Spring DI call resolver, swallowing any failure so
    build never fails because of it. Returns stats or None on error.
    """
    try:
        from .spring_resolver import resolve_spring_di_calls
        return resolve_spring_di_calls(store)
    except Exception as exc:  # noqa: BLE001 - best-effort post-pass
        logger.warning("Spring DI resolver failed: %s", exc)
        return None


def _run_aop_resolver(store: GraphStore) -> Optional[dict]:
    """Run the Spring AOP advice-to-target call resolver, swallowing any
    failure so build never fails because of it. Returns stats or None on error.
    """
    try:
        from .aop_resolver import resolve_aop_advice
        return resolve_aop_advice(store)
    except Exception as exc:  # noqa: BLE001 - best-effort post-pass
        logger.warning("AOP resolver failed: %s", exc)
        return None


def _run_spring_event_resolver(store: GraphStore) -> Optional[dict]:
    """Run the Spring application-event resolver without failing a build."""
    try:
        from .event_resolver import resolve_spring_events
        return resolve_spring_events(store)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Spring event resolver failed: %s", exc)
        return None


def _run_temporal_resolver(store: GraphStore) -> Optional[dict]:
    """Run the Temporal workflow/activity call resolver, swallowing any failure so
    build never fails because of it. Returns stats or None on error.
    """
    try:
        from .temporal_resolver import resolve_temporal_calls
        return resolve_temporal_calls(store)
    except Exception as exc:  # noqa: BLE001 - best-effort post-pass
        logger.warning("Temporal resolver failed: %s", exc)
        return None


def _run_hcl_resolver(store: GraphStore) -> Optional[dict]:
    """Run Terraform module-scope resolution without failing a build."""
    try:
        from .hcl_resolver import resolve_hcl_module_references
        return resolve_hcl_module_references(store)
    except Exception as exc:  # noqa: BLE001 - best-effort post-pass
        logger.warning("Terraform/HCL resolver failed: %s", exc)
        return None


def _run_scoped_resolver(store: GraphStore, repo_root: Path) -> Optional[dict]:
    """Resolve static/scoped ``Class::method`` calls without failing a build."""
    try:
        from .scoped_resolver import resolve_scoped_calls
        return resolve_scoped_calls(store, repo_root)
    except Exception as exc:  # noqa: BLE001 - best-effort post-pass
        logger.warning("Scoped call resolver failed: %s", exc)
        return None


def _enrichment_skip_reason(enrich: Optional[bool]) -> Optional[str]:
    """Why the Jedi step does not run, or ``None`` when it was asked for.

    Opt-in: Jedi costs about a second per Python file, so having the
    ``enrichment`` extra installed (``[all]`` pulls it in) is not a request.
    *enrich* (CLI ``--enrich``) asks for it; ``None`` falls back to
    ``CRG_ENABLE_ENRICHMENT=1``. ``CRG_DISABLE_ENRICHMENT=1`` overrides both.
    """
    if os.environ.get("CRG_DISABLE_ENRICHMENT", "") == "1":
        return "disabled via CRG_DISABLE_ENRICHMENT"
    if enrich is None:
        enrich = os.environ.get("CRG_ENABLE_ENRICHMENT", "") == "1"
    return None if enrich else "not requested"


def _run_jedi_enrichment(
    store: GraphStore,
    repo_root: Path,
    files: Optional[list[str]] = None,
    enrich: Optional[bool] = None,
) -> Optional[dict]:
    """Run post-build Jedi call-resolution enrichment (optional extra).

    Resolves ``receiver.method()`` calls on lowercase receivers with Jedi.
    Runs only when asked for (see :func:`_enrichment_skip_reason`); otherwise
    Jedi is not even imported and the graph is exactly what it would be
    without this step. Best-effort like the other resolvers: skipped when
    the ``[enrichment]`` extra (jedi) is not installed and never fails a
    build.

    *files* limits the scan to those files (see ``enrich_jedi_calls``);
    ``None`` scans every Python file.
    """
    reason = _enrichment_skip_reason(enrich)
    if reason is not None:
        return {"skipped": True, "reason": reason}
    try:
        from .jedi_resolver import enrich_jedi_calls
        return enrich_jedi_calls(store, repo_root, files=files)
    except Exception as exc:  # noqa: BLE001 - best-effort post-pass
        logger.warning("Jedi enrichment failed: %s", exc)
        return None


def _refresh_target_resolution(store: GraphStore) -> None:
    """Reclassify CALLS/REFERENCES targets after the cross-file resolvers.

    The resolvers above rewrite bare targets into qualified ones, so this has
    to run last. A failure here costs the query layer its stored certainty
    column, which every read falls back from safely, so it must never fail a
    build.
    """
    try:
        store.refresh_target_resolution()
    except Exception as exc:  # noqa: BLE001 - best-effort post-pass
        logger.warning("Target-resolution refresh failed: %s", exc)


# Default ignore patterns (in addition to .gitignore).
#
# ``**/<dir>/**`` patterns are safe-anywhere directory exclusions.  A leading
# slash anchors a pattern to the repository root, which prevents ambiguous
# output names such as ``build`` and ``dist`` from hiding nested source
# directories.  See: #91 and PR #92.
DEFAULT_IGNORE_PATTERNS = [
    "**/.code-review-graph/**",
    "**/node_modules/**",
    "**/.git/**",
    "**/.svn/**",
    "**/__pycache__/**",
    "*.pyc",
    "**/.venv/**",
    "**/venv/**",
    "/dist/**",
    "/build/**",
    "/.next/**",
    "/.nuxt/**",
    "/target/**",
    "/bin/**",
    "/obj/**",
    # PHP / Laravel / Composer
    "**/vendor/**",
    "/storage/**",
    "/bootstrap/cache/**",
    "/public/build/**",
    # Ruby / Bundler
    "**/.bundle/**",
    # Java / Kotlin / Gradle
    "**/.gradle/**",
    "*.jar",
    # Dart / Flutter
    "**/.dart_tool/**",
    "**/.pub-cache/**",
    # AWS CDK
    "**/cdk.out/**",
    # General
    "/coverage/**",
    "**/.cache/**",
    "/.tmp/**",
    "/tmp/**",  # nosec B108 -- repo-relative ignore glob, not a temp-file path
    "*.min.js",
    "*.min.css",
    "*.map",
    "*.lock",
    "package-lock.json",
    "**/package-lock.json",
    "npm-shrinkwrap.json",
    "**/npm-shrinkwrap.json",
    "*.lock.json",
    "project.assets.json",
    "**/project.assets.json",
    "*.min.json",
    "pnpm-lock.yaml",
    "**/pnpm-lock.yaml",
    "yarn.lock",
    "*.db",
    "*.sqlite",
    "*.db-journal",
    "*.db-wal",
]

# Build-output directories that ``DEFAULT_IGNORE_PATTERNS`` only anchors at the
# repository root.  A nested copy is ignored as well, but only when a sibling
# manifest proves the directory is that module's build output — ``moduleA/pom.xml``
# next to ``moduleA/target/``.  Without that evidence the nested directory keeps
# being parsed and watched, so the root anchoring from #91/#92 still protects
# everyone whose nested ``build/`` or ``dist/`` holds real sources.  See: #811.
NESTED_OUTPUT_DIR_MARKERS: dict[str, frozenset[str]] = {
    "vendor": frozenset({
        "composer.json",
        "go.mod",
        "go.work",
        "Gemfile",
        "Rakefile",
        "Cargo.toml",
    }),
    "target": frozenset({"pom.xml", "Cargo.toml", "build.sbt"}),
    "build": frozenset({
        "build.gradle",
        "build.gradle.kts",
        "settings.gradle",
        "settings.gradle.kts",
    }),
    ".next": frozenset({
        "next.config.js",
        "next.config.mjs",
        "next.config.cjs",
        "next.config.ts",
    }),
    ".nuxt": frozenset({"nuxt.config.js", "nuxt.config.mjs", "nuxt.config.ts"}),
}

# Bounds for the nested build-output scan.  The scan only lists directories
# (no file stats), stops at ``CRG_MODULE_SCAN_DEPTH`` levels, never descends
# into an already-ignored tree, and its result is cached per repository so
# incremental updates never pay for it twice inside the TTL.
_MODULE_SCAN_DEPTH = env_int("CRG_MODULE_SCAN_DEPTH", 3)
_MODULE_SCAN_MAX_DIRS = env_int("CRG_MODULE_SCAN_MAX_DIRS", 2000)
_MAX_NESTED_OUTPUT_PATTERNS = 200
_NESTED_IGNORE_TTL_SECONDS = env_float("CRG_NESTED_IGNORE_TTL", 300.0)

_nested_ignore_cache: dict[
    tuple[str, tuple[str, ...], tuple[str, ...]], tuple[float, list[str]]
] = {}
_nested_ignore_lock = threading.Lock()


def find_svn_root(start: Path | None = None) -> Optional[Path]:
    """Walk up from start to find the SVN working copy root.

    For SVN 1.7+, there is a single ``.svn`` at the WC root.
    For older SVN, every directory has ``.svn`` — we return the topmost one
    found so that the WC root is correctly identified.
    """
    current = start or Path.cwd()
    candidate: Optional[Path] = None
    while current != current.parent:
        if (current / ".svn").exists():
            candidate = current
        current = current.parent
    if (current / ".svn").exists():
        candidate = current
    return candidate


def find_repo_root(
    start: Path | None = None,
    stop_at: Path | None = None,
) -> Optional[Path]:
    """Walk up from ``start`` to find the nearest ``.git`` directory or SVN working copy root.

    Args:
        start: Starting directory.  Defaults to ``Path.cwd()``.
        stop_at: Optional boundary — if provided, the walk examines
            ``stop_at`` for a ``.git`` directory and then stops without
            crossing above it.  Useful for tests that create a synthetic
            repo under ``tmp_path`` (so the walk does not accidentally
            climb into a developer's home-directory dotfiles repo) and
            for any production caller that wants to bound the ancestor
            walk — e.g. multi-repo orchestrators, CI containers with
            bind-mounted volumes, embedded sandboxes.  See #241.

    Returns:
        The first ancestor containing ``.git`` or an SVN working copy,
        or ``None`` if no ancestor up to and including ``stop_at`` (when
        set) or the filesystem root (when ``stop_at is None``) contains one.
    """
    current = start or Path.cwd()
    while current != current.parent:
        if (current / ".git").exists():
            return current
        if stop_at is not None and current == stop_at:
            return None
        current = current.parent
    if (current / ".git").exists():
        return current
    # No Git root found — try SVN
    return find_svn_root(start)


def detect_vcs(root: Path) -> str:
    """Return the nearest Git or SVN working copy containing *root*."""
    current = root
    while True:
        if (current / ".git").exists():
            return "git"
        if (current / ".svn").exists():
            return "svn"
        if current == current.parent:
            break
        current = current.parent
    return "none"


def _git_worktree_prefix(repo_root: Path) -> str:
    """Return the path from the Git root to a requested subproject root."""
    requested_root = Path(repo_root).expanduser().resolve()
    current = requested_root
    while True:
        if (current / ".git").exists():
            if current == requested_root:
                return ""
            return requested_root.relative_to(current).as_posix()
        if current == current.parent:
            return ""
        current = current.parent


def find_project_root(
    start: Path | None = None,
    stop_at: Path | None = None,
) -> Path:
    """Find the project root.

    Resolution order (highest precedence first):

    1. ``CRG_REPO_ROOT`` environment variable — explicit override for
       anyone scripting the CLI from outside the repo (CI jobs, daemons,
       multi-repo orchestrators). See: #155
    2. Git repository root via :func:`find_repo_root` from ``start``,
       honoring ``stop_at`` if provided.
    3. ``start`` itself (or cwd if no start given).

    ``stop_at`` is forwarded to :func:`find_repo_root` so callers that
    want to bound the ancestor walk (typically tests; see #241) can do so
    without having to call ``find_repo_root`` directly.
    """
    env_override = os.environ.get("CRG_REPO_ROOT", "").strip()
    if env_override:
        p = Path(env_override).expanduser().resolve()
        if p.exists():
            return p
    root = find_repo_root(start, stop_at=stop_at)
    if root:
        return root
    return start or Path.cwd()


def _write_data_dir_gitignore(data_dir: Path) -> None:
    """Write .gitignore file in data directory if it doesn't exist.

    The gitignore contains a single '*' to prevent accidental commits.
    """
    inner_gitignore = data_dir / ".gitignore"
    if not inner_gitignore.exists():
        try:
            # `encoding="utf-8"` is REQUIRED — the em-dash in the header is
            # U+2014 which falls outside cp1252.  On Windows, calling
            # write_text without an encoding silently uses the system default
            # codepage, producing a file that subsequently fails to decode as
            # UTF-8 (see issue #239).
            inner_gitignore.write_text(
                "# Auto-generated by code-review-graph — do not commit database files.\n"
                "# The graph.db contains absolute paths and code structure metadata.\n"
                "*\n",
                encoding="utf-8",
            )
        except OSError:
            # Data dir might be read-only (rare); that's OK, it's a best-effort guard.
            pass


def _create_data_dir(data_dir: Path) -> None:
    """Create the data directory, or say why it could not be created.

    ``GraphStore`` already reports a directory it cannot *write* to as one
    ``Error: ...`` line naming ``CRG_DATA_DIR``. A directory that cannot be
    *created* is the same failure one step earlier, and reached the user as a
    ``PermissionError`` traceback out of ``pathlib.mkdir`` because it happens
    while the path is still being resolved, before any store exists.
    """
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise GraphStoreError(
            f"cannot create the graph data directory at {data_dir} ({exc}). "
            f"Check the permissions on {data_dir.parent}, or set CRG_DATA_DIR "
            "to a writable directory."
        ) from exc
    _write_data_dir_gitignore(data_dir)


def get_data_dir(repo_root: Path, *, create: bool = True) -> Path:
    """Return the directory where this project's graph data lives.

    Resolution priority:
    1. Registry entry for this repo (set via --data-dir)
    2. CRG_DATA_DIR environment variable (global override)
    3. Default: <repo>/.code-review-graph/

    A missing registered directory is ignored when a local graph.db already
    exists, so an expired temporary relocation cannot strand that graph.

    By default, ``<repo_root>/.code-review-graph``. If the
    ``CRG_DATA_DIR`` environment variable is set, it is used verbatim
    instead — letting you keep graphs outside the working tree (useful
    for ephemeral workspaces, Docker volumes, or shared caches). See: #155

    By default the directory is created if it does not already exist; an
    inner ``.gitignore`` (with ``*``) is written so any accidentally-nested
    files never get committed. Both are idempotent. Pass ``create=False``
    when resolving the path for a read-only existence check.
    """
    # Check registry first
    try:
        from .registry import Registry, default_registry_path

        # Registry construction creates its parent directory. A read-only
        # lookup must skip it entirely when no registry file exists.
        if create or default_registry_path().is_file():
            registry_data_dir = Registry().get_data_dir_for_repo(str(repo_root))
            if registry_data_dir:
                data_dir = Path(registry_data_dir).resolve()
                local_dir = repo_root / ".code-review-graph"
                if not data_dir.exists() and (local_dir / "graph.db").is_file():
                    logger.warning(
                        "Registered graph directory %s is missing; falling back to "
                        "normal resolution (local graph: %s).",
                        data_dir, local_dir,
                    )
                else:
                    if create:
                        _create_data_dir(data_dir)
                    return data_dir
    except Exception as exc:
        # If registry lookup fails, log and fall through to other methods
        logger.debug("Registry lookup failed for %s: %s", repo_root, exc)

    # Check environment variable
    env_override = os.environ.get("CRG_DATA_DIR", "").strip()
    if env_override:
        data_dir = Path(env_override).expanduser().resolve()
    else:
        data_dir = repo_root / ".code-review-graph"

    if create:
        _create_data_dir(data_dir)

    return data_dir


def get_db_path(repo_root: Path, *, read_only: bool = False) -> Path:
    """Determine the database path for a repository.

    Respects ``CRG_DATA_DIR`` (see :func:`get_data_dir`). Migrates a
    legacy top-level ``.code-review-graph.db`` file into the new
    directory when it exists (WAL/SHM side-files are discarded). Pass
    ``read_only=True`` to resolve the current path without creating a data
    directory, migrating a legacy database, or deleting side-files.
    """
    forced_read_only = read_only_requested()
    no_writes = read_only or forced_read_only
    crg_dir = get_data_dir(repo_root, create=not no_writes)
    new_db = crg_dir / "graph.db"

    if no_writes:
        legacy_db = repo_root / ".code-review-graph.db"
        default_dir = repo_root / ".code-review-graph"
        if (
            forced_read_only
            and not new_db.exists()
            and legacy_db.is_file()
            and crg_dir.resolve() == default_dir.resolve()
        ):
            return legacy_db
        return new_db

    _prepare_db_path(repo_root, new_db)
    return new_db


def _prepare_db_path(repo_root: Path, new_db: Path) -> None:
    """Prepare an already resolved database path, under the writer's lock."""
    _create_data_dir(new_db.parent)

    # Migrate legacy database if present (only meaningful when the
    # legacy file sits at the repo root — if CRG_DATA_DIR is set we
    # skip the migration because there's no relationship between the
    # legacy location and the new one).
    legacy_db = repo_root / ".code-review-graph.db"
    if legacy_db.exists() and not new_db.exists():
        legacy_db.rename(new_db)
    # Discard stale WAL/SHM side-files from the old location
    for suffix in ("-wal", "-shm", "-journal"):
        side = repo_root / f".code-review-graph.db{suffix}"
        if side.exists():
            side.unlink()


def ensure_repo_gitignore_excludes_crg(repo_root: Path) -> str:
    """Ensure repo-level .gitignore excludes ``.code-review-graph/``.

    Returns one of:
    - ``created``: .gitignore was created with the entry
    - ``updated``: entry was appended to existing .gitignore
    - ``already-present``: no changes were needed
    """
    gitignore_path = repo_root / ".gitignore"
    existing = (
        install_plan.read_text(gitignore_path, encoding="utf-8")
        if install_plan.exists(gitignore_path)
        else ""
    )

    for raw_line in existing.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line == ".code-review-graph" or line.startswith(".code-review-graph/"):
            return "already-present"

    block = "# Added by code-review-graph\n.code-review-graph/\n"
    prefix = "\n" if existing and not existing.endswith("\n") else ""
    install_plan.write_text(gitignore_path, existing + prefix + block)

    if existing:
        return "updated"
    return "created"


def _load_ignore_patterns(repo_root: Path) -> list[str]:
    """Load ignore patterns from .code-review-graphignore file.

    A line starting with ``!`` keeps a path out of the automatic nested
    build-output detection (see :data:`NESTED_OUTPUT_DIR_MARKERS`); it does not
    negate the explicit patterns, which keep their existing meaning.
    The default vendor exclusion applies to Composer, Go, Ruby and Cargo projects
    identified by root manifests. Nested manifests exclude their sibling
    vendor/ directory; other repositories can explicitly ignore vendor/.
    """
    vendor_dependencies = any(
        (repo_root / manifest).is_file() for manifest in NESTED_OUTPUT_DIR_MARKERS["vendor"]
    ) or any(path.is_file() for path in repo_root.glob("*.gemspec"))
    patterns = [
        pattern for pattern in DEFAULT_IGNORE_PATTERNS
        if pattern != "**/vendor/**" or vendor_dependencies
    ]
    keep: list[str] = []
    ignore_file = repo_root / ".code-review-graphignore"
    if ignore_file.exists():
        for line in ignore_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                if line.startswith("!"):
                    keep.append(line[1:].strip().strip("/"))
                    continue
                # Directory names without a slash match at any depth, as in
                # .gitignore. A leading slash remains an explicit root anchor.
                if line.endswith("/"):
                    prefix = line[:-1]
                    if prefix.startswith("/") or "/" in prefix:
                        line = f"{prefix}/**"
                    else:
                        line = f"**/{prefix}/**"
                elif line.endswith("/**") and not line.startswith(("/", "**/")):
                    prefix = line[:-3]
                    if "/" in prefix:
                        line = f"/{line}"
                    else:
                        line = f"**/{line}"
                if line:
                    patterns.append(line)
    patterns.extend(_nested_output_ignore_patterns(repo_root, patterns, tuple(keep)))
    return patterns


def _relative_posix(path: Path, root: Path) -> str:
    """``path.relative_to(root).as_posix()``, raising ``ValueError`` alike.

    ``str`` of a path is already normalised, so on POSIX a path below *root*
    is spelled as *root*, a slash and the rest; anything else is left to
    pathlib.
    """
    if os.name == "posix":
        text, base = str(path), str(root)
        if base != "/" and text.startswith(base) and text[len(base):len(base) + 1] == "/":
            return text[len(base) + 1:]
    return path.relative_to(root).as_posix()


class _IgnoreMatcher(NamedTuple):
    segments: frozenset[str]
    prefixes: tuple[tuple[str, ...], ...]
    globs: tuple[str, ...]
    glob_match: Callable[[str], Any] | None


@lru_cache(maxsize=64)
def _ignore_matcher(patterns: tuple[str, ...]) -> _IgnoreMatcher:
    """*patterns* sorted by kind once, for :func:`_should_ignore`."""
    segments: set[str] = set()
    prefixes: list[tuple[str, ...]] = []
    globs: list[str] = []
    for pattern in patterns:
        anchored = pattern.startswith("/")
        candidate = pattern[1:] if anchored else pattern

        if candidate.startswith("**/") and candidate.endswith("/**"):
            segment = candidate[3:-3]
            if segment:
                segments.add(segment)
            continue

        if candidate.endswith("/**"):
            prefix = tuple(part for part in candidate[:-3].split("/") if part)
            if not prefix:
                continue
            if anchored or len(prefix) > 1:
                prefixes.append(prefix)
            else:
                segments.add(prefix[0])
            continue

        globs.append(candidate)
    # ``fnmatch`` matches each translated pattern whole; on POSIX it does not
    # change the case or the separators, so one alternation answers for all.
    glob_match = None
    if globs and os.name == "posix":
        glob_match = re.compile(
            "|".join(f"(?:{fnmatch.translate(glob)})" for glob in globs)
        ).match
    return _IgnoreMatcher(frozenset(segments), tuple(prefixes), tuple(globs), glob_match)


def _should_ignore(path: str, patterns: list[str]) -> bool:
    """Check if a path matches any ignore pattern.

    ``**/<dir>/**`` and unanchored single-directory patterns match at any
    depth. A leading slash anchors a pattern to the repository root.
    """
    matcher = _ignore_matcher(tuple(patterns))
    normalized = path.replace("\\", "/").lstrip("/")
    split = normalized.split("/")
    parts = (
        tuple(split) if "" not in split and "." not in split
        else PurePosixPath(normalized).parts
    )
    if matcher.segments and not matcher.segments.isdisjoint(parts):
        return True
    for prefix in matcher.prefixes:
        if parts[: len(prefix)] == prefix:
            return True
    if matcher.glob_match is not None:
        return matcher.glob_match(normalized) is not None
    return any(fnmatch.fnmatch(normalized, glob) for glob in matcher.globs)


def _child_directories(directory: Path) -> list[tuple[str, bool]]:
    """List ``directory`` once, returning ``(name, is_dir)`` for its entries.

    Symlinked directories are reported as non-directories so no walk follows
    them out of the repository.  Returns an empty list for anything that
    cannot be listed — an unreadable directory is not worth a failed watch.
    """
    try:
        with os.scandir(directory) as entries:
            listing: list[tuple[str, bool]] = []
            for entry in entries:
                try:
                    listing.append((entry.name, entry.is_dir(follow_symlinks=False)))
                except OSError:  # pragma: no cover - vanished mid-scan
                    continue
    except OSError as exc:
        logger.debug("Cannot list %s: %s", directory, exc)
        return []
    listing.sort()
    return listing


def _scan_nested_output_dirs(
    repo_root: Path,
    base_patterns: list[str],
    max_depth: int = _MODULE_SCAN_DEPTH,
    max_dirs: int = _MODULE_SCAN_MAX_DIRS,
) -> list[str]:
    """Find nested build-output directories that a sibling manifest confirms.

    Returns root-anchored ignore patterns such as ``/moduleA/target/**``.  The
    walk lists directories only, skips trees the base patterns already ignore,
    and is bounded by *max_depth* and *max_dirs*.
    """
    patterns: list[str] = []
    queue: list[tuple[Path, int]] = [(repo_root, 0)]
    visited = 0
    while queue:
        directory, depth = queue.pop()
        visited += 1
        if visited > max_dirs:
            logger.debug("Nested output scan hit the %d directory cap", max_dirs)
            break
        listing = _child_directories(directory)
        subdirectories = {name for name, is_dir in listing if is_dir}
        file_names = {name for name, is_dir in listing if not is_dir}
        flagged: set[str] = set()
        if depth > 0:
            for output_dir, markers in NESTED_OUTPUT_DIR_MARKERS.items():
                # A watch can start before the first build creates its output.
                # Reserve that path now, without rescanning on each file event.
                has_marker = bool(file_names & markers) or (
                    output_dir == "vendor" and any(name.endswith(".gemspec") for name in file_names)
                )
                if has_marker and output_dir not in file_names:
                    relative = (directory / output_dir).relative_to(repo_root).as_posix()
                    patterns.append(f"/{relative}/**")
                    flagged.add(output_dir)
                    if len(patterns) >= _MAX_NESTED_OUTPUT_PATTERNS:
                        logger.debug("Nested output scan hit the pattern cap")
                        return patterns
        if depth >= max_depth:
            continue
        for name in subdirectories:
            if name in flagged:
                continue
            child = directory / name
            if _should_ignore(child.relative_to(repo_root).as_posix(), base_patterns):
                continue
            queue.append((child, depth + 1))
    return patterns


def _nested_output_ignore_patterns(
    repo_root: Path,
    base_patterns: list[str],
    keep: tuple[str, ...] = (),
) -> list[str]:
    """Cached wrapper around :func:`_scan_nested_output_dirs`.

    The result is reused for ``_NESTED_IGNORE_TTL_SECONDS`` so a long-running
    watch pays for the scan once, not on every incremental update, while a
    module added later is still picked up without a restart.  Set
    ``CRG_NESTED_OUTPUT_SCAN=0`` to turn the whole thing off, or list
    ``!some/path`` in ``.code-review-graphignore`` to spare one directory.

    Excluding a directory removes its files from the graph, so the result is
    logged at info level: an unexpected exclusion has to be discoverable from
    a normal build, not only by diffing file counts.
    """
    if os.environ.get("CRG_NESTED_OUTPUT_SCAN", "1").strip().lower() in ("0", "false", "no"):
        return []
    # The base patterns decide which trees the scan skips, so a scan made under
    # other patterns (a root manifest since removed, say) cannot be reused.
    key = (str(repo_root), keep, tuple(base_patterns))
    now = time.monotonic()
    with _nested_ignore_lock:
        cached = _nested_ignore_cache.get(key)
        if cached is not None and now - cached[0] < _NESTED_IGNORE_TTL_SECONDS:
            return list(cached[1])
    patterns = _scan_nested_output_dirs(repo_root, base_patterns)
    if keep:
        spared = {entry.replace("\\", "/").strip("/") for entry in keep}
        patterns = [
            pattern for pattern in patterns if pattern[1:-3] not in spared
        ]
    if patterns:
        logger.info(
            "Excluding %d nested build-output director%s (a sibling manifest marks "
            "them as build output; keep one with '!<path>' in "
            ".code-review-graphignore): %s",
            len(patterns),
            "y" if len(patterns) == 1 else "ies",
            ", ".join(pattern[1:-3] for pattern in patterns[:10])
            + (" …" if len(patterns) > 10 else ""),
        )
    with _nested_ignore_lock:
        _nested_ignore_cache[key] = (time.monotonic(), patterns)
    return list(patterns)


def clear_nested_ignore_cache(repo_root: Path | None = None) -> None:
    """Drop cached output patterns for one repository, or all repositories."""
    with _nested_ignore_lock:
        if repo_root is None:
            _nested_ignore_cache.clear()
        else:
            for key in list(_nested_ignore_cache):
                if key[0] == str(repo_root):
                    del _nested_ignore_cache[key]


def _is_binary(path: Path) -> bool:
    """Quick heuristic: check if file appears to be binary."""
    try:
        with path.open("rb") as handle:
            chunk = handle.read(8192)
        return b"\x00" in chunk
    except (OSError, PermissionError):
        return True


# When True, `git ls-files --recurse-submodules` is used so that files
# inside git submodules are included in the graph.  Opt-in via env var;
# can also be overridden per-call through function parameters.
_RECURSE_SUBMODULES = os.environ.get("CRG_RECURSE_SUBMODULES", "").lower() in ("1", "true", "yes")


def _git_branch_info(repo_root: Path) -> tuple[str, str]:
    """Return (branch_name, head_sha) for the current repo state."""
    # One process answers both when HEAD names a commit; anything else (an
    # unborn branch, a failure) falls back to asking for each on its own.
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True, encoding='utf-8', errors='replace',
            cwd=str(repo_root),
            timeout=_GIT_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        lines = result.stdout.split("\n")
        if result.returncode == 0 and len(lines) == 3 and lines[2] == "":
            return lines[1].strip(), lines[0].strip()
    except (subprocess.TimeoutExpired, FileNotFoundError, UnicodeDecodeError):
        pass
    branch = ""
    sha = ""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True, encoding='utf-8', errors='replace',
            cwd=str(repo_root),
            timeout=_GIT_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            branch = result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError, UnicodeDecodeError):
        pass
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True, encoding='utf-8', errors='replace',
            cwd=str(repo_root),
            timeout=_GIT_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            sha = result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError, UnicodeDecodeError):
        pass
    return branch, sha


def _svn_revision_info(repo_root: Path) -> tuple[str, str]:
    """Return (branch_path, revision_str) for the current SVN working copy."""
    branch = ""
    rev = ""
    try:
        result = subprocess.run(
            ["svn", "info", "--non-interactive"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=str(repo_root), timeout=_GIT_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if line.startswith("URL: "):
                    url = line[5:].strip()
                    # Extract trunk/branches/tags segment from SVN URL
                    for marker in ("/branches/", "/tags/", "/trunk"):
                        if marker in url:
                            idx = url.index(marker)
                            branch = url[idx:].lstrip("/")
                            break
                    if not branch and url:
                        branch = url.rstrip("/").split("/")[-1]
                elif line.startswith("Revision: "):
                    rev = line[10:].strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return branch, rev


_SAFE_GIT_REF = re.compile(r"^[A-Za-z0-9_.~^/@{}\-]+$")
_SAFE_SVN_REV = re.compile(r"^r?\d+(:r?\d+|:HEAD|:BASE|:COMMITTED)?$", re.IGNORECASE)


def _decode_name_status_paths(output: bytes) -> list[str]:
    """Decode ``git diff --name-status -z`` output into a list of paths.

    Renames and copies (``R<score>``/``C<score>`` records) carry two paths —
    the old and the new one.  Both are emitted so the old path flows through
    the purge loop in :func:`incremental_update`; otherwise a rename leaves
    the old path's nodes and edges in the graph and the incremental result
    diverges from a full rebuild.
    """
    fields = [os.fsdecode(f) for f in output.split(b"\0") if f]
    paths: list[str] = []
    seen: set[str] = set()
    i = 0
    while i < len(fields):
        status = fields[i]
        takes_two = status[:1] in ("R", "C")
        entry = fields[i + 1 : i + (3 if takes_two else 2)]
        i += 3 if takes_two else 2
        for path in entry:
            if path not in seen:
                seen.add(path)
                paths.append(path)
    return paths


def _store_vcs_metadata(repo_root: Path, store: "GraphStore") -> bool:
    """Persist VCS branch/revision info and report whether its anchor was stored."""
    # The root the stored absolute ``file_path`` values were built from.
    # Consumers that read a path convention out of a file path (``tests/``,
    # ``src/test/``) need it to know where the repository starts; without it
    # they would read the directories above the checkout. See #1023.
    store.set_metadata("repo_root", str(repo_root))
    vcs = detect_vcs(repo_root)
    if vcs == "git":
        branch, sha = _git_branch_info(repo_root)
        if branch:
            store.set_metadata("git_branch", branch)
        if sha:
            store.set_metadata("git_head_sha", sha)
            return True
    elif vcs == "svn":
        branch, rev = _svn_revision_info(repo_root)
        if branch:
            store.set_metadata("svn_branch", branch)
        if rev:
            store.set_metadata("svn_revision", rev)
            return True
    return False


def _commit_object_exists(repo_root: Path, ref: str) -> bool:
    """Return True if *ref* resolves to a commit object present in the repo.

    This is an object-existence check, not an ancestry check: a commit that is
    only reachable from a branch we have since switched away from is still a
    valid ``git diff`` base, so we must accept it. Any git failure (missing
    binary, timeout, unknown ref) is treated as "not usable".
    """
    if not ref or ref.startswith("-") or not _SAFE_GIT_REF.fullmatch(ref):
        return False
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            capture_output=True,
            cwd=str(repo_root),
            timeout=_GIT_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def resolve_incremental_base(repo_root: Path, store: "GraphStore") -> str | None:
    """Resolve the automatic diff base for a default incremental update.

    The graph records the commit it was last built at (``git_head_sha``). Using
    that as the diff base lets a single ``update`` reconcile every change since
    the graph was last in sync, instead of only the most recent commit, which
    is what a fixed ``HEAD~1`` base does. That fixed base silently misses work
    that arrived through a multi-commit pull, rebase, or branch switch.

    Returns:
        - the stored commit SHA when it is still a usable diff base;
        - ``"HEAD~1"`` for SVN or non-git working copies, whose change
          discovery ignores or reinterprets the base anyway;
        - ``None`` for a git repo with no usable anchor (a fresh or legacy
          database, or a stored commit lost to a history rewrite or shallow
          clone), signalling the caller to do a full rebuild rather than
          diff against a wrong base.
    """
    if detect_vcs(repo_root) != "git":
        return "HEAD~1"
    stored = store.get_metadata("git_head_sha")
    if stored and _commit_object_exists(repo_root, stored):
        return stored
    return None


def resolve_review_base(
    repo_root: Path,
    base: str,
    *,
    timeout: float | None = None,
    require_vcs: bool = False,
) -> str:
    """Resolve a branch-like Git review base to its common ancestor with HEAD.

    ``git diff <branch>`` compares the two tips and therefore includes commits
    made only on the base branch after the reviewed branch diverged.  GitHub's
    "Files changed" view instead uses the merge base.  Preserve explicit
    commit/revision inputs, but translate local and remote-tracking branch
    refs to that common ancestor.

    If ref detection or merge-base resolution fails (for example in a shallow
    clone), return *base* unchanged so callers retain the existing diff
    behaviour rather than silently reporting no changes.

    Args:
        repo_root: Repository root directory.
        base: Git ref to resolve.
        timeout: Seconds allowed for each Git subprocess. ``None`` (default)
            uses the general ``CRG_GIT_TIMEOUT`` budget; the change-discovery
            chain passes the shorter :func:`discovery_timeout` instead.
        require_vcs: Raise
            :class:`~code_review_graph.errors.ChangeDiscoveryError` when git
            cannot be run or overruns *timeout*, instead of returning *base*
            unresolved.

            Falling back to the unresolved ref is right for a shallow clone,
            where there genuinely is no merge base, and wrong for a timeout:
            the caller then diffs two tips instead of the common ancestor and
            silently scopes the review to the base branch's commits too. The
            shorter the budget, the likelier that is, so the discovery chain
            asks to be told.
    """
    if timeout is None:
        timeout = _GIT_TIMEOUT
    if (
        detect_vcs(repo_root) != "git"
        or not base
        or base.startswith("-")
        or not _SAFE_GIT_REF.fullmatch(base)
    ):
        return base

    try:
        symbolic = subprocess.run(
            ["git", "rev-parse", "--symbolic-full-name", "--verify", base],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(repo_root),
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        symbolic_ref = symbolic.stdout.strip()
        if symbolic.returncode != 0 or not symbolic_ref.startswith(
            ("refs/heads/", "refs/remotes/")
        ):
            return base

        result = subprocess.run(
            ["git", "merge-base", base, "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(repo_root),
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        resolved = result.stdout.strip()
        if result.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{40,64}", resolved):
            return resolved
    except (OSError, subprocess.TimeoutExpired) as exc:
        if require_vcs:
            raise _vcs_unavailable("git", exc, timeout=timeout) from exc

    logger.debug("Could not resolve review merge base for %s; using it directly", base)
    return base


def _vcs_unavailable(
    tool: str, exc: BaseException, *, timeout: float | None = None,
) -> ChangeDiscoveryError:
    """Describe a VCS command that could not be run at all.

    Missing binary and timeout are the two failures that say nothing about
    the working tree, so a caller must never read them as "nothing changed".

    *timeout* is the budget that actually expired. It matters which one is
    named: change discovery runs on :func:`~.constants.discovery_timeout`,
    and telling that caller to raise ``CRG_GIT_TIMEOUT`` would send them to a
    knob that does not govern the call they just made.
    """
    if isinstance(exc, subprocess.TimeoutExpired):
        budget = _GIT_TIMEOUT if timeout is None else timeout
        knob = (
            "CRG_GIT_TIMEOUT"
            if timeout is None or budget >= _GIT_TIMEOUT
            else "CRG_DISCOVERY_TIMEOUT"
        )
        return ChangeDiscoveryError(
            f"could not determine the changes: {tool} timed out after "
            f"{budget:g}s. Raise {knob}, or re-run when the "
            "repository is not busy."
        )
    return ChangeDiscoveryError(
        f"could not determine the changes: {tool} could not be run ({exc}). "
        f"Install {tool} and make sure it is on PATH."
    )


def get_changed_files(
    repo_root: Path,
    base: str = "HEAD~1",
    *,
    strict: bool = False,
    timeout: float | None = None,
    require_vcs: bool = False,
) -> list[str]:
    """Get list of changed files via git diff or svn status.

    Git results also include untracked, non-ignored files so newly created
    source files reach incremental indexing before they are staged.

    For SVN working copies the *base* parameter is ignored; modified/added/
    deleted files are detected from ``svn status``.  Pass an SVN revision
    range (e.g. ``"r100:HEAD"``) as *base* to compare against a specific
    revision instead.  When *strict* is true, Git discovery failures raise
    instead of being reported as an empty change list.

    Args:
        repo_root: Repository root directory.
        base: Git ref (or SVN revision range) to diff against.
        strict: Raise instead of returning ``[]`` when Git discovery fails.
        timeout: Seconds allowed for each subprocess. ``None`` (default) uses
            the general ``CRG_GIT_TIMEOUT`` budget, which is what build,
            incremental update and watch want; the read-only change-discovery
            chain passes the shorter :func:`discovery_timeout` instead.
        require_vcs: The narrower half of *strict*, for callers whose whole
            answer is "these files changed": it raises
            :class:`~code_review_graph.errors.ChangeDiscoveryError` when the
            VCS binary is missing or times out, but keeps the documented
            fallback for a base ref that simply does not resolve (a repository
            with no commits still has to work). Returning ``[]`` for a VCS that
            could not be run is what let ``detect-changes`` report a clean tree
            it never looked at.

            It is also what makes the short *timeout* above safe to use: a
            budget that is exhausted has to be reported, not rounded down to
            "no changes".
    """
    if timeout is None:
        timeout = _GIT_TIMEOUT
    if detect_vcs(repo_root) == "svn":
        return _get_svn_changed_files(
            repo_root,
            base if _SAFE_SVN_REV.match(base) else None,
            timeout=timeout,
            require_vcs=require_vcs or strict,
        )
    # Git path
    if base.startswith("-") or not _SAFE_GIT_REF.fullmatch(base):
        logger.warning("Invalid git ref rejected: %s", base)
        if strict:
            raise ChangeDiscoveryError(f"invalid git diff base: {base}")
        return []
    try:
        # --name-status (not --name-only): renames/copies must report BOTH
        # paths, or the old path never reaches the purge loop (issue #684).
        result = subprocess.run(
            ["git", "diff", "--relative", "--name-status", "-z", base, "--", "."],
            capture_output=True,
            cwd=str(repo_root),
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            if strict:
                raise ChangeDiscoveryError(
                    f"git diff failed while discovering changed files (rc={result.returncode})"
                )
            # An unresolved base (for example HEAD~1 in a one-commit repo)
            # cannot describe working-tree edits. Fall back to status so both
            # staged and unstaged tracked changes, plus untracked files, survive.
            return get_staged_and_unstaged(
                repo_root,
                timeout=timeout,
                require_vcs=require_vcs,
            )
        if result.returncode != 0:
            logger.warning("git diff failed while discovering changed files")
            return []
        changed = _decode_name_status_paths(result.stdout)
        if not changed:
            # An empty commit diff can coexist with tracked worktree edits
            # restored to the base contents. Preserve those edits before
            # merging untracked paths, which would otherwise make this list
            # look non-empty to discover_review_changes and skip its fallback.
            return get_staged_and_unstaged(
                repo_root,
                timeout=timeout,
                require_vcs=require_vcs or strict,
            )
        untracked = _get_untracked_files(
            repo_root,
            timeout=timeout,
            require_vcs=require_vcs or strict,
        )
        return list(dict.fromkeys([*changed, *untracked]))
    except (OSError, subprocess.TimeoutExpired) as exc:
        if strict:
            raise ChangeDiscoveryError("git change discovery failed") from exc
        if require_vcs:
            raise _vcs_unavailable("git", exc, timeout=timeout) from exc
        return []


def _find_content_mismatches(
    repo_root: Path,
    store: "GraphStore",
    only: set[str] | None = None,
) -> tuple[list[str], dict[str, str], set[str]]:
    """Find indexed files whose bytes differ from the graph's last parsed hash.

    Also returns the stored spellings of every file read that is not binary,
    so stale-file reconciliation can reuse this pass instead of reading the
    repository a second time.

    Git diffs compare the working tree with a base commit.  If a file is
    changed, incrementally indexed, and then reverted before the next update,
    that diff is empty even though the graph still represents the intermediate
    content.  Comparing indexed hashes with the files on disk catches that
    round trip and also catches a reverted file when another path keeps the
    git diff non-empty.
    """
    mismatched_files: list[str] = []
    current_hashes: dict[str, str] = {}
    text_files: set[str] = set()

    stored = store.get_file_hashes()
    if only is not None:
        stored = {p: h for p, h in stored.items() if p in only}
    native = _native_hash_files()
    if native is not None and len(stored) >= _NATIVE_DISCOVERY_MIN:
        staged: list[tuple[str, str, str, str]] = []
        prefix = _plain_root_prefix(repo_root)
        for stored_path, stored_hash in stored.items():
            plain = _split_below(stored_path, prefix)
            if plain is not None:
                staged.append((stored_path, stored_hash, plain, stored_path))
                continue
            path = Path(stored_path)
            if not path.is_absolute():
                path = repo_root / path
            try:
                relative_path = _relative_posix(path, repo_root)
            except ValueError:
                continue
            staged.append((stored_path, stored_hash, relative_path, str(path)))
        answers = native([full for *_, full in staged], _NATIVE_DISCOVERY_THREADS)
        for (stored_path, stored_hash, relative_path, _full), answer in zip(staged, answers):
            if answer is None:
                continue
            current_hash, is_text = answer
            current_hashes[relative_path] = current_hash
            if is_text:
                text_files.add(stored_path)
            if current_hash != stored_hash:
                mismatched_files.append(relative_path)
        return mismatched_files, current_hashes, text_files

    for stored_path, stored_hash in stored.items():
        path = Path(stored_path)
        if not path.is_absolute():
            path = repo_root / path
        try:
            relative_path = _relative_posix(path, repo_root)
            raw = path.read_bytes()
            current_hash = hashlib.sha256(raw).hexdigest()
            current_hashes[relative_path] = current_hash
        except (OSError, ValueError):
            # Missing files are handled by stale-file reconciliation.  Paths
            # outside the repository cannot be represented as relative update
            # inputs and are left to that reconciliation path as well.
            continue
        if b"\x00" not in raw[:8192]:
            text_files.add(stored_path)
        if current_hash != stored_hash:
            mismatched_files.append(relative_path)

    return mismatched_files, current_hashes, text_files


def _get_svn_changed_files(
    repo_root: Path,
    rev_range: str | None = None,
    *,
    timeout: float | None = None,
    require_vcs: bool = False,
) -> list[str]:
    """Return changed files in an SVN working copy.

    When *rev_range* is given (e.g. ``"r100:HEAD"``), ``svn diff --summarize``
    is used to list files changed between those revisions.  Otherwise
    ``svn status`` reports working-copy modifications.

    *timeout* is the per-subprocess budget; ``None`` uses ``CRG_GIT_TIMEOUT``.

    *require_vcs* has the same meaning as in :func:`get_changed_files`: an
    ``svn`` that cannot be run is raised rather than reported as "nothing
    changed".
    """
    if timeout is None:
        timeout = _GIT_TIMEOUT
    try:
        if rev_range:
            result = subprocess.run(
                ["svn", "diff", "--summarize", "--non-interactive", "-r", rev_range],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                cwd=str(repo_root), timeout=timeout,
                stdin=subprocess.DEVNULL,
            )
            if result.returncode != 0:
                logger.warning("svn diff --summarize failed (rc=%d): %s",
                               result.returncode, result.stderr[:200])
                return []
            files = []
            for line in result.stdout.splitlines():
                # Format: "M       path/to/file"  (first char is status)
                if len(line) >= 2 and line[0] in ("M", "A", "D"):
                    files.append(line[1:].strip())
            return files
        else:
            result = subprocess.run(
                ["svn", "status", "--non-interactive"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                cwd=str(repo_root), timeout=timeout,
                stdin=subprocess.DEVNULL,
            )
            files = []
            for line in result.stdout.splitlines():
                if len(line) < 2:
                    continue
                status_char = line[0]
                # M=modified, A=added, D=deleted, R=replaced, C=conflicted
                if status_char in ("M", "A", "D", "R", "C"):
                    # SVN status: 8 fixed-width columns then the path
                    path = line[8:].strip() if len(line) > 8 else line[1:].strip()
                    files.append(path)
            return files
    except (OSError, subprocess.TimeoutExpired) as exc:
        if require_vcs:
            raise _vcs_unavailable("svn", exc, timeout=timeout) from exc
        return []
    except UnicodeDecodeError:
        return []


def _utf8_paths(paths: Iterable[str]) -> list[str]:
    """Drop names that are not valid UTF-8: SQLite raises on any lookup of one.

    ``os.fsdecode`` keeps such a name as surrogate escapes, and these lists go
    straight into graph queries from ``update`` and the review tools.
    """
    kept = []
    for path in paths:
        try:
            path.encode("utf-8")
        except UnicodeEncodeError:
            logger.debug("Skipping path that is not UTF-8: %r", path[:120])
            continue
        kept.append(path)
    return kept


def get_staged_and_unstaged(
    repo_root: Path,
    *,
    timeout: float | None = None,
    require_vcs: bool = False,
) -> list[str]:
    """Get all modified files (staged + unstaged + untracked).

    ``--untracked-files=all`` is deliberate and load-bearing, not a default
    nobody chose. It is what makes a brand-new, never-committed directory
    report the files inside it. Git's cheaper ``normal`` mode collapses such a
    directory to a single ``dir/`` record, which is not a path any caller can
    open, so scoping the walk down would delete the first commit of every new
    feature package from every review. See the note in
    :func:`discover_review_changes`.

    Args:
        repo_root: Repository root directory.
        timeout: Seconds allowed for the subprocess. ``None`` (default) uses
            the general ``CRG_GIT_TIMEOUT`` budget; the change-discovery chain
            passes the shorter :func:`discovery_timeout` instead.
        require_vcs: Raise
            :class:`~code_review_graph.errors.ChangeDiscoveryError` when git
            cannot be run or overruns *timeout*, instead of returning ``[]``.
            A caller whose answer is an all-clear must pass this.
    """
    if timeout is None:
        timeout = _GIT_TIMEOUT
    if detect_vcs(repo_root) == "svn":
        return _get_svn_changed_files(
            repo_root, timeout=timeout, require_vcs=require_vcs,
        )
    try:
        result = subprocess.run(
            [
                "git",
                "status",
                "--porcelain=v1",
                "-z",
                "--untracked-files=all",
                "--",
                ".",
            ],
            capture_output=True,
            cwd=str(repo_root),
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            logger.warning("git status failed while discovering working-tree files")
            return []
        files: list[str] = []
        untracked: set[str] = set()
        prefix = _git_worktree_prefix(repo_root)
        prefix_with_separator = f"{prefix}/" if prefix else ""
        records = result.stdout.split(b"\0")
        index = 0
        while index < len(records):
            record = records[index]
            if len(record) > 3:
                status = record[:2]
                path = os.fsdecode(record[3:])
                if not prefix or path.startswith(prefix_with_separator):
                    path = path[len(prefix_with_separator):] if prefix else path
                    files.append(path)
                    if status == b"??":
                        untracked.add(path)
                # With porcelain -z, a rename/copy record stores the
                # destination first and its source in the following record.
                if b"R" in status or b"C" in status:
                    index += 1
            index += 1
        if untracked:
            kept = set(_without_install_files(repo_root, sorted(untracked)))
            files = [path for path in files if path not in untracked or path in kept]
        return _utf8_paths(files)
    except (OSError, subprocess.TimeoutExpired) as exc:
        if require_vcs:
            raise _vcs_unavailable("git", exc, timeout=timeout) from exc
        return []


#: The base every review tool and ``detect-changes`` uses when none is given.
DEFAULT_REVIEW_BASE = "HEAD~1"

ONE_COMMIT_NOTE = (
    "this repository has one commit; reviewing uncommitted and new files instead."
)
NO_COMMIT_NOTE = (
    "this repository has no commits yet; reviewing uncommitted and new files instead."
)
SHALLOW_CLONE_NOTE = (
    "HEAD~1 is not in this shallow clone; reviewing uncommitted and new files "
    "instead. Run `git fetch --deepen=1` to review the last commit."
)


def _git_is_shallow(repo_root: Path, timeout: float) -> bool:
    """Return whether this clone was cut short, as CI checkouts often are.

    Git before 2.15 does not know the option and echoes it back, which reads
    as "not shallow", the same answer as before this check existed.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--is-shallow-repository"],
            capture_output=True,
            cwd=str(repo_root),
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise _vcs_unavailable("git", exc, timeout=timeout) from exc
    return result.returncode == 0 and result.stdout.strip() == b"true"


def _git_commit_known(repo_root: Path, ref: str, timeout: float) -> bool | None:
    """Return whether Git knows *ref* as a commit, or None when it cannot say.

    ``rev-parse --verify --quiet`` exits 1 for an unknown name and 128 when
    the folder is not a repository at all. Only the first is an answer.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"],
            capture_output=True,
            cwd=str(repo_root),
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise _vcs_unavailable("git", exc, timeout=timeout) from exc
    if result.returncode == 0:
        return True
    if result.returncode == 1:
        return False
    return None


def _empty_tree(repo_root: Path, timeout: float) -> str:
    """Return the id of the empty tree in this repository's hash format."""
    try:
        result = subprocess.run(
            ["git", "hash-object", "-t", "tree", "--stdin"],
            capture_output=True,
            input=b"",
            cwd=str(repo_root),
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise _vcs_unavailable("git", exc, timeout=timeout) from exc
    tree = result.stdout.decode("ascii", "replace").strip()
    if result.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40,64}", tree):
        raise ChangeDiscoveryError(
            "could not determine the changes: git could not name an empty tree "
            f"(rc={result.returncode})."
        )
    return tree


def _usable_review_base(
    repo_root: Path,
    base: str,
    resolved_base: str,
    timeout: float,
    notes: list[str] | None,
) -> str:
    """Check a Git review base before it is diffed against.

    A base Git does not know used to fall through to ``git status``, so a
    typo in ``--base`` reviewed the working tree and exited 0. A base the
    caller chose is now an error that says what to do. The default
    ``HEAD~1`` is different: in a repository with one commit, or none, or a
    shallow clone that holds only HEAD, it does not resolve, so the review
    covers uncommitted and new files and *notes* says so in plain words.
    """
    if detect_vcs(repo_root) != "git":
        return resolved_base
    unknown = ChangeDiscoveryError(
        f"base {base!r} is not a known revision. Check it with "
        "`git branch -a`, or run `git fetch origin <branch>` in a "
        "shallow clone."
    )
    sides = [side for side in re.split(r"\.{2,3}", resolved_base) if side]
    if not sides or any(side.startswith("-") for side in sides):
        raise unknown
    for side in sides:
        known = _git_commit_known(repo_root, side, timeout)
        if known is None:
            # Not a repository Git can read; the diff reports that itself.
            return resolved_base
        if known:
            continue
        if base != DEFAULT_REVIEW_BASE:
            raise unknown
        if _git_commit_known(repo_root, "HEAD", timeout):
            if notes is not None:
                shallow = _git_is_shallow(repo_root, timeout)
                notes.append(SHALLOW_CLONE_NOTE if shallow else ONE_COMMIT_NOTE)
            return "HEAD"
        if notes is not None:
            notes.append(NO_COMMIT_NOTE)
        return _empty_tree(repo_root, timeout)
    return resolved_base


def discover_review_changes(
    repo_root: Path,
    base: str = DEFAULT_REVIEW_BASE,
    *,
    notes: list[str] | None = None,
) -> tuple[list[str], str]:
    """Discover the files under review, on the short discovery budget.

    This is the chain every review-shaped tool and command runs when the
    caller did not name ``changed_files`` itself: resolve the base, diff
    against it, and fall back to the working tree when that diff is empty.

    Two things make it different from calling the three functions directly,
    and both exist because this chain runs inside an MCP tool call that a
    client will abandon at its own request ceiling (#262):

    * every subprocess gets :func:`discovery_timeout` rather than the
      30-second ``CRG_GIT_TIMEOUT`` that build, update and watch need, so the
      worst case for the whole chain is seconds rather than two minutes;
    * every subprocess runs with ``require_vcs=True``, so exhausting that
      budget raises :class:`~code_review_graph.errors.ChangeDiscoveryError`.

    The second is what licenses the first. Shortening a budget whose timeout
    path returns ``[]`` would not have made this chain safer -- it would have
    made #913's false all-clear several times easier to hit, and extended it
    to the base resolution, where a timed-out merge base silently degrades a
    three-dot diff into a two-dot one and scopes the review to the wrong
    commits. Timing out is a failure, and it is now reported as one: callers
    turn the error into ``status: error`` naming
    ``CRG_DISCOVERY_TIMEOUT``, which a user can act on, instead of an
    all-clear they cannot tell from a clean tree.

    Note what this chain deliberately does *not* do: scope down the untracked
    walk. ``git status --untracked-files=normal`` is much cheaper on a large
    tree, and it was tried, but it collapses a wholly-untracked directory to
    one ``dir/`` record -- so the first commit of a new package disappears
    from every review tool with ``status: ok`` and no warning. Being slow is a
    bug; confidently reviewing nothing is a worse one. The budget above bounds
    the walk instead, and reports it when it does.

    Args:
        repo_root: Repository root directory.
        base: The ref to review against. The default, ``HEAD~1``, cannot
            resolve in a repository with one commit or none; the review then
            covers uncommitted and new files instead.
        notes: When given, plain sentences for the user are appended to it,
            such as the one saying the default base was replaced.

    Returns:
        ``(changed_files, resolved_base)``. The resolved base is returned
        because callers need the same ref afterwards, for diff hunks and risk
        scoring, and resolving it twice would spend the budget twice.

    Raises:
        ChangeDiscoveryError: git could not be run, overran the discovery
            budget, or does not know a base the caller chose. Never raised
            for a repository that simply has no changes.
    """
    budget = discovery_timeout()
    resolved_base = resolve_review_base(
        repo_root, base, timeout=budget, require_vcs=True,
    )
    resolved_base = _usable_review_base(repo_root, base, resolved_base, budget, notes)
    changed = get_changed_files(
        repo_root, resolved_base, timeout=budget, require_vcs=True,
    )
    if not changed:
        changed = get_staged_and_unstaged(
            repo_root, timeout=budget, require_vcs=True,
        )
    return changed, resolved_base


#: More files than this between the graph's commit and HEAD is answered
#: "not current" without reading them: an update is the cheaper answer.
_FRESHNESS_FILE_LIMIT = 200


def graph_holds_commits(
    repo_root: Path,
    store: GraphStore,
    built_at: str,
    *,
    timeout: float | None = None,
) -> bool:
    """Return True when the graph already holds every file changed since *built_at*.

    The pre-commit hook updates the graph before Git makes the commit, so the
    graph records the parent commit while already holding the committed
    files. Comparing commit ids alone then calls the graph stale after every
    hooked commit. This looks at the files instead: each file that differs
    between *built_at* and ``HEAD`` must have the same SHA-256 in the graph
    as on disk, a deleted file must be gone from the graph, and a file the
    graph does not hold must be one a build would leave out too.

    Any doubt -- git failing, too many files, a file that cannot be read --
    answers False, which keeps the old "update first" advice.
    """
    return files_hold_commits(repo_root, store.get_file_hashes, built_at, timeout=timeout)


def files_hold_commits(
    repo_root: Path,
    file_hashes: Callable[[], dict[str, str]],
    built_at: str,
    *,
    timeout: float | None = None,
) -> bool:
    """:func:`graph_holds_commits` for a caller that reads the graph itself.

    ``file_hashes`` returns the graph's ``{file path: SHA-256}`` for File
    nodes, keyed as :meth:`GraphStore.get_file_hashes` keys them. It is
    called only once Git has listed the changed files. ``doctor`` uses this
    with its own read-only connection.
    """
    if timeout is None:
        timeout = discovery_timeout()
    if not built_at or built_at.startswith("-") or not _SAFE_GIT_REF.fullmatch(built_at):
        return False
    repo_root = _canonical_repo_root(repo_root)
    try:
        result = subprocess.run(
            ["git", "diff", "--relative", "--name-status", "-z", built_at, "HEAD", "--", "."],
            capture_output=True,
            cwd=str(repo_root),
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        logger.debug("git diff failed while checking graph freshness", exc_info=True)
        return False
    if result.returncode != 0:
        return False
    changed = _decode_name_status_paths(result.stdout)
    if len(changed) > _FRESHNESS_FILE_LIMIT:
        return False

    stored_hashes = file_hashes()
    parser: CodeParser | None = None
    ignore_patterns: list[str] | None = None
    for rel_path in changed:
        full_path = repo_root / rel_path
        stored_hash = stored_hashes.get(normalize_file_path(full_path))
        if stored_hash is not None:
            try:
                current = hashlib.sha256(full_path.read_bytes()).hexdigest()
            except OSError:
                return False
            if current != stored_hash:
                return False
            continue
        if not full_path.exists():
            continue
        if parser is None:
            parser = _get_code_parser_cls()(repo_root)
            ignore_patterns = _load_ignore_patterns(repo_root)
        if _keep_candidate(repo_root, rel_path, ignore_patterns or [], parser):
            # A file a build would hold, and the graph does not.
            return False
    return True


def get_all_tracked_files(
    repo_root: Path,
    recurse_submodules: bool | None = None,
) -> list[str]:
    """Get all files tracked by git or svn.

    Args:
        repo_root: Repository root directory.
        recurse_submodules: If True, pass ``--recurse-submodules`` to
            ``git ls-files`` so that files inside git submodules are
            included.  When *None* (default), falls back to the
            ``CRG_RECURSE_SUBMODULES`` environment variable.
            (Ignored for SVN working copies.)
    """
    if detect_vcs(repo_root) == "svn":
        return _get_svn_all_tracked_files(repo_root)

    if recurse_submodules is None:
        recurse_submodules = _RECURSE_SUBMODULES

    # -z is required, not a nicety: without it core.quotePath (on by
    # default) makes git C-quote any path holding a non-ASCII or control
    # byte, so `git ls-files` answers `"src/caf\303\251.py"` — quotes,
    # backslashes and all — and every such file is silently dropped from the
    # inventory because that spelling does not exist on disk. With -z the
    # paths arrive raw and NUL-separated, and a newline in a path is no
    # longer a record separator either.
    cmd = ["git", "ls-files", "-z"]
    if recurse_submodules:
        cmd.append("--recurse-submodules")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True, encoding='utf-8', errors='replace',
            cwd=str(repo_root),
            timeout=_GIT_TIMEOUT,
            stdin=subprocess.DEVNULL,
        )
        return [f for f in result.stdout.split("\0") if f]
    except (FileNotFoundError, subprocess.TimeoutExpired, UnicodeDecodeError):
        return []


#: Where ``install`` lists the files it wrote inside the repository, as
#: ``{"version": 1, "files": ["<repo-relative POSIX path>", ...]}``.
INSTALL_MANIFEST = PurePosixPath(".code-review-graph", "install-manifest.json")


def install_manifest_paths(repo_root: Path) -> frozenset[str]:
    """Return the repository paths ``install`` says it wrote.

    Build and change discovery leave these out while Git does not track
    them, so an install's own ``.mcp.json``, hook scripts and instruction
    files neither enter the graph nor fill the first review. Once the user
    commits one, Git tracks it and it is treated like any other file.

    No manifest, or one this release cannot read, means nothing is left out.
    """
    path = Path(repo_root) / INSTALL_MANIFEST
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return frozenset()
    except OSError as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return frozenset()
    try:
        data = json.loads(raw)
    except ValueError as exc:
        logger.warning("Ignoring %s: not valid JSON (%s)", path, exc)
        return frozenset()
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, list) or data.get("version") != 1:
        logger.warning("Ignoring %s: not a version 1 install manifest", path)
        return frozenset()
    return frozenset(
        str(PurePosixPath(entry)) for entry in files if isinstance(entry, str) and entry
    )


def _without_install_files(repo_root: Path, untracked: list[str]) -> list[str]:
    """Drop the files ``install`` wrote from a list Git calls untracked."""
    if not untracked:
        return untracked
    installed = install_manifest_paths(repo_root)
    if not installed:
        return untracked
    return [path for path in untracked if PurePosixPath(path).as_posix() not in installed]


def _get_untracked_files(
    repo_root: Path,
    *,
    timeout: float | None = None,
    require_vcs: bool = False,
) -> list[str]:
    """Return Git's untracked, non-ignored files using NUL-delimited paths.

    Files the install manifest lists are left out: see
    :func:`install_manifest_paths`.
    """
    if timeout is None:
        timeout = _GIT_TIMEOUT
    try:
        result = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"],
            capture_output=True,
            cwd=str(repo_root),
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            logger.warning("git ls-files failed while discovering untracked files")
            if require_vcs:
                raise ChangeDiscoveryError(
                    "git ls-files failed while discovering untracked files "
                    f"(rc={result.returncode})"
                )
            return []
        return _without_install_files(
            repo_root,
            _utf8_paths(os.fsdecode(path) for path in result.stdout.split(b"\0") if path),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        if require_vcs:
            raise _vcs_unavailable("git", exc, timeout=timeout) from exc
        return []


def _get_svn_all_tracked_files(repo_root: Path) -> list[str]:
    """Return SVN-versioned files by walking the working copy.

    Uses ``svn list -R`` to get the server-side file list, falling back to
    a filesystem walk (which is also the fallback in :func:`collect_all_files`).
    """
    try:
        result = subprocess.run(
            ["svn", "list", "--recursive", "--non-interactive"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=str(repo_root), timeout=60,  # svn list queries the server
            stdin=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            # svn list returns paths relative to the WC URL; directories end with "/"
            files = [
                f.strip()
                for f in result.stdout.splitlines()
                if f.strip() and not f.strip().endswith("/")
            ]
            if files:
                return files
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    # Fallback: let collect_all_files do a filesystem walk
    return []


#: Opt-in switch for following symlinked folders (#269), inside the repository
#: or outside it. Off unless set to ``1``, ``true``, ``yes`` or ``on``. The CLI flag
#: ``--follow-symlinks`` / ``--no-follow-symlinks`` overrides it for one run.
FOLLOW_SYMLINKS_ENV = "CRG_FOLLOW_SYMLINKS"

# Graph files that are in the graph only because a followed symlinked folder
# reached them, as a JSON list of stored paths. An update compares it with
# what the links reach now, so a file drops out when its link goes away (or
# the option is turned off), the same way a full build would leave it out.
_FOLLOWED_FILES_KEY = "symlink_followed_files"
# Followed folders outside the repository, real path to in-repo path, so
# edges the parser resolved to the real path can be pointed back in.
_FOLLOWED_DIRS_KEY = "symlink_followed_dirs"


def follow_symlinks_enabled(explicit: bool | None = None) -> bool:
    """Return whether symlinked folders are followed.

    *explicit* (the CLI flag) wins when given; otherwise ``CRG_FOLLOW_SYMLINKS``
    decides. It is read on every call so tests and long-lived processes see
    the value in force when the work starts.
    """
    if explicit is not None:
        return bool(explicit)
    return os.environ.get(FOLLOW_SYMLINKS_ENV, "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _inventory_candidates(
    repo_root: Path,
    recurse_submodules: bool | None = None,
) -> list[str]:
    """Return the repository-relative paths a build considers, unfiltered.

    Git's tracked files plus its untracked, non-ignored files; SVN's versioned
    files; or, when neither answers, a walk of the directory. Symlinks are
    listed as entries of their own (Git never looks inside a symlinked
    folder), which is how followed folders are found.
    """
    # Prefer Git's tracked-file inventory, augmented with untracked files so
    # a full build and an incremental update see the same source tree.
    vcs = detect_vcs(repo_root)
    tracked = get_all_tracked_files(repo_root, recurse_submodules)
    if vcs == "git":
        candidates = list(dict.fromkeys([*tracked, *_get_untracked_files(repo_root)]))
    else:
        candidates = tracked
    if not candidates:
        # Fallback: walk directory. ``rglob`` never descends into a symlinked
        # folder; the link itself is kept so it can be followed when asked.
        # No VCS tracks anything here, so the files ``install`` wrote are
        # left out just as Git's untracked ones are.
        installed = install_manifest_paths(repo_root)
        candidates = [
            str(p.relative_to(repo_root))
            for p in repo_root.rglob("*")
            if (p.is_file() or p.is_symlink())
            and p.relative_to(repo_root).as_posix() not in installed
        ]
    return candidates


def _keep_candidate(
    repo_root: Path,
    rel_path: str,
    ignore_patterns: list[str],
    parser: CodeParser,
) -> bool:
    """Return whether one inventory path is a file the graph should hold."""
    full_path = _candidate_path(repo_root, rel_path, ignore_patterns)
    if full_path is None:
        return False
    if not full_path.is_file():
        return False
    if full_path.is_symlink():
        return False
    if parser.detect_language(full_path) is None:
        return False
    if _is_binary(full_path):
        return False
    return True


def _candidate_path(repo_root: Path, rel_path: str, ignore_patterns: list[str]) -> Path | None:
    """The path of one inventory entry, or ``None`` when its name alone rules it out."""
    if _should_ignore(rel_path, ignore_patterns):
        return None
    # Skip paths that would exceed OS filename limits (macOS: 255 bytes
    # per component, ~1024 total; Windows: 260 total).
    try:
        # ``os.fsdecode`` preserves undecodable POSIX filename bytes as
        # surrogate escapes. Graph paths are stored as UTF-8, so reject
        # those before the component-length checks call ``encode()``.
        rel_path.encode("utf-8")
        full_path = repo_root / rel_path
    except (OSError, UnicodeEncodeError, ValueError):
        logger.debug("Skipping path that cannot be represented safely")
        return None
    text = str(full_path)
    # No part is longer than the whole path, so a short path needs no split.
    if len(text) > 1000 or (
        len(text.encode()) > 255 and any(len(p.encode()) > 255 for p in full_path.parts)
    ):
        logger.debug("Skipping overlong path: %s", rel_path[:120])
        return None
    return full_path


def _native_hash_files() -> Any:
    """The native engine's threaded read-and-hash, or ``None`` when it is off."""
    from .parser import fast_engine_enabled

    if not fast_engine_enabled():
        return None
    try:
        import crg_fast
    except ImportError:
        return None
    return getattr(crg_fast, "hash_files", None)


def _native_regular_text_files() -> Any:
    """The native engine's threaded file check, or ``None`` when it is off."""
    from .parser import fast_engine_enabled

    if not fast_engine_enabled():
        return None
    try:
        import crg_fast
    except ImportError:
        return None
    return getattr(crg_fast, "regular_text_files", None)


def _keep_candidates(
    repo_root: Path,
    candidates: list[str],
    ignore_patterns: list[str],
    parser: CodeParser,
) -> list[str]:
    """The inventory paths :func:`_keep_candidate` keeps, in the same order.

    With the native engine the disk checks (regular file, not a link, no NUL
    in the head) run on several threads. A path without a suffix is only
    given to ``detect_language`` once it passed them, since naming its
    language reads its shebang, as it did after the same checks before.
    """
    check = _native_regular_text_files()
    if check is None or len(candidates) < _NATIVE_DISCOVERY_MIN:
        return [
            rel_path
            for rel_path in candidates
            if _keep_candidate(repo_root, rel_path, ignore_patterns, parser)
        ]
    staged: list[tuple[str, Path]] = []
    for rel_path in candidates:
        full_path = _candidate_path(repo_root, rel_path, ignore_patterns)
        if full_path is None:
            continue
        if full_path.suffix and parser.detect_language(full_path) is None:
            continue
        staged.append((rel_path, full_path))
    keeps = check([str(full_path) for _, full_path in staged], _NATIVE_DISCOVERY_THREADS)
    return [
        rel_path
        for (rel_path, full_path), keep in zip(staged, keeps)
        if keep and (full_path.suffix or parser.detect_language(full_path) is not None)
    ]


# Below this many paths the threads cost more than they save.
_NATIVE_DISCOVERY_MIN = 64
_NATIVE_DISCOVERY_THREADS = min(8, os.cpu_count() or 1)


_reported_links: set[tuple[str, str]] = set()


def _report_once(root: Path, key: str, level: int, message: str, *args: object) -> None:
    """Log *message* at *level* the first time in this process, then at debug.

    A watcher walks the followed folders again whenever a link changes, and
    the same line on every walk would bury everything else in the log.
    """
    marker = (str(root), key)
    if marker in _reported_links:
        level = logging.DEBUG
    _reported_links.add(marker)
    logger.log(level, message, *args)


def _max_followed_files() -> int:
    """How many files may be reached through symlinked folders in one walk."""
    return max(1, env_int("CRG_MAX_FOLLOWED_FILES", 10_000))


def _is_junction(entry: os.DirEntry) -> bool:
    """Whether *entry* is a Windows junction, which can point anywhere.

    ``DirEntry.is_junction`` only exists from Python 3.12; before that a
    folder whose real path is not its own path is treated the same way.
    """
    if os.name != "nt":
        return False
    is_junction = getattr(entry, "is_junction", None)
    if is_junction is not None:
        return bool(is_junction())
    return os.path.normcase(os.path.realpath(entry.path)) != os.path.normcase(
        os.path.abspath(entry.path)
    )


class _FollowedTree(NamedTuple):
    """What following the symlinked folders found (#269)."""

    #: Files reached, each under a path inside the repository: its real path
    #: when the file lives inside the repository, else the path through the
    #: link. Never a path outside the repository.
    files: list[str]
    #: The symlinked folders followed, as repository-relative paths.
    links: list[str]
    #: Real path of each followed folder outside the repository, mapped to
    #: the repository-relative path its files are stored under.
    outside: dict[str, str]
    #: Followed folders inside the repository, as repository-relative real
    #: paths. A file made there is in the graph only through a link.
    inside: list[str]


def _walk_symlinked_dirs(
    repo_root: Path,
    candidates: Iterable[str],
    ignore_patterns: list[str],
) -> _FollowedTree:
    """Follow the symlinked folders among *candidates* (#269).

    A link to a folder inside the repository lists that folder under its
    real path, so a file reached by a link and directly has one path. A link
    to a folder outside the repository lists it under the link's own path:
    the outside real path is never stored.

    A link is not followed when its own path is ignored, when its target is
    an ignored folder of the repository, or when it points at a folder that
    holds it or holds the repository (a cycle). Below a link, an ignore rule
    applies to the path through the link as well as the stored path. Each real folder is listed
    at most once, by device and inode, so links that point at each other
    cannot loop. At most ``CRG_MAX_FOLLOWED_FILES`` new files are taken, and
    the log says when that cap cuts the walk short. Symlinked files are
    never followed.
    """
    root = Path(repo_root).resolve()
    listed_names = {normalize_file_path(candidate) for candidate in candidates}
    limit = _max_followed_files()
    files: list[str] = []
    links: list[str] = []
    outside: dict[str, str] = {}
    inside_dirs: list[str] = []
    seen_links: set[str] = set()
    listed: set[tuple[int, int]] = set()
    taken = 0
    # Each link as (path on disk, path through the links that reached it).
    pending = deque(
        (path, path)
        for path in sorted(
            normalize_file_path(candidate)
            for candidate in listed_names
            if os.path.islink(repo_root / candidate)
        )
    )

    def _ignored(logical: str, via: str) -> bool:
        return _should_ignore(logical, ignore_patterns) or (
            via != logical and _should_ignore(via, ignore_patterns)
        )

    def _list(directory: Path, logical: str, via: str) -> bool:
        """List one followed folder; return False once the cap is reached."""
        nonlocal taken
        stack = [(directory, logical, via)]
        while stack:
            current, current_logical, current_via = stack.pop()
            try:
                info = current.stat()
                if (info.st_dev, info.st_ino) in listed:
                    continue
                listed.add((info.st_dev, info.st_ino))
                with os.scandir(current) as scan:
                    entries = sorted(scan, key=lambda entry: entry.name)
            except OSError as exc:
                logger.debug("Cannot list %s: %s", current, exc)
                continue
            folders: list[tuple[Path, str, str]] = []
            for entry in entries:
                entry_logical = f"{current_logical}/{entry.name}"
                entry_via = f"{current_via}/{entry.name}"
                try:
                    if entry.is_symlink() or _is_junction(entry):
                        # A link inside a followed folder gets the same checks.
                        pending.append((entry_logical, entry_via))
                    elif entry.is_dir(follow_symlinks=False):
                        if not _ignored(entry_logical, entry_via):
                            folders.append((Path(entry.path), entry_logical, entry_via))
                    elif entry.is_file(follow_symlinks=False):
                        if _ignored(entry_logical, entry_via):
                            continue
                        files.append(entry_logical)
                        if entry_logical not in listed_names:
                            taken += 1
                            if taken >= limit:
                                return False
                except OSError:  # pragma: no cover - vanished mid-scan
                    continue
            stack.extend(reversed(folders))
        return True

    capped = False
    while pending and not capped:
        link_rel, link_via = pending.popleft()
        if link_rel in seen_links:
            continue
        seen_links.add(link_rel)
        if _ignored(link_rel, link_via):
            continue
        link = root / link_rel
        target = Path(os.path.realpath(link))
        try:
            if not target.is_dir():
                # A symlinked file, or a broken link: neither is followed.
                continue
            info = target.stat()
        except OSError:
            continue
        holder = Path(os.path.realpath(link.parent))
        if target == holder or target in holder.parents:
            _report_once(
                root, link_rel, logging.INFO,
                "Not following %s: it points at a folder that holds it", link_rel,
            )
            continue
        if target == root or target in root.parents:
            _report_once(
                root, link_rel, logging.INFO,
                "Not following %s: it points at a folder that holds the repository",
                link_rel,
            )
            continue
        try:
            # Inside the repository: its files keep their own path.
            logical = target.relative_to(root).as_posix()
            inside = True
        except ValueError:
            # Outside: its files take the in-repo path of the link.
            logical = link_rel
            inside = False
        if inside and _should_ignore(logical, ignore_patterns):
            continue
        links.append(link_rel)
        if (info.st_dev, info.st_ino) in listed:
            continue
        if inside:
            inside_dirs.append(logical)
        else:
            outside[normalize_file_path(target)] = link_rel
        if not _list(target, logical, link_via):
            capped = True
    if capped:
        _report_once(
            root, "\0cap", logging.WARNING,
            "Stopped following symlinked folders after %d files "
            "(CRG_MAX_FOLLOWED_FILES); files past that point are left out of the graph",
            limit,
        )
    return _FollowedTree(files, links, outside, inside_dirs)


def _path_key(rel_path: str) -> str:
    """Spelling-blind key: case and Unicode form differ on some disks."""
    return unicodedata.normalize("NFC", rel_path).casefold()


def _followed_extra_files(
    repo_root: Path,
    candidates: list[str],
    ignore_patterns: list[str],
    parser: CodeParser,
) -> tuple[list[str], _FollowedTree]:
    """Return the parseable files only symlinked folders reach, and the walk.

    A file the inventory already lists, or one already taken under another
    spelling or another link, is left out, so each file is stored once.
    """
    listed = {normalize_file_path(candidate) for candidate in candidates}
    by_key: dict[str, list[str]] = {}
    for candidate in listed:
        by_key.setdefault(_path_key(candidate), []).append(candidate)
    tree = _walk_symlinked_dirs(repo_root, candidates, ignore_patterns)
    extra: list[str] = []
    taken: set[tuple[int, int]] = set()
    for rel_path in sorted(set(tree.files)):
        if rel_path in listed:
            continue
        full_path = repo_root / rel_path
        try:
            if any(
                os.path.samefile(full_path, repo_root / other)
                for other in by_key.get(_path_key(rel_path), [])
            ):
                continue
            info = full_path.stat()
        except OSError:
            continue
        if (info.st_dev, info.st_ino) in taken:
            continue
        if not _keep_candidate(repo_root, rel_path, ignore_patterns, parser):
            continue
        taken.add((info.st_dev, info.st_ino))
        extra.append(rel_path)
    return extra, tree


def _followed_tree(repo_root: Path, ignore_patterns: list[str]) -> _FollowedTree:
    """Walk the symlinked folders of the repository as a build would."""
    return _walk_symlinked_dirs(repo_root, _inventory_candidates(repo_root), ignore_patterns)


def _outermost(paths: Iterable[str]) -> set[str]:
    """Drop every path that sits inside another one of *paths*."""
    kept: list[str] = []
    for path in sorted(set(paths), key=len):
        if not any(path == other or path.startswith(other.rstrip("/") + "/") for other in kept):
            kept.append(path)
    return set(kept)


def _collect_files(
    repo_root: Path,
    recurse_submodules: bool | None = None,
    follow_symlinks: bool | None = None,
    on_inventory: Callable[[list[str]], None] | None = None,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Return ``(files, followed, outside)``: the inventory, the part of it
    that is there only because a symlinked folder was followed, and the
    followed folders outside the repository (real path to in-repo path).

    *on_inventory* sees the unfiltered paths before they are checked.
    """
    # Git lists the files while the ignore rules load: it waits on its own
    # processes, without the GIL.
    listed: list[list[str]] = []
    failed: list[BaseException] = []

    def list_inventory() -> None:
        try:
            listed.append(_inventory_candidates(repo_root, recurse_submodules))
        except BaseException as exc:  # re-raised below
            failed.append(exc)

    lister = threading.Thread(target=list_inventory, name="crg-inventory", daemon=True)
    lister.start()
    try:
        ignore_patterns = _load_ignore_patterns(repo_root)
        parser = _get_code_parser_cls()(repo_root)
    finally:
        lister.join()
    if failed:
        raise failed[0]
    candidates = listed[0]
    if on_inventory is not None:
        on_inventory(candidates)
    files = _keep_candidates(repo_root, candidates, ignore_patterns, parser)
    if not follow_symlinks_enabled(follow_symlinks):
        return files, [], {}
    followed, tree = _followed_extra_files(repo_root, candidates, ignore_patterns, parser)
    return files + followed, followed, tree.outside


def collect_all_files(
    repo_root: Path,
    recurse_submodules: bool | None = None,
    follow_symlinks: bool | None = None,
) -> list[str]:
    """Collect all parseable files in the repo, respecting ignore patterns.

    Args:
        repo_root: Repository root directory.
        recurse_submodules: If True, include files from git submodules.
            When *None*, falls back to ``CRG_RECURSE_SUBMODULES`` env var.
        follow_symlinks: If True, also collect files in symlinked folders,
            under paths inside the repository. When *None*, falls back to
            ``CRG_FOLLOW_SYMLINKS``. Default: off.
    """
    return _collect_files(repo_root, recurse_submodules, follow_symlinks)[0]


def _load_followed_files(store: GraphStore) -> set[str]:
    """Stored paths a followed symlinked folder put in the graph."""
    raw = store.get_metadata(_FOLLOWED_FILES_KEY)
    if not raw or not isinstance(raw, str):
        return set()
    try:
        value = json.loads(raw)
    except ValueError:
        logger.warning("Ignoring unreadable %s metadata", _FOLLOWED_FILES_KEY)
        return set()
    if not isinstance(value, list):
        return set()
    return {path for path in value if isinstance(path, str)}


def followed_files(store: GraphStore) -> set[str]:
    """Stored paths the graph reached through a followed symlinked folder.

    Tools that read a file back pass this to :func:`path_within_repo`, so a
    file behind a link the user asked to follow is read through its in-repo
    path while every other path outside the repository is still refused.
    """
    return _load_followed_files(store)


def _load_followed_dirs(store: GraphStore) -> dict[str, str]:
    """Followed folders outside the repository: real path to in-repo path."""
    raw = store.get_metadata(_FOLLOWED_DIRS_KEY)
    if not raw or not isinstance(raw, str):
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        logger.warning("Ignoring unreadable %s metadata", _FOLLOWED_DIRS_KEY)
        return {}
    if not isinstance(value, dict):
        return {}
    return {
        real: logical for real, logical in value.items()
        if isinstance(real, str) and isinstance(logical, str)
    }


def _store_followed(store: GraphStore, paths: set[str], dirs: dict[str, str]) -> None:
    """Record what followed symlinked folders put in the graph.

    Nothing is written for a graph that never used the option.
    """
    if store.get_metadata(_FOLLOWED_FILES_KEY) is not None or paths:
        if _load_followed_files(store) != paths or store.get_metadata(_FOLLOWED_FILES_KEY) is None:
            store.set_metadata(_FOLLOWED_FILES_KEY, json.dumps(sorted(paths)))
    if store.get_metadata(_FOLLOWED_DIRS_KEY) is not None or dirs:
        if _load_followed_dirs(store) != dirs or store.get_metadata(_FOLLOWED_DIRS_KEY) is None:
            store.set_metadata(_FOLLOWED_DIRS_KEY, json.dumps(dirs, sort_keys=True))


def _relink_prefixes(repo_root: Path, dirs: dict[str, str]) -> list[tuple[str, str]]:
    """``(real prefix, in-repo prefix)`` pairs, longest real prefix first."""
    return sorted(
        (
            (real.rstrip("/") + "/", normalize_file_path(Path(repo_root) / logical) + "/")
            for real, logical in dirs.items()
        ),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )


def _relinked(value: str, prefixes: list[tuple[str, str]]) -> str:
    for real, logical in prefixes:
        if value.startswith(real):
            return logical + value[len(real):]
        if value == real[:-1]:
            return logical[:-1]
    return value


def _relink_edges(edges: list, repo_root: Path, dirs: dict[str, str]) -> None:
    """Point edges at the in-repo path of files behind a followed link.

    Import resolution resolves symlinks, so an import between two files in a
    linked folder outside the repository would otherwise name the outside
    real path, which the graph never stores.
    """
    if not dirs:
        return
    prefixes = _relink_prefixes(repo_root, dirs)
    for edge in edges:
        edge.source = _relinked(edge.source, prefixes)
        edge.target = _relinked(edge.target, prefixes)


def _relink_stored_edges(store: GraphStore, repo_root: Path, dirs: dict[str, str]) -> None:
    """The same, for edges the post-build resolvers wrote."""
    for real, logical in _relink_prefixes(repo_root, dirs):
        store.relocate_edge_targets(real, logical)


def path_within_repo(
    repo_root: Path | str,
    path: Path | str,
    followed: Iterable[str] = (),
) -> bool:
    """Whether *path* may be read (or edited) as part of the repository.

    Its real path must lie inside the repository, or it must be one of the
    *followed* paths (see :func:`followed_files`): a file the graph reached
    through a symlinked folder the user asked to follow, read through its
    in-repo path. Any other path outside the repository is refused, whether
    it gets there with ``..`` or through a link nobody followed.
    """
    root = Path(repo_root).resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        candidate.resolve().relative_to(root)
        return True
    except (OSError, RuntimeError, ValueError):
        pass
    lexical = Path(os.path.normpath(candidate))
    try:
        lexical.relative_to(root)
    except ValueError:
        return False
    return normalize_file_path(lexical) in set(followed)


def _plain_relative(rel_path: str) -> bool:
    """Whether ``os.path.normpath`` leaves the POSIX relative path as it is."""
    return bool(rel_path) and not rel_path.startswith("/") and all(
        part not in ("", ".", "..") for part in rel_path.split("/")
    )


def _plain_root_prefix(repo_root: Path) -> str | None:
    """*repo_root* and a slash, when paths below it may be split as text.

    For a POSIX root that ``os.path.normpath`` leaves as it is, a stored path
    spelled as that prefix and a :func:`_plain_relative` rest is already in
    the spelling ``Path`` gives it, so the rest is exactly what
    :func:`_relative_posix` returns for it. ``None`` where that does not hold.
    """
    if os.name != "posix":
        return None
    root_text = str(repo_root)
    if (
        not root_text.startswith("/")
        or root_text.startswith("//")
        or root_text == "/"
        or os.path.normpath(root_text) != root_text
    ):
        return None
    return root_text + "/"


def _split_below(stored: str, prefix: str | None) -> str | None:
    """The plain relative rest of *stored* below *prefix*, or ``None``."""
    if prefix is None or not stored.startswith(prefix):
        return None
    rest = stored[len(prefix):]
    return rest if _plain_relative(rest) else None


def _linked_directory(root: str, directory: str, seen: dict[str, bool]) -> bool:
    """Whether *directory* (POSIX, relative to *root*) or an ancestor is a link.

    :func:`_outside_or_below_symlink` for a plain relative file path, with
    each directory's answer kept in *seen* so siblings share their parents'.
    """
    known = seen.get(directory)
    if known is not None:
        return known
    answer = _linked_directory(root, os.path.dirname(directory), seen) or os.path.islink(
        f"{root}/{directory}"
    )
    seen[directory] = answer
    return answer


def _regular_not_link(path: str | Path) -> bool:
    """``path.is_file() and not path.is_symlink()`` with one ``lstat``."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except (OSError, ValueError):
        return False


def _outside_or_below_symlink(repo_root: Path, rel_path: str) -> bool:
    """Whether *rel_path* leaves the repository or goes through a symlink."""
    candidate = Path(os.path.normpath(repo_root / rel_path))
    try:
        relative = candidate.relative_to(repo_root)
    except ValueError:
        return True
    current = repo_root
    for part in relative.parts[:-1]:
        current = current / part
        if os.path.islink(current):
            return True
    return False


def _followed_files_delta(
    repo_root: Path,
    store: GraphStore,
    follow: bool,
    ignore_patterns: list[str],
    parser: CodeParser,
) -> tuple[list[str], list[str], set[str] | None, dict[str, str]]:
    """Compare what symlinked folders reach now with what the graph holds.

    Returns ``(new, gone, record, outside)``: repository-relative files a
    followed folder reaches that the graph does not hold yet; stored paths
    that were in the graph only through a followed folder and no longer are
    (the link went, or the option is off), or that sit in a followed folder
    inside the repository where a build would not take them (the watcher
    indexes a new file by its own path, before any link rule is applied);
    the new record, or ``None`` when there is nothing to compare; and the
    followed folders outside the repository. A graph that never used the
    option costs nothing.
    """
    recorded = _load_followed_files(store)
    if not follow and not recorded:
        return [], [], None, {}
    candidates = _inventory_candidates(repo_root)
    if not candidates:
        # No inventory to compare with: leave the graph as it is.
        return [], [], None, _load_followed_dirs(store)
    listed = {normalize_file_path(repo_root / candidate) for candidate in candidates}
    followed: list[str] = []
    outside: dict[str, str] = {}
    inside: list[str] = []
    if follow:
        followed, tree = _followed_extra_files(repo_root, candidates, ignore_patterns, parser)
        outside = tree.outside
        inside = [normalize_file_path(repo_root / folder) + "/" for folder in tree.inside]
    record = {normalize_file_path(repo_root / rel_path) for rel_path in followed}
    stored = set(store.get_all_files())
    new = [
        rel_path for rel_path in followed
        if normalize_file_path(repo_root / rel_path) not in stored
    ]
    gone = sorted(
        path for path in stored
        if path not in record and path not in listed
        and (path in recorded or any(path.startswith(folder) for folder in inside))
    )
    return new, gone, record, outside


def _reconcile_stale_files(
    repo_root: Path,
    store: GraphStore,
    current_files: list[str] | None = None,
    *,
    known_text: set[str] | None = None,
    remove: bool = True,
) -> list[str]:
    """Remove graph files absent from the current parseable repository inventory.

    ``known_text`` holds stored spellings already read and found not binary in
    this update, so they are not read again just to repeat that check.

    When *remove* is False, only identify stale paths so callers can capture
    flow/community state before the permanent delete (#569).
    """
    stored_files = set(store.get_all_files())
    current_paths: set[str]
    if current_files is not None:
        current_paths = {
            normalize_file_path(repo_root / file_path) for file_path in current_files
        }
    else:
        ignore_patterns = _load_ignore_patterns(repo_root)
        parser = _get_code_parser_cls()(repo_root)
        current_paths = set()
        # A stored file below a folder that is now a link (out of the
        # repository, or not followed) is stale, and is not opened to find
        # out: the same rule ``incremental_update`` applies to changed files.
        followed = _load_followed_files(store)
        linked_parents: dict[str, bool] = {}
        linked_dirs: dict[str, bool] = {"": False}
        root_text = str(repo_root)
        posix = os.name == "posix"
        # The memoised link check spells paths as the root and the relative
        # path joined; it stands in only where normpath changes neither.
        plain_root = posix and os.path.normpath(root_text) == root_text
        prefix = _plain_root_prefix(repo_root)
        for stored_file in stored_files:
            plain = _split_below(stored_file, prefix)
            path: str | Path
            if plain is not None:
                # Already the spelling ``Path`` gives it (see _plain_root_prefix).
                path, relative = stored_file, plain
            else:
                path = Path(stored_file)
                try:
                    relative = (
                        _relative_posix(path, repo_root) if posix
                        else str(path.relative_to(repo_root))
                    )
                except ValueError:
                    continue
            parent = os.path.dirname(relative)
            if parent not in linked_parents:
                linked_parents[parent] = (
                    _linked_directory(root_text, parent, linked_dirs)
                    if plain_root and _plain_relative(relative)
                    else _outside_or_below_symlink(repo_root, relative)
                )
            if linked_parents[parent] and stored_file not in followed:
                continue
            if (
                _regular_not_link(path)
                and not _should_ignore(relative, ignore_patterns)
                and parser.detect_language(Path(path)) is not None
                and (
                    (known_text is not None and stored_file in known_text)
                    or not _is_binary(Path(path))
                )
            ):
                current_paths.add(stored_file)
    stale_files = sorted(stored_files - current_paths)
    if stale_files and remove:
        restore_csharp_references(store, stale_files)
        store.remove_files_permanently(stale_files, stored_paths=True)
    return stale_files


def _assert_graph_matches_root(repo_root: Path, store: GraphStore) -> None:
    """Refuse an incremental reconciliation anchored to a different root.

    Authoritative File nodes identify the root a graph was built with. Every
    marker must be under the requested root: partial overlap can otherwise
    delete valid files in a parent or sibling repository (#909). Orphan-only
    databases have no File markers and retain the purge behavior from #861.
    """
    file_paths = store.get_file_marker_paths()
    if not file_paths:
        return
    prefix = normalize_file_path(repo_root)
    prefix = prefix if prefix.endswith("/") else prefix + "/"
    foreign_paths = [
        normalize_file_path(path) for path in file_paths
        if not normalize_file_path(path).startswith(prefix)
    ]
    if not foreign_paths:
        return
    sample = sorted(foreign_paths)[0]
    raise RuntimeError(
        f"the graph holds {len(foreign_paths)} file(s) such as {sample!r} outside "
        f"{str(repo_root)!r}; it was built with a different "
        "repository root. Rebuild it, or retry with the root it was built "
        "with, instead of reconciling every file away."
    )


#: How many markers the two filesystem probes below look at. They only have
#: to establish which root the graph is anchored to, and every marker in one
#: graph shares that root, so a handful is as conclusive as all of them.
_ROOT_PROBE_LIMIT = 25


def assert_graph_serves_root(repo_root: Path, store: GraphStore) -> None:
    """Refuse to *answer* from a graph built for a different repository.

    ``_assert_graph_matches_root`` guards the write side only: it runs during
    incremental reconciliation, where a wrong root would purge files. Every
    read-only consumer opened the same database without asking, so dropping
    one repository's ``graph.db`` into another repository (a copied file, a
    restored CI cache) served that repository's symbols and absolute paths
    under this repository's name, and exited 0 while doing it.

    Refusing to answer is not destructive the way purging is, so this check
    is deliberately narrower than the write-side one: it fires only on an
    unambiguously foreign graph. Four things are not that, and pass:

    * a graph with no authoritative File markers at all;
    * a graph of repo-relative paths, which carry no root identity;
    * a different spelling of the same root (macOS ``/var`` against
      ``/private/var``, a symlinked checkout) — resolved before comparing;
    * a graph whose files are not on this machine at all, which is stale or
      synthetic rather than another live checkout being served.
    """
    # Materialised, not consumed lazily: this runs on every command, so a
    # store that answers with something other than a list of paths must skip
    # the check rather than take the process down with it.
    markers = [str(path) for path in store.get_file_marker_paths()]
    absolute = [path for path in markers if Path(path).is_absolute()]
    if not absolute:
        return

    prefix = normalize_file_path(_canonical_repo_root(repo_root))
    prefix = prefix if prefix.endswith("/") else prefix + "/"
    if any(normalize_file_path(path).startswith(prefix) for path in absolute):
        return

    probe = absolute[:_ROOT_PROBE_LIMIT]
    if any(
        normalize_file_path(os.path.realpath(path)).startswith(prefix)
        for path in probe
    ):
        return

    elsewhere = next((path for path in probe if Path(path).exists()), None)
    if elsewhere is None:
        logger.debug(
            "Graph at %s holds no file under %s and none on this machine; "
            "treating it as stale rather than as another repository's graph.",
            store.db_path,
            repo_root,
        )
        return

    raise GraphRootMismatchError(
        f"the graph at {store.db_path} was built for a different repository "
        f"root: none of its {len(absolute)} file(s), such as "
        f"{normalize_file_path(elsewhere)}, are under {repo_root}. Run "
        "`code-review-graph build` here, or point --repo at the root it was "
        "built for."
    )


_MAX_DEPENDENT_HOPS = env_int("CRG_DEPENDENT_HOPS", 2)
_MAX_DEPENDENT_FILES = 500
# Dependents whose edges are re-saved per transaction. Each commit holds the
# write lock only for its own batch, so other writers still get turns.
_EDGE_WRITE_BATCH = 64
# Files grouped_writes() commits together during an update (CRG_FAST_ENGINE).
_GROUPED_WRITE_FILES = 256
# Share of the edge rows an update must replace before it writes them with the
# edge indexes dropped (CRG_FAST_ENGINE): rebuilding the indexes costs about
# what updating them for 40% of the rows does.
_BULK_EDGE_SHARE = 0.5


def _single_hop_dependents(store: GraphStore, file_path: str) -> set[str]:
    """Find files that directly depend on *file_path* (single hop).

    A file depends on *file_path* when it imports it, or when one of its
    edges calls, imports, inherits or implements a node defined in it.
    """
    return store.get_direct_dependent_files(file_path)


# These languages are parsed by bounded fallbacks or config readers, so no
# grammar package is loaded for them and probing one only costs a subprocess.
_NO_GRAMMAR_LANGUAGES = frozenset({"rescript", "vbnet", "yaml", "properties"})


def _prewarm_parser_probes(parser: Any, rel_paths: list[str]) -> None:
    """Pre-warm grammar load probes concurrently before spawning worker pool."""
    try:
        from . import parser as parser_mod
    except Exception:
        return
    probe_fn = getattr(parser_mod, "_parser_load_probe_succeeds", None)
    if getattr(probe_fn, "__qualname__", "") != "_parser_load_probe_succeeds":
        return
    ext_map = getattr(parser, "_extension_map", None)
    if not isinstance(ext_map, dict):
        return
    grammars: set[str] = set()
    for rel_path in rel_paths:
        suffix = Path(rel_path).suffix.lower()
        lang = ext_map.get(suffix)
        if not lang:
            continue
        if lang == "notebook":
            grammars.add("python")
        elif lang == "vue":
            grammars.update(("vue", "javascript", "typescript", "html"))
        elif lang == "svelte":
            grammars.update(("svelte", "javascript", "typescript", "html"))
        elif lang == "blade":
            grammars.update(("php", "html"))
        elif lang == "c" and suffix == ".h":
            grammars.update(("c", "cpp"))
        elif lang in _NO_GRAMMAR_LANGUAGES:
            continue
        else:
            grammars.add(lang)
    custom = getattr(parser, "_custom_languages", None) or {}
    grammars = {
        getattr(custom.get(g), "grammar", None) or g for g in grammars
    }
    unprobed = [
        g for g in grammars if g not in parser_mod._PARSER_PROBE_RESULTS
    ]
    if not unprobed:
        return
    if len(unprobed) > 1 and parser_mod.fast_engine_enabled():
        unprobed = _batch_probe_grammars(parser_mod, unprobed)
        if not unprobed:
            return
    if len(unprobed) == 1:
        probe_fn(unprobed[0])
        return
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=min(len(unprobed), _MAX_PARSE_WORKERS)
    ) as pool:
        list(pool.map(probe_fn, unprobed))


_BATCH_PROBE_CODE = (
    "from tree_sitter_language_pack import get_parser\n"
    "import sys\n"
    "for grammar in sys.argv[1:]:\n"
    "    try:\n"
    "        get_parser(grammar)\n"
    "    except Exception:\n"
    "        continue\n"
    "    print(grammar, flush=True)\n"
)


def _batch_probe_grammars(parser_mod: Any, grammars: list[str]) -> list[str]:
    """Probe *grammars* in one child process; return the ones still unprobed.

    Used with ``CRG_FAST_ENGINE``. A process per grammar costs an interpreter
    start each. One child loads them all in turn and prints each grammar that
    loads. Only those are recorded. A grammar that fails, crashes the child, or
    is not reached before the timeout is returned, so it still gets its own
    probe with its own failure detail and warning.
    """
    probe = getattr(parser_mod, "_run_parser_load_probe", None)
    if getattr(probe, "__qualname__", "") != "_run_parser_load_probe":
        # A replaced probe (tests) decides each grammar itself.
        return grammars
    try:
        completed = subprocess.run(
            [sys.executable, "-c", _BATCH_PROBE_CODE, *grammars],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=parser_mod._parser_load_timeout_seconds(),
            check=False,
            env=parser_mod._parser_probe_env(),
        )
        output = completed.stdout
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or b""
    except OSError as exc:
        logger.debug("batched grammar probe failed: %s", exc)
        return grammars
    if isinstance(output, str):
        output = output.encode()
    lines = output.decode("utf-8", errors="replace").split("\n")
    # The last line is complete only when it ends in a newline.
    loaded = set(lines[:-1]) & set(grammars)
    if not loaded:
        return grammars
    with parser_mod._PARSER_PROBE_LOCK:
        for grammar in loaded:
            if parser_mod._PARSER_PROBE_RESULTS.get(grammar) is None:
                parser_mod._PARSER_PROBE_RESULTS[grammar] = True
                parser_mod._PARSER_PROBE_FAILURE_DETAILS.pop(grammar, None)
    return [grammar for grammar in grammars if grammar not in loaded]


class DependentList(list):
    """A ``list[str]`` with a ``.truncated`` flag.

    When :func:`find_dependents` hits ``_MAX_DEPENDENT_FILES`` it truncates
    the result and sets ``truncated = True`` so callers can distinguish a
    complete expansion from a capped one.  See issue #261.

    This is a transparent ``list`` subclass — existing callers that iterate,
    ``len()``, or slice continue to work unchanged; only callers that
    specifically check ``.truncated`` benefit from the signal.
    """

    truncated: bool

    def __init__(self, items: list, *, truncated: bool = False) -> None:
        super().__init__(items)
        self.truncated = truncated


def find_dependents(
    store: GraphStore,
    file_path: str,
    max_hops: int = _MAX_DEPENDENT_HOPS,
    _batched: bool = True,
) -> DependentList:
    """Find files that import from or depend on the given file.

    Performs up to *max_hops* iterations of expansion (default 2).
    Stops early if the total exceeds 500 files.

    Returns a :class:`DependentList` — a regular ``list[str]`` that also
    carries a ``.truncated`` flag.  When ``truncated is True`` the
    returned list is capped at ``_MAX_DEPENDENT_FILES`` and the full
    set of dependents was not explored.  See issue #261.

    A hop over several files asks the store once for all of them. That gives
    the same set as one query per file, but the set keeps its members in
    another order, and a capped list is the first ``_MAX_DEPENDENT_FILES``
    of that order. So a walk that reaches the cap is run again one file at a
    time, which keeps the files it returns.
    """
    all_dependents: set[str] = set()
    visited: set[str] = {file_path}
    frontier: set[str] = {file_path}
    for _hop in range(max_hops):
        next_frontier: set[str] = set()
        if (
            _batched and len(frontier) > 1
            and all(normalize_file_path(fp) == fp for fp in frontier)
        ):
            # Each path is its own normal form, so the per-file answers drop
            # only spellings already visited: their union is the batch's.
            next_frontier = store.get_direct_dependent_files_of_all(sorted(frontier)) - visited
            all_dependents.update(next_frontier)
        else:
            for fp in frontier:
                deps = _single_hop_dependents(store, fp)
                new_deps = deps - visited
                all_dependents.update(new_deps)
                next_frontier.update(new_deps)
        visited.update(next_frontier)
        frontier = next_frontier
        if not frontier:
            break
        if len(all_dependents) > _MAX_DEPENDENT_FILES:
            if _batched:
                return find_dependents(store, file_path, max_hops, _batched=False)
            logger.warning(
                "Dependent expansion capped at %d files for %s",
                len(all_dependents),
                file_path,
            )
            return DependentList(
                list(all_dependents)[:_MAX_DEPENDENT_FILES],
                truncated=True,
            )
    return DependentList(list(all_dependents))


def _parse_single_file(
    args: tuple[str, ...], blobs: bool = False,
) -> tuple[str, Any, Any, str | None, str]:
    """Parse one file in a process- or thread-pool worker.

    *args* is ``(rel_path, repo_root)``, optionally followed by the directory
    and fingerprint a build saves comparison summaries under (see
    :func:`_save_build_summary`).

    Returns ``(rel_path, nodes, edges, error_or_none, file_hash)``. With
    *blobs*, a file the native extractor parsed comes back as
    ``(rel_path, RowsBlob, None, None, file_hash)`` for the native store.
    Must be a module-level function so ``ProcessPoolExecutor`` can
    serialise it across processes.
    """
    rel_path, repo_root_str = args[0], args[1]
    summary_dir = args[2] if len(args) > 2 else None
    fingerprint = args[3] if len(args) > 3 else None
    abs_path = Path(repo_root_str) / rel_path
    try:
        raw = abs_path.read_bytes()
        fhash = hashlib.sha256(raw).hexdigest()
        parser = getattr(_PARSE_WORKER_STATE, "parser", None)
        parser_repo_root = getattr(_PARSE_WORKER_STATE, "repo_root", None)
        if parser is None or parser_repo_root != repo_root_str:
            parser = _new_worker_parser(repo_root_str)
            _PARSE_WORKER_STATE.parser = parser
            _PARSE_WORKER_STATE.repo_root = repo_root_str
            if summary_dir is not None and fingerprint is not None:
                parser.use_python_skeletons(
                    Path(summary_dir).parent / _MODULE_FACT_DIR, fingerprint,
                )
            if summary_dir is not None:
                from .parser import use_parser_probe_record

                use_parser_probe_record(Path(summary_dir).parent / _PARSER_PROBE_RECORD_NAME)
        blob = _python_rows_blob(parser, abs_path, raw, fhash)
        rows = None
        if blob is not None:
            from .fast_parser import rows_blob, rows_to_infos

            if blobs:
                rows = rows_blob(blob)
            if rows is None:
                _, _, nodes, edges = rows_to_infos(blob)
            elif summary_dir is not None:
                # The build summary reads only the importer-visible edges.
                _, _, nodes, edges = rows_to_infos(blob, _IMPORTER_VISIBLE_EDGE_KINDS)
        else:
            nodes, edges = parser.parse_bytes(abs_path, raw)
        if summary_dir is not None:
            _save_build_summary(
                parser, abs_path, raw, fhash, Path(summary_dir), fingerprint, nodes, edges,
            )
        if rows is None and blobs:
            rows = _jsts_rows(parser, abs_path, raw, fhash, nodes, edges)
        if rows is not None:
            return (rel_path, rows, None, None, fhash)
        return (rel_path, nodes, edges, None, fhash)
    except Exception as e:
        return (rel_path, [], [], str(e), "")


_JSTS_SUFFIXES = frozenset({".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".mts", ".cts"})


def _jsts_rows(
    parser: Any, abs_path: Path, raw: bytes, fhash: str, nodes: list, edges: list,
) -> Any:
    """A JS/TS file's parsed rows as a ``RowsBlob`` for the native store, or None.

    The worker encodes the rows itself, so the main process neither unpickles
    ``NodeInfo`` objects nor converts them before the native store reads them.
    Only under ``CRG_FAST_ENGINE`` with a native JS/TS grammar; the blob holds
    exactly the rows ``parse_bytes`` returned.
    """
    if abs_path.suffix not in _JSTS_SUFFIXES:
        return None
    from .fast_parser import jsts_rows_blob

    return jsts_rows_blob(parser, abs_path, raw, fhash, nodes, edges)


def _python_rows_blob(parser: Any, abs_path: Path, raw: bytes, fhash: str) -> bytes | None:
    """The native ``rows`` blob of a ``.py`` file, or None to parse it the legacy way.

    Only under ``CRG_FAST_ENGINE`` with ``crg_fast`` installed; the blob holds
    exactly the rows ``parse_bytes`` returns for the same bytes.
    """
    if not abs_path.name.endswith(".py"):
        return None
    from .fast_parser import is_fast_parser, parse_python_rows
    from .parser import CodeParser as _CodeParser

    if (
        not isinstance(parser, _CodeParser)
        or not is_fast_parser(parser)
        or parser.detect_language(abs_path, raw) != "python"
    ):
        return None

    return parse_python_rows(parser, abs_path, raw, fhash)


def parse_single_file_rows(args: tuple[str, ...]) -> tuple[str, str, bytes | None, str | None]:
    """Parse one ``.py`` file in a worker and return ``(rel_path, hash, blob, error)``.

    *blob* is the ``rows`` encoding of the file (see ``fast_engine/src/rows.rs``)
    for the native store; it is None when the file needs the legacy parser.
    """
    rel_path, repo_root_str = args[0], args[1]
    abs_path = Path(repo_root_str) / rel_path
    try:
        raw = abs_path.read_bytes()
        fhash = hashlib.sha256(raw).hexdigest()
        parser = getattr(_PARSE_WORKER_STATE, "parser", None)
        if parser is None or getattr(_PARSE_WORKER_STATE, "repo_root", None) != repo_root_str:
            parser = _new_worker_parser(repo_root_str)
            _PARSE_WORKER_STATE.parser = parser
            _PARSE_WORKER_STATE.repo_root = repo_root_str
        return (rel_path, fhash, _python_rows_blob(parser, abs_path, raw, fhash), None)
    except Exception as e:
        return (rel_path, "", None, str(e))


def _save_build_summary(
    parser: Any, abs_path: Path, source: bytes, file_hash: str,
    copy_dir: Path, fingerprint: str | None, nodes: list, edges: list,
) -> None:
    """Save the comparison summary of a Python file a build just parsed.

    It is what :func:`_changed_symbol_names` computes for these bytes, so the
    first update of the file after the build reads it instead of parsing the
    stored bytes again. Only the summary is lost on failure.
    """
    if not abs_path.name.endswith(".py") or fingerprint is None or abs_path.is_symlink():
        return
    try:
        view = parser.python_importer_view(abs_path, source)
        own = normalize_file_path(abs_path.resolve())
        summary = json.loads(json.dumps(_comparison_summary(view, nodes, edges, own)))
    except Exception as exc:  # noqa: BLE001 - the update parses the bytes instead
        logger.debug("No build summary for %s: %s", abs_path, exc)
        return
    _write_summary(copy_dir, file_hash, fingerprint, summary)



def _parse_chunk_sharing_caches(
    args_chunk: list[tuple[str, ...]],
    seed: list,
    blobs: bool = False,
) -> tuple[list, int, list]:
    """Parse *args_chunk* in a process worker that shares its module caches.

    *seed* holds Python module-cache entries other workers computed; they are
    installed first. Returns the parse results, this worker's pid and the
    cache entries it computed that no other worker has been sent by it yet.
    """
    from .parser import python_module_cache_entries, seed_python_module_caches

    shared = getattr(_PARSE_WORKER_STATE, "shared_cache_keys", None)
    if shared is None:
        shared = _PARSE_WORKER_STATE.shared_cache_keys = set()
    seed_python_module_caches(seed, shared)
    if blobs:
        results = [_parse_single_file(args, blobs=True) for args in args_chunk]
    else:
        results = [_parse_single_file(args) for args in args_chunk]
    return results, os.getpid(), python_module_cache_entries(shared)



def _shared_parse_chunks(
    args_list: list[tuple[str, ...]],
    chunksize: int,
    workers: int,
) -> tuple[list[list[tuple[str, ...]]], list[int]]:
    """Split *args_list* into ordered chunks; a very large file gets its own.

    Returns the chunks and the indexes of the single-file chunks whose file
    holds more than a ``workers * 4``-th of all the bytes.
    """
    sizes = []
    for args in args_list:
        try:
            sizes.append((Path(args[1]) / args[0]).stat().st_size)
        except OSError:
            sizes.append(0)
    limit = max(1, sum(sizes) // (workers * 4))
    chunks: list[list[tuple[str, ...]]] = []
    heavy: list[int] = []
    current: list[tuple[str, ...]] = []
    for args, size in zip(args_list, sizes):
        if size > limit:
            if current:
                chunks.append(current)
                current = []
            heavy.append(len(chunks))
            chunks.append([args])
            continue
        current.append(args)
        if len(current) == chunksize:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks, heavy


def _parse_sharing_caches(
    executor: concurrent.futures.Executor,
    args_list: list[tuple[str, ...]],
    chunksize: int,
    workers: int,
    blobs: bool = False,
) -> Iterator[tuple[str, Any, Any, str | None, str]]:
    """``executor.map(_parse_single_file, args_list)`` that shares module caches.

    Each process worker would otherwise read and summarise the same imported
    Python modules again (star exports, return annotations, ``sys.modules``
    swaps). Entries a worker computes come back with its results and go out
    with later chunks to the other workers. Every shared entry is a function
    of its module file alone, so a parse reads the same answer either way.
    Results are yielded in the order of *args_list*.
    """
    chunks, heavy = _shared_parse_chunks(args_list, chunksize, workers)
    # A file far larger than the rest goes out first, alone: the caller takes
    # results in order, so a late one holds up storing everything after it.
    order = heavy + [index for index in range(len(chunks)) if index not in set(heavy)]
    window = workers * _SHARED_PARSE_WINDOW
    log: list = []
    seen: dict[int, int] = {}
    futures: dict[int, concurrent.futures.Future] = {}
    cond = threading.Condition()
    state: dict[str, Any] = {"stop": False, "error": None}

    def feed() -> None:
        # Its own thread, so a chunk goes out as soon as one comes back even
        # while the caller is busy storing results.
        in_flight: dict[concurrent.futures.Future, int] = {}
        next_chunk = 0
        try:
            while True:
                with cond:
                    while (
                        not state["stop"] and next_chunk < len(chunks)
                        and len(in_flight) < window
                    ):
                        start = min(seen.values()) if len(seen) >= workers else 0
                        chunk_index = order[next_chunk]
                        future = executor.submit(
                            _parse_chunk_sharing_caches, chunks[chunk_index], log[start:],
                            blobs,
                        )
                        in_flight[future] = len(log)
                        futures[chunk_index] = future
                        next_chunk += 1
                        cond.notify_all()
                if not in_flight:
                    return
                done, _ = concurrent.futures.wait(
                    in_flight, return_when=concurrent.futures.FIRST_COMPLETED,
                )
                with cond:
                    for future in done:
                        sent = in_flight.pop(future)
                        if future.exception() is None:
                            _, pid, entries = future.result()
                            log.extend(entries)
                            seen[pid] = max(seen.get(pid, 0), sent)
        except BaseException as exc:  # handed to the caller, which re-raises it
            with cond:
                state["error"] = exc
                cond.notify_all()

    feeder = threading.Thread(target=feed, name="crg-parse-feeder", daemon=True)
    feeder.start()
    try:
        for index in range(len(chunks)):
            with cond:
                while index not in futures and state["error"] is None:
                    cond.wait()
                if index not in futures:
                    raise state["error"]
                head = futures.pop(index)
            results, _, _ = head.result()
            yield from results
    finally:
        with cond:
            state["stop"] = True
            cond.notify_all()
        feeder.join()


def _parse_results(
    executor: concurrent.futures.Executor,
    args_list: list[tuple[str, ...]],
    chunksize: int,
    blobs: bool = False,
) -> Iterator[tuple[str, Any, Any, str | None, str]]:
    """Parse *args_list* on *executor*, sharing module caches under the fast engine.

    With *blobs*, natively parsed files come back as a ``RowsBlob`` (see
    :func:`_parse_single_file`).
    """
    from .parser import fast_engine_enabled

    if fast_engine_enabled() and isinstance(executor, concurrent.futures.ProcessPoolExecutor):
        return _parse_sharing_caches(
            executor, args_list, chunksize, _MAX_PARSE_WORKERS, blobs,
        )
    return executor.map(_parse_single_file, args_list, chunksize=chunksize)


def _canonical_repo_root(repo_root: Path) -> Path:
    """Return one stable identity for a repository root.

    Graph paths are anchored to the root supplied by the caller. Resolving the
    root once prevents equivalent spellings (notably ``.`` and an absolute
    path) from looking like two different repositories during reconciliation.
    """
    return Path(repo_root).expanduser().resolve()


def _with_build_cache(build: Callable[..., dict]) -> Callable[..., dict]:
    """Run *build* with the store's larger build-time page cache."""
    @wraps(build)
    def run(*args: Any, **kwargs: Any) -> dict:
        store = kwargs["store"] if "store" in kwargs else args[1]
        with store.build_cache():
            return build(*args, **kwargs)
    return run


@_with_build_cache
def full_build(
    repo_root: Path,
    store: GraphStore,
    recurse_submodules: bool | None = None,
    enrich: bool | None = None,
    follow_symlinks: bool | None = None,
    *,
    defer_target_refresh: bool = False,
) -> dict:
    """Full rebuild of the entire graph.

    *defer_target_refresh* leaves the target-resolution refresh to a caller
    that runs it after its own resolver passes, and says so with
    ``target_refresh_owed`` in the result.

    Args:
        repo_root: Repository root directory.
        store: Graph database store.
        recurse_submodules: If True, include files from git submodules.
            When *None*, falls back to ``CRG_RECURSE_SUBMODULES`` env var.
        enrich: If True, resolve Python method calls with Jedi (the
            ``enrichment`` extra). When *None*, falls back to
            ``CRG_ENABLE_ENRICHMENT``. Off by default.
        follow_symlinks: If True, also index files in symlinked folders,
            under paths inside the repository. When *None*, falls back to the
            ``CRG_FOLLOW_SYMLINKS`` env var. Default: off.
    """
    started: list[_StartedPool] = []
    try:
        return _full_build(
            repo_root, store, recurse_submodules, enrich, follow_symlinks,
            defer_target_refresh, started,
        )
    finally:
        # A pool started early that the parse did not take.
        for pool in started:
            pool.discard()


def _full_build(
    repo_root: Path,
    store: GraphStore,
    recurse_submodules: bool | None,
    enrich: bool | None,
    follow_symlinks: bool | None,
    defer_target_refresh: bool,
    started: list[_StartedPool],
) -> dict:
    """:func:`full_build`; *started* receives a parse pool started early."""
    repo_root = _canonical_repo_root(repo_root)
    store.bind_repo_root(repo_root)
    parser = _get_code_parser_cls()(repo_root)
    files, followed, followed_dirs = _collect_files(
        repo_root, recurse_submodules, follow_symlinks,
        on_inventory=partial(_early_pool, started),
    )
    stale_files = _reconcile_stale_files(repo_root, store, files)
    # Recorded before parsing: a record ahead of the graph is harmless, one
    # behind it would let a file outlive the link that brought it in.
    _store_followed(
        store,
        {normalize_file_path(repo_root / rel_path) for rel_path in followed},
        followed_dirs,
    )

    total_nodes = 0
    total_edges = 0
    errors = []
    cpp_errors: set[str] = set()
    file_count = len(files)

    use_serial = os.environ.get("CRG_SERIAL_PARSE", "") == "1"
    # Parsed files are written STORE_BATCH_FILES at a time in one transaction:
    # a commit per file was a quarter of the build's write time. A write that
    # fails still stops the build before the VCS anchor is written.
    pending: list[tuple[str, list, list, str]] = []

    def flush() -> None:
        if pending:
            store.store_file_batch(pending)
            pending.clear()

    # With the native engine on, a build writes its edges with the edge
    # indexes dropped and rebuilds them once at the end.
    from .parser import fast_engine_enabled

    # Under the native engine the build saves the comparison summary of each
    # Python file it parses, so the first update of that file reads it instead
    # of parsing the stored bytes again.
    summary_args: tuple[str, ...] = ()
    copy_dir = _source_copy_dir(store, repo_root) if fast_engine_enabled() else None
    if copy_dir is not None:
        fingerprint = _summary_fingerprint(repo_root)
        if fingerprint is not None:
            summary_args = (str(copy_dir), fingerprint)
            parser.use_python_skeletons(copy_dir.parent / _MODULE_FACT_DIR, fingerprint)
        from .parser import use_parser_probe_record

        use_parser_probe_record(copy_dir.parent / _PARSER_PROBE_RECORD_NAME)

    with store.bulk_edge_load() if fast_engine_enabled() else nullcontext():
        if use_serial or file_count < 8:
            # Serial fallback (for debugging or tiny repos)
            for i, rel_path in enumerate(files, 1):
                full_path = repo_root / rel_path
                parsed: tuple[list, list, str] | None = None
                try:
                    source = full_path.read_bytes()
                    fhash = hashlib.sha256(source).hexdigest()
                    nodes, edges = parser.parse_bytes(full_path, source)
                    if summary_args:
                        _save_build_summary(
                            parser, full_path, source, fhash, Path(summary_args[0]),
                            summary_args[1], nodes, edges,
                        )
                    _relink_edges(edges, repo_root, followed_dirs)
                    parsed = (nodes, edges, fhash)
                except (OSError, PermissionError) as e:
                    errors.append({"file": rel_path, "error": str(e)})
                    if parser.detect_language(full_path) == "cpp":
                        cpp_errors.add(str(rel_path))
                except Exception as e:
                    logger.warning("Error parsing %s: %s", rel_path, e)
                    errors.append({"file": rel_path, "error": str(e)})
                    if parser.detect_language(full_path) == "cpp":
                        cpp_errors.add(str(rel_path))
                if parsed is not None:
                    # Deliberately outside the handlers above. A file this loop
                    # could not *parse* is reported and keeps no rows; a file it
                    # could not *write* is a different thing entirely — the usual
                    # cause is another process holding the SQLite write lock — and
                    # filing that as a parse error let the build carry on, write
                    # the VCS anchor and exit 0 while those files were missing
                    # from the graph for good. The build stops instead, so no
                    # anchor is written and the next run rebuilds.
                    pending.append((str(full_path), *parsed))
                    if len(pending) >= STORE_BATCH_FILES:
                        flush()
                    total_nodes += len(parsed[0])
                    total_edges += len(parsed[1])
                if i % 50 == 0 or i == file_count:
                    logger.info("Progress: %d/%d files parsed", i, file_count)
        else:
            # Parallel parsing — store calls remain serial (SQLite single-writer).
            # Executor kind auto-selected: process for normal CLI/automation;
            # thread for MCP stdio to avoid pipe-handle inheritance deadlocks and
            # orphan workers (issues #46, #136, PR #615). Override via
            # CRG_PARSE_EXECUTOR env.
            args_list = [(rel_path, str(repo_root), *summary_args) for rel_path in files]
            pool = started.pop() if started else None
            with _probed_executor(parser, files, _MAX_PARSE_WORKERS, pool) as executor:
                # Rows the native extractor wrote go to the native store as
                # they came from the worker, without NodeInfo objects here.
                blobs = store.takes_rows_blobs() and not followed_dirs
                for i, (rel_path, nodes, edges, error, fhash) in enumerate(
                    _parse_results(executor, args_list, 4, blobs),
                    1,
                ):
                    if error:
                        logger.warning("Error parsing %s: %s", rel_path, error)
                        errors.append({"file": rel_path, "error": error})
                        if parser.detect_language(repo_root / rel_path) == "cpp":
                            cpp_errors.add(str(rel_path))
                        continue
                    full_path = repo_root / rel_path
                    if edges is None:
                        pending.append((str(full_path), nodes, [], fhash))
                        total_nodes += nodes.node_count
                        total_edges += nodes.edge_count
                    else:
                        _relink_edges(edges, repo_root, followed_dirs)
                        pending.append((str(full_path), nodes, edges, fhash))
                        total_nodes += len(nodes)
                        total_edges += len(edges)
                    if len(pending) >= STORE_BATCH_FILES:
                        flush()
                    if i % 200 == 0 or i == file_count:
                        logger.info("Progress: %d/%d files parsed", i, file_count)

        flush()
    store.set_metadata("last_updated", time.strftime("%Y-%m-%dT%H:%M:%S"))
    store.set_metadata("last_build_type", "full")
    if store.get_metadata(MOVED_FROM_KEY):
        store.set_metadata(MOVED_FROM_KEY, "")
    if store.path_root is not None:
        # Every row was just written through the codec, ``extra`` included.
        store.set_metadata(EXTRA_MODE_KEY, PATH_MODE_RELATIVE)
    store.set_metadata("intentionally_incomplete", "0")
    store.set_metadata(
        VERIFIED_FILE_COUNT_KEY, "0" if errors else str(len(store.get_all_files()))
    )
    _store_cpp_identity_pending(store, cpp_errors)
    # A failed file holds no rows, so nothing of the old nested scope remains.
    store.set_metadata(_NESTED_SCOPE_METADATA_KEY, NESTED_SCOPE_IDENTITY_VERSION)
    store.set_metadata(_NESTED_SCOPE_PENDING_KEY, "[]")
    store.set_metadata(_EXTRACTION_ENGINE_KEY, _running_extraction_engine())
    # Record the attempted C# format and retry only failed files. Holding the
    # entire version gate open for one bad file repeats a full build (#944).
    store.set_metadata(_CSHARP_IDENTITY_METADATA_KEY, CSHARP_IDENTITY_VERSION)
    store.set_metadata(_CSHARP_PENDING_METADATA_KEY, json.dumps(sorted(
        error["file"] for error in errors if error["file"].endswith(".cs")
    )))
    # Post-processing cannot redo these, so they run while the marker still
    # says in progress: a process killed here gets a full rebuild.
    python_stats = _run_python_resolver(store)
    rescript_stats = _run_rescript_resolver(store)
    spring_stats = _run_spring_resolver(store)
    aop_stats = _run_aop_resolver(store)
    spring_event_stats = _run_spring_event_resolver(store)
    temporal_stats = _run_temporal_resolver(store)
    hcl_stats = _run_hcl_resolver(store)
    scoped_stats = _run_scoped_resolver(store, repo_root)
    jedi_stats = _run_jedi_enrichment(store, repo_root, enrich=enrich)
    _relink_stored_edges(store, repo_root, followed_dirs)
    if not defer_target_refresh:
        _refresh_target_resolution(store)
    store.set_metadata(_DEPENDENTS_PENDING_KEY, "[]")
    # Storing is over: every file that could be parsed has its rows. Recorded
    # before the anchor and before post-processing, so a process killed from
    # here on leaves a graph that ``postprocess`` can genuinely finish, told
    # apart from one killed mid-parse that only a build can repair.
    advance_to_postprocess_pending(store)
    # Failed files are reported in ``errors`` and simply hold no rows; the
    # anchor still describes the commit the stored files were parsed at.
    _store_vcs_metadata(repo_root, store)
    store.commit()
    _prune_source_copies(store, _source_copy_dir(store, repo_root))
    # A full build rewrites most rows; an incremental update does not move the
    # table sizes enough to need this.
    store.refresh_planner_stats()

    return {
        "target_refresh_owed": defer_target_refresh,
        "files_parsed": len(files),
        "stale_files_removed": len(stale_files),
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "errors": errors,
        "python_resolution": python_stats,
        "rescript_resolution": rescript_stats,
        "spring_resolution": spring_stats,
        "aop_resolution": aop_stats,
        "event_resolution": spring_event_stats,
        "temporal_resolution": temporal_stats,
        "hcl_resolution": hcl_stats,
        "scoped_resolution": scoped_stats,
        "jedi_enrichment": jedi_stats,
    }


def _relative_update_input(repo_root: Path, path: str) -> str:
    """Return *path* relative to *repo_root* when it is absolute and inside it.

    Update inputs are repo-relative, and the ignore rules are anchored to the
    repository root, so an absolute path handed in by a caller would be matched
    against patterns such as ``/tmp/**`` by its filesystem spelling instead of
    its place in the repository. Paths outside the root are returned unchanged
    and are left to stale-file reconciliation.
    """
    candidate = Path(path)
    if not candidate.is_absolute():
        return path
    try:
        return candidate.relative_to(repo_root).as_posix()
    except ValueError:
        return path


# Edge kinds a module's importers can read through the graph: what it imports
# and re-exports, and what its classes inherit. Calls, references, tests and
# containment are its own business, and containment follows its nodes.
_IMPORTER_VISIBLE_EDGE_KINDS = frozenset({
    "IMPORTS_FROM", "INHERITS", "IMPLEMENTS", "DEPENDS_ON",
})
# Past this many changed symbol names, matching them against the importers'
# edges stops paying off; every importer is re-parsed instead.
_MAX_CHANGED_SYMBOL_NAMES = 64
# A wildcard import statement: such a file reads every public name of the
# module it imports from. One that starts a line, or follows ``:`` or ``;``,
# counts, even inside a comment or a string; ``from`` mid-sentence does not.
_WILDCARD_IMPORT_RE = re.compile(
    rb"(?:^|[:;])[ \t\f]*from[\s\\]+[^\s\\]+[\s\\]+import[\s\\]*\*", re.MULTILINE,
)


# Copies of the Python sources an update stored, named by their sha256, in
# this directory next to graph.db. The next update of the same file reads the
# old bytes back from here when Git does not have them (the file was saved
# again before a commit), instead of re-parsing every importer.
_SOURCE_COPY_DIR = "source-copies"
# In the data dir: the grammar loads whose crash probe passed (see
# ``parser.use_parser_probe_record``).
_PARSER_PROBE_RECORD_NAME = "parser-probes.json"
# In the data dir, beside the copies: facts read from Python modules (their
# skeleton, property and return annotations) keyed by the module's sha256, so
# an update reads them instead of parsing every module a changed file imports.
_MODULE_FACT_DIR = "module-facts"
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")
_GIT_COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _source_copy_dir(store: GraphStore, repo_root: Path) -> Path | None:
    """Where copies are kept, or None when the graph is not in its data dir.

    Only the repository's own data directory (which ignores its contents) may
    hold them; a database opened anywhere else, perhaps inside the working
    tree, gets no copies and the update reads old bytes from Git alone.
    """
    db_path = Path(store.db_path)
    try:
        data_dir = get_data_dir(Path(repo_root), create=False)
        if db_path.name != "graph.db" or db_path.parent.resolve() != data_dir.resolve():
            return None
    except (OSError, ValueError) as exc:
        logger.debug("No source copies for %s: %s", db_path, exc)
        return None
    return db_path.parent / _SOURCE_COPY_DIR


def _read_source_copy(copy_dir: Path | None, file_hash: str) -> bytes | None:
    """The copy of the bytes whose sha256 is *file_hash*, if one is kept."""
    if copy_dir is None or not _SHA256_HEX_RE.fullmatch(file_hash or ""):
        return None
    try:
        data = (copy_dir / file_hash).read_bytes()
    except OSError:
        return None
    return data if hashlib.sha256(data).hexdigest() == file_hash else None


def _save_source_copies(
    store: GraphStore, repo_root: Path, stored: dict[str, str],
) -> None:
    """Keep the bytes of the Python files in *stored* (path to stored hash).

    Then drop every copy whose hash no file in the graph holds any more. A
    copy only spares a later update work, so a failure here is logged and
    the update goes on.
    """
    copy_dir = _source_copy_dir(store, repo_root)
    if copy_dir is None:
        return
    wanted = {
        rel_path: file_hash for rel_path, file_hash in stored.items()
        if rel_path.endswith(".py") and _SHA256_HEX_RE.fullmatch(file_hash or "")
    }
    if not wanted and not copy_dir.is_dir():
        return
    try:
        copy_dir.mkdir(exist_ok=True)
        for rel_path, file_hash in sorted(wanted.items()):
            target = copy_dir / file_hash
            if target.is_file():
                continue
            data = (repo_root / rel_path).read_bytes()
            if hashlib.sha256(data).hexdigest() != file_hash:
                continue  # Changed again since it was parsed.
            partial_path = copy_dir / f".{file_hash}.{uuid.uuid4().hex}.tmp"
            partial_path.write_bytes(data)
            os.replace(partial_path, target)
        _prune_source_copies(store, copy_dir)
    except OSError as exc:
        logger.warning("Keeping source copies in %s failed: %s", copy_dir, exc)


def _prune_source_copies(store: GraphStore, copy_dir: Path | None) -> None:
    """Delete the kept copies and module facts whose hash no file holds."""
    if copy_dir is None:
        return
    dirs = [d for d in (copy_dir, copy_dir.parent / _MODULE_FACT_DIR) if d.is_dir()]
    if not dirs:
        return
    held = {
        row[0] for row in store._conn.execute(
            "SELECT file_hash FROM nodes WHERE kind = 'File'"
        )
    }
    for directory in dirs:
        try:
            for entry in directory.iterdir():
                # ``<hash>`` and ``<hash>.<kind>`` go with the file that holds it.
                if entry.name.split(".", 1)[0] not in held:
                    entry.unlink()
        except OSError as exc:
            logger.warning("Pruning kept files in %s failed: %s", directory, exc)


def _committed_bytes(
    repo_root: Path, rel_path: str, file_hash: str, copy_dir: Path | None = None,
    stored_commit: str | None = None,
) -> bytes | None:
    """The bytes the graph holds for *rel_path*, read back from Git.

    The commit the graph was last synced to (*stored_commit*, which holds them
    once a new commit lands), then HEAD, then the index, then the copy an
    update kept in *copy_dir*. Only bytes whose sha256 equals the stored
    *file_hash* count, so a graph built from bytes none of them has gets None.
    """
    specs = [f"HEAD:./{rel_path}", f":./{rel_path}"]
    if stored_commit and _GIT_COMMIT_RE.fullmatch(stored_commit):
        specs.insert(0, f"{stored_commit}:./{rel_path}")
    for spec in specs:
        try:
            result = subprocess.run(
                ["git", "cat-file", "blob", spec],
                cwd=str(repo_root), capture_output=True, timeout=_GIT_TIMEOUT,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("Reading %s from Git failed: %s", spec, exc)
            return None
        if (
            result.returncode == 0
            and hashlib.sha256(result.stdout).hexdigest() == file_hash
        ):
            return result.stdout
    return _read_source_copy(copy_dir, file_hash)


def _node_shape(node: Any) -> tuple:
    """A parsed node without its position, which nothing in another file reads."""
    return (
        node.kind, node.name, node.parent_name or "", node.language, node.params,
        node.return_type, node.modifiers, node.is_test, node.identity_name,
        json.dumps(node.extra, sort_keys=True, default=str),
    )


def _edge_shape(edge: Any) -> tuple:
    return (
        edge.kind, edge.source, edge.target,
        json.dumps(edge.extra, sort_keys=True, default=str),
    )


# What a comparison reads of one version of a module, saved beside its source
# copy as ``<sha256>.summary`` so the next update of the file need not parse
# the stored bytes again. Only a summary written by this very code (and this
# repository's custom-language config) is read back.
_SUMMARY_SUFFIX = ".summary"
_SUMMARY_VERSION = 4
_CODE_FINGERPRINT: str | None = None
_CODE_FINGERPRINT_LOCK = threading.Lock()


def _code_fingerprint() -> str:
    """sha256 of this package's Python sources and the native extension."""
    global _CODE_FINGERPRINT
    with _CODE_FINGERPRINT_LOCK:
        if _CODE_FINGERPRINT is None:
            digest = hashlib.sha256()
            package = Path(__file__).resolve().parent
            files = sorted(package.rglob("*.py"))
            try:
                import importlib.util

                spec = importlib.util.find_spec("crg_fast")
                if spec is not None and spec.origin:
                    files += sorted(Path(spec.origin).parent.glob("*.so"))
                    files += sorted(Path(spec.origin).parent.glob("*.pyd"))
            except (ImportError, ValueError) as exc:
                logger.debug("Locating crg_fast failed: %s", exc)
            for path in files:
                digest.update(str(path).encode("utf-8", "surrogatepass") + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
            _CODE_FINGERPRINT = digest.hexdigest()
        return _CODE_FINGERPRINT


def _summary_fingerprint(repo_root: Path) -> str | None:
    try:
        digest = hashlib.sha256(_code_fingerprint().encode())
        config = Path(repo_root) / ".code-review-graph" / "languages.toml"
        digest.update(config.read_bytes() if config.is_file() else b"\0none")
    except OSError as exc:
        logger.debug("No summary fingerprint for %s: %s", repo_root, exc)
        return None
    return digest.hexdigest()


def _tagged(value: Any) -> Any:
    """*value* as JSON that two values share only when they are equal."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return {"b": value}
    if isinstance(value, int):
        return {"i": value}
    if isinstance(value, float):
        return {"f": repr(value)}
    if isinstance(value, tuple):
        return {"t": [_tagged(item) for item in value]}
    if isinstance(value, list):
        return {"l": [_tagged(item) for item in value]}
    if isinstance(value, (set, frozenset)):
        return {"s": sorted(_canonical_json(item) for item in value)}
    if isinstance(value, dict):
        pairs = [[_canonical_json(key), _tagged(item)] for key, item in value.items()]
        return {"d": sorted(pairs, key=lambda pair: pair[0])}
    raise TypeError(f"no canonical form for {type(value).__name__}")


def _canonical_json(value: Any) -> str:
    return json.dumps(_tagged(value), sort_keys=True, separators=(",", ":"))


def _comparison_summary(view: tuple, nodes: list, edges: list, own: str) -> dict:
    """What :func:`_changed_symbol_names` compares of one version of a module.

    Names the module defines itself resolve to the module whether or not it
    exports them, so outside a wildcard import only the names it re-exports
    from elsewhere count among what importers read; the local ones are kept
    apart.
    """
    exports = view[3] or {}
    foreign = {name: origin for name, origin in exports.items() if origin != own}
    local = sorted(name for name, origin in exports.items() if origin == own)
    if not all(isinstance(name, str) for name in local):
        raise TypeError("export names are not strings")
    records = []
    for node in nodes:
        shape = _node_shape(node)
        if not (
            isinstance(shape[0], str) and isinstance(shape[1], str)
            and isinstance(shape[2], str) and isinstance(node.line_start, int)
        ):
            raise TypeError("node kind, name or parent is not a string")
        records.append([shape[0], shape[1], shape[2], node.line_start, _canonical_json(shape)])
    # An importer reads a return or property annotation only under the name
    # its own source writes for the callee or the attribute, so each entry
    # goes with that name and only importers that spell it are re-parsed.
    annotated = [
        [name, _canonical_json(("return", name, annotation))]
        for name, annotation in (view[2] or {}).items()
    ] + [
        [key[1], _canonical_json(("property", key, annotation))]
        for key, annotation in (view[1] or {}).items()
    ]
    if not all(isinstance(token, str) for token, _entry in annotated):
        raise TypeError("annotated names are not strings")
    properties = sorted(
        [key[1], annotation] for key, annotation in (view[1] or {}).items()
    )
    if not all(isinstance(a, str) and isinstance(b, str) for a, b in properties):
        raise TypeError("property names or annotations are not strings")
    identities = None if view[0] is None else sorted(
        [name, _canonical_json(identity)] for name, identity in view[0].items()
    )
    foreign_pairs = sorted([name, _canonical_json(origin)] for name, origin in foreign.items())
    if not all(
        isinstance(name, str) for name, _value in (identities or []) + foreign_pairs
    ):
        raise TypeError("imported names are not strings")
    return {
        "imports": _canonical_json(((view[0], view[4]), foreign)),
        # The parts of "imports", for telling which names a difference touches.
        "identities": identities,
        "foreign": foreign_pairs,
        "alias": _canonical_json(view[4]),
        "properties": properties,
        "annotated": sorted(annotated),
        "local": local,
        "visible": sorted(
            _canonical_json(_edge_shape(edge)) for edge in edges
            if edge.kind in _IMPORTER_VISIBLE_EDGE_KINDS
        ),
        "nodes": records,
    }


def _string_pairs(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(entry, list) and len(entry) == 2
        and all(isinstance(part, str) for part in entry)
        for entry in value
    )


def _valid_summary(summary: Any) -> bool:
    if not isinstance(summary, dict):
        return False
    if not (
        isinstance(summary.get("imports"), str) and isinstance(summary.get("visible"), list)
        and isinstance(summary.get("local"), list) and isinstance(summary.get("nodes"), list)
    ):
        return False
    if not all(isinstance(name, str) for name in summary["local"]):
        return False
    if not all(isinstance(entry, str) for entry in summary["visible"]):
        return False
    if not isinstance(summary.get("alias"), str):
        return False
    identities = summary.get("identities")
    if identities is not None and not _string_pairs(identities):
        return False
    if not (_string_pairs(summary.get("foreign")) and _string_pairs(summary.get("properties"))):
        return False
    annotated = summary.get("annotated")
    if not isinstance(annotated, list) or not all(
        isinstance(entry, list) and len(entry) == 2
        and all(isinstance(part, str) for part in entry)
        for entry in annotated
    ):
        return False
    return all(
        isinstance(record, list) and len(record) == 5
        and all(isinstance(record[i], str) for i in (0, 1, 2, 4))
        and isinstance(record[3], int) and not isinstance(record[3], bool)
        for record in summary["nodes"]
    )


def _read_summary(copy_dir: Path | None, file_hash: str, fingerprint: str | None) -> dict | None:
    if copy_dir is None or fingerprint is None or not _SHA256_HEX_RE.fullmatch(file_hash or ""):
        return None
    try:
        saved = json.loads((copy_dir / f"{file_hash}{_SUMMARY_SUFFIX}").read_text("utf-8"))
    except (OSError, ValueError) as exc:
        if not isinstance(exc, FileNotFoundError):
            logger.debug("Reading the summary of %s failed: %s", file_hash, exc)
        return None
    if not (
        isinstance(saved, dict) and saved.get("version") == _SUMMARY_VERSION
        and saved.get("fingerprint") == fingerprint and saved.get("hash") == file_hash
        and _valid_summary(saved.get("summary"))
    ):
        return None
    return saved["summary"]


def _write_summary(
    copy_dir: Path | None, file_hash: str, fingerprint: str | None, summary: dict,
) -> None:
    if copy_dir is None or fingerprint is None or not _SHA256_HEX_RE.fullmatch(file_hash):
        return
    target = copy_dir / f"{file_hash}{_SUMMARY_SUFFIX}"
    payload = json.dumps({
        "version": _SUMMARY_VERSION, "fingerprint": fingerprint, "hash": file_hash,
        "summary": summary,
    }, separators=(",", ":"))
    try:
        copy_dir.mkdir(exist_ok=True)
        partial_path = copy_dir / f".{file_hash}.{uuid.uuid4().hex}.tmp"
        partial_path.write_text(payload, "utf-8")
        os.replace(partial_path, target)
    except OSError as exc:
        logger.warning("Keeping the summary of %s in %s failed: %s", file_hash, copy_dir, exc)


def _visible_change_unread(old: dict, new: dict, own: str) -> bool:
    """Whether no importer reads the edges that differ between *old* and *new*.

    Those are a Python import inside a function, which binds nothing at
    module scope, an import of a module outside the repository, and the
    inheritance of a class only one side defines,
    which an importer reaches only by spelling the class, a name that counts
    as changed with its node.
    """
    def defined(summary: dict) -> set[str]:
        return {
            f"{parent}.{name}" if parent else name
            for _kind, name, parent, _line, _shape in summary["nodes"]
        }

    old_visible, new_visible = set(old["visible"]), set(new["visible"])
    old_defined, new_defined = defined(old), defined(new)
    prefix = own + "::"
    for entry in old_visible ^ new_visible:
        fields = json.loads(entry)
        fields = fields.get("t") if isinstance(fields, dict) else None
        if not (isinstance(fields, list) and len(fields) == 4):
            return False
        kind, source, target, extra = fields
        if not all(isinstance(part, str) for part in (source, target, extra)):
            return False
        if kind == "IMPORTS_FROM":
            context = json.loads(extra)
            if not (source == own and isinstance(context, dict)):
                return False
            if context.get(IMPORT_CONTEXT_KEY) == IMPORT_CONTEXT_DEFERRED:
                continue
            # A module from outside the repository: no file of it is in the
            # graph, and what the import binds is in the compared summary.
            if os.path.isabs(target) or "/" in target or "\\" in target:
                return False
            continue
        if kind not in ("INHERITS", "IMPLEMENTS") or not source.startswith(prefix):
            return False
        qualified = source[len(prefix):]
        if (qualified in old_defined) == (qualified in new_defined):
            return False
    return True


def _changed_symbol_names(
    repo_root: Path, rel_path: str, file_hash: str, parser: Any, parsed: dict,
    copy_dir: Path | None = None, stored_commit: str | None = None,
) -> tuple[set[str], bool, set[str], dict[str, set[str]]] | None:
    """Names whose definitions in *rel_path* changed since the graph stored it.

    The flag says whether the module's public names changed, which only a
    wildcard import reads. The last set holds the names of the return and
    property annotations that changed: an importer's parse reads one only
    where its source spells that name, so those importers' parses can change.
    It also holds the properties whose annotation names a type whose class
    identity changed, and the re-exported names that changed. Those last make
    up the final mapping, to the files they came from before and after: an
    importer that spells one, other than the file that defines it, can pass
    the change on to its own importers.
    None when another importer's parse could have changed too, or when that
    cannot be told: the file is not an indexed Python module whose stored
    bytes Git (or *copy_dir*) still has, a summary importers read from it
    differs, or an edge kind importers read through the graph (imports,
    inheritance) changed. The new bytes are parsed with the update's
    own *parser*, and that result goes into *parsed* for the update to store.
    The stored version's side comes from the summary an earlier update saved
    in *copy_dir* when there is one, and the new version's is saved there.
    """
    if not rel_path.endswith(".py"):
        return None
    abs_path = repo_root / rel_path
    if abs_path.is_symlink() or not abs_path.is_file():
        return None
    try:
        new_source = abs_path.read_bytes()
    except OSError:
        return None
    fingerprint = _summary_fingerprint(repo_root) if copy_dir is not None else None
    old = _read_summary(copy_dir, file_hash, fingerprint)
    old_source = None
    if old is None:
        old_source = _committed_bytes(
            repo_root, rel_path, file_hash, copy_dir, stored_commit,
        )
        if old_source is None:
            return None
    own = normalize_file_path(abs_path.resolve())

    try:
        new_view = parser.python_importer_view(abs_path, new_source)
        if old_source is not None:
            # A parser of its own for the old bytes: they must not reach a
            # cache the update's parser shares with the files it parses next.
            old_parser = _get_code_parser_cls()(repo_root)
            old_view = old_parser.python_importer_view(abs_path, old_source)
            old_nodes, old_edges = old_parser.parse_bytes(abs_path, old_source)
            old = json.loads(json.dumps(
                _comparison_summary(old_view, old_nodes, old_edges, own),
            ))
        new_nodes, new_edges = parser.parse_bytes(abs_path, new_source)
        parsed[rel_path] = (new_source, new_nodes, new_edges)
        # Round-tripped, so both sides are compared in the form a saved one has.
        new = json.loads(json.dumps(_comparison_summary(new_view, new_nodes, new_edges, own)))
    except Exception as exc:  # noqa: BLE001 - any failure means "re-parse all"
        logger.debug("Comparing versions of %s failed: %s", rel_path, exc)
        return None
    _write_summary(copy_dir, hashlib.sha256(new_source).hexdigest(), fingerprint, new)

    if old["visible"] != new["visible"] and not _visible_change_unread(old, new, own):
        return None
    names: set[str] = set()
    old_shapes = {record[4]: record for record in old["nodes"]}
    new_shapes = {record[4]: record for record in new["nodes"]}
    for shape in old_shapes.keys() ^ new_shapes.keys():
        record = old_shapes.get(shape) or new_shapes[shape]
        names.add(record[1])
        names.add(record[2])

    # Same-named definitions share one name and take collision identities by
    # position (a stored row keeps its identity while it keeps its line), so
    # their names count as changed whenever one of them moved or changed.
    def groups(records: list) -> dict[tuple, list[tuple]]:
        by_key: dict[tuple, list[tuple]] = {}
        for record in records:
            by_key.setdefault((record[0], record[1], record[2]), []).append(
                (record[3], record[4]),
            )
        return {key: sorted(members) for key, members in by_key.items()}

    old_groups, new_groups = groups(old["nodes"]), groups(new["nodes"])
    for key in old_groups.keys() | new_groups.keys():
        old_members = old_groups.get(key, [])
        new_members = new_groups.get(key, [])
        if max(len(old_members), len(new_members)) > 1 and old_members != new_members:
            names.add(key[1])
            names.add(key[2])
    names.discard("")
    old_local, new_local = set(old["local"]), set(new["local"])
    names |= old_local ^ new_local
    old_annotated = {tuple(entry) for entry in old["annotated"]}
    new_annotated = {tuple(entry) for entry in new["annotated"]}
    spelled = {token for token, _entry in old_annotated ^ new_annotated}
    reexported: dict[str, set[str]] = {}
    if old["imports"] != new["imports"]:
        if (
            old["alias"] != new["alias"]
            or old["identities"] is None or new["identities"] is None
        ):
            return None

        def changed(field: str) -> set[str]:
            pairs = {tuple(entry) for entry in old[field]} ^ {
                tuple(entry) for entry in new[field]
            }
            return {name for name, _value in pairs}

        # An importer reads a class identity here only for the type a property
        # annotation of this module names, under the property's spelled name;
        # a re-exported name it reads under the name it imports.
        for name in changed("identities"):
            word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
            for prop, annotation in old["properties"] + new["properties"]:
                if word.search(annotation):
                    spelled.add(prop)
        for name in changed("foreign"):
            origins = reexported.setdefault(name, set())
            for entry_name, value in old["foreign"] + new["foreign"]:
                origin = json.loads(value) if entry_name == name else None
                if isinstance(origin, str):
                    origins.add(origin)
        spelled |= set(reexported)
    return names, old_local != new_local or bool(reexported), spelled, reexported


def _known_dirs(repo_root: Path, store: GraphStore, stored_commit: str | None) -> set[str] | None:
    """Folders (relative, POSIX) that held a file the graph or the stored commit has."""
    known: set[str] = set()
    for stored in store.get_all_files():
        try:
            rel = PurePosixPath(Path(stored).relative_to(repo_root).as_posix())
        except ValueError:
            continue
        known.update(str(parent) for parent in rel.parents)
    if stored_commit and _GIT_COMMIT_RE.fullmatch(stored_commit):
        try:
            result = subprocess.run(
                ["git", "ls-tree", "-r", "-d", "--name-only", "-z", stored_commit],
                cwd=str(repo_root), capture_output=True, timeout=_GIT_TIMEOUT, check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("Listing the folders of %s failed: %s", stored_commit, exc)
            return None
        if result.returncode == 0:
            known.update(
                name.decode("utf-8", "surrogateescape")
                for name in result.stdout.split(b"\0") if name
            )
    return known


def _unimported_changes_unreachable(
    repo_root: Path, store: GraphStore, paths: list[str], importers: set[str],
    stored_commit: str | None,
) -> bool:
    """Whether no importer's parse can see the change to *paths*.

    Each path is a file nothing in the graph depends on that is not an
    indexed Python module still on disk: a new or deleted file, or one in a
    language other than Python.

    A Python parse reads another file only by resolving an import, which
    probes a ``.py`` file named after a module's last part, or a folder named
    after a part for a namespace package, never anything below a folder whose
    name starts with a dot. So a file added, removed or edited there changes
    what some module resolves to only where a Python file spells its stem, or
    the name of a folder that came or went with it. When no Python file on
    disk spells one (ignored files included, as the parser reads those too),
    apart from the changed files themselves, no importer's parse can change.
    A symlink that leads below a dot folder, a package ``__init__.py`` (which
    also decides where a standard-library name resolves) and this tool's own
    config folder make it give up.
    """
    if not paths:
        return True
    if os.name == "nt":
        return False
    for rel_path in importers:
        parts = PurePosixPath(Path(rel_path).as_posix()).parts
        if not rel_path.endswith(".py") or any(part.startswith(".") for part in parts):
            return False
    known: set[str] | None = None
    tokens: set[str] = set()
    own: set[str] = set()
    for rel_path in paths:
        posix = PurePosixPath(Path(rel_path).as_posix())
        own.add(str(posix))
        parts = posix.parts
        if any(part.startswith(".code-review-graph") for part in parts):
            return False
        if any(part.startswith(".") for part in parts):
            continue
        if parts[-1] == "__init__.py":
            return False
        abs_path = repo_root / rel_path
        if abs_path.is_symlink():
            return False
        if parts[-1].endswith(".py"):
            tokens.add(parts[-1][: -len(".py")])
        exists = abs_path.exists()
        for depth in range(1, len(parts)):
            folder = "/".join(parts[:depth])
            if exists:
                if known is None:
                    known = _known_dirs(repo_root, store, stored_commit)
                    if known is None:
                        return False
                came_or_went = folder not in known
            else:
                came_or_went = not (repo_root / folder).is_dir()
            if came_or_went:
                tokens.add(parts[depth - 1])
    if not tokens:
        return True
    if len(tokens) > _MAX_CHANGED_SYMBOL_NAMES:
        return False
    grep_cmd = ["git", "grep", "--no-index", "-l", "-z", "-w", "-F"]
    for token in sorted(tokens):
        grep_cmd += ["-e", token]
    grep_cmd += ["--", "*.py", ":!.*", ":!**/.*"]
    # Git does not follow symlinks here, so each one is checked on its own.
    find_cmd = [
        "find", ".", "-mindepth", "1", "-name", ".*", "-prune", "-o", "-type", "l", "-print0",
    ]
    try:
        grep = subprocess.Popen(
            grep_cmd, cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        try:
            links = subprocess.run(
                find_cmd, cwd=str(repo_root), capture_output=True, timeout=_GIT_TIMEOUT,
                check=False,
            )
            found, _ = grep.communicate(timeout=_GIT_TIMEOUT)
        finally:
            if grep.poll() is None:
                grep.kill()
                grep.wait()
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Looking for files that name %s failed: %s", sorted(tokens), exc)
        return False
    if grep.returncode not in (0, 1) or links.returncode != 0:
        return False
    for name in found.split(b"\0"):
        if name and name.decode("utf-8", "surrogateescape") not in own:
            return False
    for name in links.stdout.split(b"\0"):
        if not name:
            continue
        try:
            target = (repo_root / name.decode("utf-8", "surrogateescape")).resolve()
            inside = target.relative_to(repo_root)
        except (OSError, RuntimeError, ValueError):
            continue
        if any(part.startswith(".") for part in inside.parts):
            return False
    return True


def _spelling_re(names: set[str]) -> re.Pattern[bytes]:
    """Any of *names* as a whole word in a file's bytes."""
    return re.compile(
        rb"(?<![A-Za-z0-9_])(?:"
        + b"|".join(re.escape(name.encode("utf-8", "surrogatepass")) for name in sorted(names))
        + rb")(?![A-Za-z0-9_])",
    )


def _file_scope_import_names(parser: Any, file_path: str, source: bytes) -> set[str] | None:
    """The names a Python file's file-scope imports bind, as its exports read them.

    None when the file cannot be parsed as Python.
    """
    if not file_path.endswith((".py", ".pyi")):
        return None
    ts_parser = parser._get_parser("python")
    if not ts_parser:
        return None
    tree = ts_parser.parse(source)
    import_map, _defined = parser._collect_file_scope(
        tree.root_node, "python", source, file_path,
    )
    return set(import_map)


def _importers_to_reparse(
    repo_root: Path,
    store: GraphStore,
    changed: dict[str, str],
    importers: set[str],
    parser: Any,
    parsed: dict,
    unimported: list[str] | None = None,
) -> set[str] | None:
    """The importers of *changed* (path to stored hash) a re-parse could alter.

    *unimported* are the other changed paths: nothing imports them and no
    Python parse reads their bytes (see :func:`_unimported_changes_unreachable`).

    Used with ``CRG_FAST_ENGINE``. An importer with unchanged bytes parses as
    before when every changed module shows its importers the same summaries
    and imports (see :func:`_changed_symbol_names`). Its stored edges then only
    go stale where they name a changed definition, so the importers whose edges
    mention no changed name keep their rows, and the resolvers settle those
    as they settle every other file. None means re-parse every importer.
    """
    names: set[str] = set()
    spelled: set[str] = set()
    reexported: dict[str, set[str]] = {}
    # Which changed module each re-exported name changed in.
    reexported_by: dict[str, set[str]] = {}
    exports_from: list[str] = []
    copy_dir = _source_copy_dir(store, repo_root)
    # Once a commit lands, the bytes the graph holds are in the commit it was
    # last synced to rather than in HEAD.
    stored_commit = store.get_metadata("git_head_sha")
    if not _unimported_changes_unreachable(
        repo_root, store, unimported or [], importers, stored_commit,
    ):
        return None
    for rel_path, file_hash in changed.items():
        found = _changed_symbol_names(
            repo_root, rel_path, file_hash, parser, parsed, copy_dir, stored_commit,
        )
        if found is None:
            return None
        names |= found[0]
        if found[1]:
            exports_from.append(rel_path)
        spelled |= found[2]
        for name, origins in found[3].items():
            reexported.setdefault(name, set()).update(origins)
            reexported_by.setdefault(name, set()).add(rel_path)
        if len(names) > _MAX_CHANGED_SYMBOL_NAMES or len(spelled) > _MAX_CHANGED_SYMBOL_NAMES:
            return None
    by_stored = {
        normalize_file_path(repo_root / rel_path): rel_path for rel_path in importers
    }
    selected: set[str] = set()
    # A wildcard importer reads a module's public names themselves rather than
    # an edge that names them, so it is re-parsed; one that is imported in turn
    # passes them on, which this update does not compare. Only a file that
    # imports the module can import it with a wildcard.
    for rel_path in exports_from:
        for dependent in find_dependents(store, normalize_file_path(repo_root / rel_path)):
            try:
                source = Path(dependent).read_bytes()
            except OSError:
                return None
            if not _WILDCARD_IMPORT_RE.search(source):
                continue
            if _single_hop_dependents(store, dependent):
                return None
            if dependent in by_stored:
                selected.add(by_stored[dependent])
    if spelled:
        # Any spelling counts, even in a comment or a string: only an importer
        # whose bytes never hold the name surely parses as before.
        spelling = _spelling_re(spelled)
        for rel_path in importers:
            try:
                source = (repo_root / rel_path).read_bytes()
            except OSError:
                return None
            if not spelling.search(source):
                continue
            selected.add(rel_path)
            stored_path = normalize_file_path(repo_root / rel_path)
            # Its own importers can read a re-exported name through its
            # exports, which this update does not compare, unless it is the
            # module whose exports changed (its importers are the ones
            # checked here), or the file that defines the name and does not
            # rename it on import.
            # Its exports are the names its file-scope imports bind, so a
            # name it spells only as an attribute or in a call is not one.
            passed_on = [
                name for name, origins in reexported.items()
                if rel_path not in reexported_by[name]
                and _spelling_re({name}).search(source)
            ]
            bound: set[str] | None = None
            for name in passed_on:
                renamed = re.search(
                    rb"(?<![A-Za-z0-9_])" + re.escape(name.encode("utf-8", "surrogatepass"))
                    + rb"\s+as(?![A-Za-z0-9_])",
                    source,
                )
                if stored_path in reexported[name] and not renamed:
                    continue
                if not renamed:
                    if bound is None:
                        bound = _file_scope_import_names(parser, stored_path, source)
                    if bound is not None and name not in bound:
                        continue
                if _single_hop_dependents(store, stored_path):
                    return None
                break
    conn = store._conn
    for name in sorted(names):
        for row in conn.execute(
            "SELECT DISTINCT file_path FROM edges WHERE instr(source_qualified, ?) > 0 "
            "OR instr(target_qualified, ?) > 0 OR instr(COALESCE(extra, ''), ?) > 0",
            (name, name, name),
        ).fetchall():
            rel_path = by_stored.get(row[0])
            if rel_path is not None:
                selected.add(rel_path)
    return selected


@_with_build_cache
def incremental_update(
    repo_root: Path,
    store: GraphStore,
    base: str = "HEAD~1",
    changed_files: list[str] | None = None,
    reconcile_stale: bool = True,
    enrich: bool | None = None,
    follow_symlinks: bool | None = None,
    *,
    reconcile_followed: bool = False,
    defer_target_refresh: bool = False,
) -> dict:
    """Incremental update: re-parse changed + dependent files only.

    *defer_target_refresh* is as for ``full_build``.

    *enrich* is as for :func:`full_build`.

    *follow_symlinks* matches :func:`full_build`: when on (or when the graph
    holds files a followed folder brought in), a reconciling update also
    adds files that symlinked folders now reach and drops the ones they no
    longer reach, so it agrees with a full build. ``None`` falls back to
    ``CRG_FOLLOW_SYMLINKS``. *reconcile_followed* does only that part, and
    re-reads only the followed files: the watcher uses it when a link
    changes, a file changes in a followed folder outside the repository, or
    a file is added or removed in a followed folder inside it.

    A path that leaves the repository or goes through a symlink is parsed
    only when it is a file the followed folders reach; any other such path
    is treated as gone.
    """
    repo_root = _canonical_repo_root(repo_root)
    follow = follow_symlinks_enabled(follow_symlinks)
    if store.path_root is None:
        # Nothing bound yet, so nothing foreign to compare: bind, then check.
        store.bind_repo_root(repo_root)
    if reconcile_stale:
        # Before re-anchoring: bound to *repo_root*, a foreign graph's paths
        # would read as this checkout's and pass the check.
        _assert_graph_matches_root(repo_root, store)
    store.bind_repo_root(repo_root)
    parser = _get_code_parser_cls()(repo_root)
    from .parser import fast_engine_enabled

    if fast_engine_enabled():
        skeleton_dir = _source_copy_dir(store, repo_root)
        skeleton_print = _summary_fingerprint(repo_root) if skeleton_dir else None
        if skeleton_dir is not None and skeleton_print is not None:
            parser.use_python_skeletons(
                skeleton_dir.parent / _MODULE_FACT_DIR, skeleton_print,
            )
        if skeleton_dir is not None:
            from .parser import use_parser_probe_record

            use_parser_probe_record(skeleton_dir.parent / _PARSER_PROBE_RECORD_NAME)
    ignore_patterns = _load_ignore_patterns(repo_root)
    vcs = detect_vcs(repo_root)
    stored_git_sha = store.get_metadata("git_head_sha") if vcs == "git" else None
    authoritative_git_sync = (
        changed_files is None
        and bool(stored_git_sha)
        and base == stored_git_sha
    )

    moved_from = store.get_metadata(MOVED_FROM_KEY)
    identity_pending = _load_cpp_identity_pending(store)
    cpp_rebuild = not moved_from and (
        identity_pending is None
        and store.get_metadata(_CPP_IDENTITY_METADATA_KEY) != CPP_IDENTITY_VERSION
        and store.has_nodes_for_language("cpp")
    )
    engine_rebuild = not moved_from and not cpp_rebuild and (
        (store.get_metadata(_EXTRACTION_ENGINE_KEY) or _LEGACY_EXTRACTION_ENGINE)
        != _running_extraction_engine()
        and store.has_nodes()
    )
    if moved_from or cpp_rebuild or engine_rebuild:
        if engine_rebuild:
            logger.info(
                "The graph was built by another extraction engine; rebuilding it once",
            )
        elif moved_from:
            # Copied from another checkout: ``extra`` JSON still names its root,
            # so an incremental pass would keep edges resolved against that tree.
            logger.info(
                "The graph was built in %s; rebuilding it for %s", moved_from, repo_root,
            )
        else:
            logger.info(
                "C++ identity format changed; rebuilding the graph before incremental update",
            )
        rebuilt = full_build(
            repo_root, store, enrich=enrich, follow_symlinks=follow,
            defer_target_refresh=defer_target_refresh,
        )
        return {
            "target_refresh_owed": rebuilt["target_refresh_owed"],
            "files_updated": rebuilt["files_parsed"],
            "total_nodes": rebuilt["total_nodes"],
            "total_edges": rebuilt["total_edges"],
            "changed_files": list(changed_files or []),
            "dependent_files": [],
            "errors": rebuilt["errors"],
            "identity_rebuild": True,
            "python_resolution": rebuilt["python_resolution"],
            "rescript_resolution": rebuilt["rescript_resolution"],
            "spring_resolution": rebuilt["spring_resolution"],
            "event_resolution": rebuilt["event_resolution"],
            "temporal_resolution": rebuilt["temporal_resolution"],
            "hcl_resolution": rebuilt["hcl_resolution"],
        }

    # Determine changed files
    if changed_files is None:
        changed_files = get_changed_files(
            repo_root,
            base,
            strict=authoritative_git_sync,
        )
    csharp_upgrade = (
        store.get_metadata(_CSHARP_IDENTITY_METADATA_KEY) != CSHARP_IDENTITY_VERSION
        and store.has_nodes_for_language("csharp")
    )
    pending_csharp = set(json.loads(store.get_metadata(_CSHARP_PENDING_METADATA_KEY) or "[]"))
    if csharp_upgrade:
        pending_csharp.update(
            str(Path(row[0]).relative_to(repo_root))
            for row in store._conn.execute(
                "SELECT DISTINCT file_path FROM nodes WHERE language = 'csharp'",
            )
            if Path(row[0]).is_relative_to(repo_root)
        )
    nested_upgrade = (
        store.get_metadata(_NESTED_SCOPE_METADATA_KEY) != NESTED_SCOPE_IDENTITY_VERSION
    )
    pending_nested = _load_pending_paths(store, _NESTED_SCOPE_PENDING_KEY)
    if nested_upgrade:
        pending_nested |= _nested_scope_files(store, repo_root)
        if not pending_nested:
            # Nothing holds the old spelling, so there is nothing to migrate.
            store.set_metadata(_NESTED_SCOPE_METADATA_KEY, NESTED_SCOPE_IDENTITY_VERSION)
            nested_upgrade = False
    content_mismatches: list[str] = []
    current_hashes: dict[str, str] = {}
    known_text: set[str] | None = None
    followed_new: list[str] = []
    followed_gone: list[str] = []
    followed_record: set[str] | None = None
    followed_dirs: dict[str, str] | None = None
    if reconcile_stale or reconcile_followed:
        followed_new, followed_gone, followed_record, followed_dirs = _followed_files_delta(
            repo_root, store, follow, ignore_patterns, parser,
        )
        if followed_record is not None:
            # Written before parsing, as in full_build.
            _store_followed(store, followed_record, followed_dirs)
    if reconcile_followed and not reconcile_stale:
        content_mismatches, current_hashes, _text = _find_content_mismatches(
            repo_root,
            store,
            only=(followed_record or set()) | _load_followed_files(store),
        )
    if reconcile_stale:
        # The content scan reads every indexed file once; the hashes and the
        # binary check it produces are reused below so nothing is read twice.
        # Watch batches disable stale reconciliation to remain proportional to
        # filesystem events; reverted content arrives in those events and is
        # covered by the normal hash check.
        content_mismatches, current_hashes, known_text = _find_content_mismatches(
            repo_root,
            store,
        )
    if followed_dirs is None:
        followed_dirs = _load_followed_dirs(store) if follow else {}
    if not follow:
        followed_dirs = {}
    # Paths through a symlink, or out of the repository, that may be parsed.
    followed_allowed = (
        followed_record if followed_record is not None
        else (_load_followed_files(store) if follow else set())
    )
    changed_files = list(
        dict.fromkeys(
            [
                _relative_update_input(repo_root, p)
                for p in [
                    *changed_files, *content_mismatches,
                    *sorted(pending_csharp), *sorted(pending_nested), *followed_new,
                ]
            ]
        )
    )
    if followed_gone:
        gone = set(followed_gone)
        changed_files = [
            p for p in changed_files if normalize_file_path(repo_root / p) not in gone
        ]
    # Defer permanent stale removal until after flow/community capture (#569).
    stale_files = (
        _reconcile_stale_files(
            repo_root, store, known_text=known_text, remove=False,
        )
        if reconcile_stale
        else []
    )
    if followed_gone:
        stale_files = sorted(set(stale_files) | set(followed_gone))

    # Authoritative empty syncs (``base`` equals the last-stored HEAD) must
    # still fall through to the freshness write below — otherwise an empty
    # commit leaves the graph looking stale (#952 / PR #673 review).
    if (
        not changed_files
        and not stale_files
        and not identity_pending
        and not authoritative_git_sync
    ):
        return {
            "files_updated": 0,
            "total_nodes": 0,
            "total_edges": 0,
            "changed_files": [],
            "dependent_files": [],
            "stale_files_removed": 0,
            "flow_entry_point_qns": [],
            "communities_were_affected": False,
            "errors": [],
            "freshness_advanced": False,
        }

    # Find dependent files (files that import from changed files)
    dependents_pending = _load_dependents_pending(store)
    dependent_files: set[str] = set(dependents_pending)
    # Changed files whose bytes differ from the stored ones, with the stored
    # hash, or None once one of them cannot take the fast path below.
    content_changed: dict[str, str] | None = {}
    unimported: list[str] = []
    for rel_path in changed_files:
        full_path = normalize_file_path(repo_root / rel_path)
        # Duplicate watch notifications do not invalidate dependents. A real
        # content change does: an unchanged importer's resolved edges can still
        # refer to the old export identity, so its own hash is not sufficient.
        # A path with no rows has no stored hash to compare, and may be a large
        # file the graph never indexes, so it is not read here.
        existing, existing_hash = store.first_file_hash(full_path)
        # A nested-scope upgrade renames this file's members, so whoever
        # resolved a call to the old names must be re-resolved too.
        if existing and rel_path not in pending_nested:
            try:
                current_hash = current_hashes.get(normalize_file_path(rel_path))
                if current_hash is None:
                    current_hash = hashlib.sha256((repo_root / rel_path).read_bytes()).hexdigest()
                    current_hashes[normalize_file_path(rel_path)] = current_hash
                if existing_hash == current_hash:
                    continue
            except (OSError, PermissionError):
                pass
        deps = find_dependents(store, full_path)
        if content_changed is not None:
            if (
                not deps and existing and rel_path not in pending_nested
                and rel_path.endswith(".py") and not (repo_root / rel_path).is_symlink()
                and (repo_root / rel_path).is_file()
            ):
                # Edited in place and nothing depends on it: no importer's
                # parse reads it, and the file itself is re-parsed below.
                pass
            elif (
                deps and existing and rel_path not in pending_nested and existing_hash
            ):
                content_changed[rel_path] = existing_hash
            elif deps or rel_path in pending_nested:
                content_changed = None
            else:
                # Nothing depends on it and no parse reads its bytes (a new or
                # deleted module, or a changelog): checked below for a module
                # or folder an importer's parse could now resolve differently.
                unimported.append(rel_path)
        for d in deps:
            # Convert back to relative path if needed
            try:
                dependent_files.add(str(Path(d).relative_to(repo_root)))
            except ValueError:
                dependent_files.add(d)

    # With the native engine, importers whose bytes did not change are
    # re-parsed only where the change can reach them (``None``: all of them).
    from .parser import fast_engine_enabled

    importers_to_reparse: set[str] | None = None
    # Changed files the check above already parsed: path to (bytes, nodes, edges).
    preparsed: dict[str, tuple[bytes, list, list]] = {}
    if (
        fast_engine_enabled()
        and content_changed
        and dependent_files
        and not identity_pending
        and not pending_csharp
        and not pending_nested
        and _enrichment_skip_reason(enrich) is not None
    ):
        importers_to_reparse = _importers_to_reparse(
            repo_root, store, content_changed, dependent_files - dependents_pending,
            parser, preparsed, unimported,
        )
        if importers_to_reparse is not None:
            importers_to_reparse |= dependents_pending

    # Combine changed + dependent
    all_files = set(changed_files) | dependent_files | (identity_pending or set())
    remaining_identity = set(identity_pending or [])

    total_nodes = 0
    total_edges = 0
    errors = []
    missing_paths: set[str] = set()

    # Separate deleted/unparseable files from files that need re-parsing
    to_parse: list[str] = []
    # Importers re-parsed with unchanged bytes, and the hash that was checked.
    edges_only: dict[str, str] = {}
    # Importers left as stored (see ``importers_to_reparse``).
    kept_importers: list[str] = []
    # Sorted, so the rows (and the community ids read from them) come out the
    # same on every run: set order follows per-process string hashes.
    for rel_path in sorted(all_files):
        if _should_ignore(rel_path, ignore_patterns):
            if rel_path in remaining_identity:
                ignored_path = repo_root / rel_path
                if (
                    normalize_file_path(ignored_path) in stale_files
                    or not store.first_file_hash(str(ignored_path))[0]
                ):
                    # Nothing of this file is in the graph (it was removed as
                    # stale, or never parsed), so there is nothing to migrate.
                    remaining_identity.discard(rel_path)
                else:
                    errors.append({
                        "file": rel_path,
                        "error": "Identity migration pending for ignored file",
                    })
            continue
        abs_path = repo_root / rel_path
        if (
            abs_path.is_symlink()
            or not abs_path.is_file()
            or (
                _outside_or_below_symlink(repo_root, rel_path)
                and normalize_file_path(abs_path) not in followed_allowed
            )
        ):
            remaining_identity.discard(rel_path)
            if normalize_file_path(abs_path) not in stale_files:
                missing_paths.add(normalize_file_path(abs_path))
            continue
        if parser.detect_language(abs_path) is None:
            continue
        # Quick hash check to skip unchanged files
        normalized_path = normalize_file_path(rel_path)
        fhash = current_hashes.get(normalized_path)
        if fhash is None:
            try:
                raw = abs_path.read_bytes()
                fhash = hashlib.sha256(raw).hexdigest()
            except (OSError, PermissionError):
                fhash = None
        try:
            existing_nodes, existing_hash = store.first_file_hash(str(abs_path))
            if (
                rel_path not in pending_csharp
                and rel_path not in pending_nested
                and rel_path not in remaining_identity
                and fhash is not None
                and existing_nodes
                and existing_hash == fhash
            ):
                if rel_path not in dependent_files:
                    continue
                if (
                    importers_to_reparse is not None
                    and rel_path not in importers_to_reparse
                ):
                    # Its stored rows stand; the resolvers below settle them.
                    kept_importers.append(rel_path)
                    continue
                edges_only[rel_path] = fhash
        except (OSError, PermissionError):
            pass
        to_parse.append(rel_path)

    # Capture flow/community memberships BEFORE node replacement or permanent
    # deletion. After nodes are removed/recreated the old IDs are gone, so
    # postprocess can no longer discover affected flows via membership JOINs
    # (#569). Include deleted/renamed/stale paths here — not only to_parse.
    # A failed parse keeps its flow/community state. A successful one remaps it
    # below; nothing is deleted unless its file is gone, because the hooks run
    # ``update --skip-flows`` and would never get the flows back.
    from .communities import (
        capture_community_assignments,
        capture_community_assignments_in_sql,
        purge_empty_communities,
        remap_captured_community_assignments,
        remap_community_assignments,
    )
    from .flows import (
        capture_affected_flow_entry_points,
        capture_flow_node_ids,
        clear_flows_for_files,
        expand_changed_file_paths,
        purge_orphan_flow_data,
        remap_flow_node_ids,
    )

    # Pass raw relative/absolute paths; expand_changed_file_paths owns
    # variant generation so we do not expand twice per update.
    lifecycle_inputs = [
        *[rel_path.replace("\\", "/") for rel_path in to_parse],
        *[rel_path.replace("\\", "/") for rel_path in kept_importers],
        *missing_paths,
        *stale_files,
    ]
    lifecycle_paths = expand_changed_file_paths(
        store, lifecycle_inputs, repo_root=repo_root,
    )
    # The TEMP-table capture commits as it goes (autocommit); inside an open
    # transaction a later rollback could drop it, so that case keeps the dict.
    community_by_qn: Optional[dict[str, int]] = None
    if store._conn.in_transaction:
        community_by_qn = capture_community_assignments(store, lifecycle_paths)
        communities_captured = len(community_by_qn)
    else:
        communities_captured = capture_community_assignments_in_sql(store, lifecycle_paths)
    cleared_entry_qns: set[str] = set()
    flow_node_ids: dict[int, str] = {}

    # Stored paths of the files re-parsed here. Re-parsing replaces a file's
    # edges, so these are the only files the Jedi step needs to scan again.
    reparsed_paths: list[str] = []
    # Files stored with new bytes: path to the hash stored for them.
    stored_sources: dict[str, str] = {}

    # Dependents whose bytes did not change only get their edges re-saved,
    # which is most of an update's writes: save them a batch per transaction.
    pending_edges: list[tuple[str, list]] = []

    def flush_edges() -> None:
        store.store_files_edges(pending_edges)
        pending_edges.clear()

    def store_parsed(rel_path: str, nodes: list, edges: list, fhash: str) -> None:
        reparsed_paths.append(str(repo_root / rel_path))
        _relink_edges(edges, repo_root, followed_dirs)
        # Same bytes, same symbols: keep the node ids that flows and communities
        # refer to. Only what the file's edges resolve to can have moved.
        if edges_only.get(rel_path) == fhash:
            pending_edges.append((str(repo_root / rel_path), edges))
            if len(pending_edges) >= _EDGE_WRITE_BATCH:
                flush_edges()
            return
        # Earlier files' edges go first, so rows keep the order an unbatched
        # write gives them (community detection reads edges in row order) and
        # the flow capture below reads them.
        if pending_edges:
            flush_edges()
        file_paths = expand_changed_file_paths(store, [rel_path], repo_root=repo_root)
        cleared_entry_qns.update(capture_affected_flow_entry_points(store, file_paths))
        flow_node_ids.update(capture_flow_node_ids(store, file_paths))
        store.store_file_nodes_edges(str(repo_root / rel_path), nodes, edges, fhash)
        stored_sources[rel_path] = fhash

    # Under the native engine the stored files are committed a group at a
    # time: one commit per file rewrote the shared index pages every time.
    # When they replace most of the edge rows, the edge indexes are dropped
    # and rebuilt once instead.
    fast_writes = fast_engine_enabled()
    bulk_edges = fast_writes and len(to_parse) >= 8 and store.edge_row_share(
        str(repo_root / rel_path) for rel_path in to_parse
    ) >= _BULK_EDGE_SHARE
    with (
        store.grouped_writes(_GROUPED_WRITE_FILES, bulk_edges=bulk_edges) if fast_writes
        else nullcontext()
    ):
        use_serial = os.environ.get("CRG_SERIAL_PARSE", "") == "1"
        parsed_files = 0

        if use_serial or len(to_parse) < 8:
            for rel_path in to_parse:
                abs_path = repo_root / rel_path
                try:
                    source = abs_path.read_bytes()
                    fhash = hashlib.sha256(source).hexdigest()
                    ready = preparsed.pop(rel_path, None)
                    if ready is not None and ready[0] == source:
                        nodes, edges = ready[1], ready[2]
                    else:
                        nodes, edges = parser.parse_bytes(abs_path, source)
                except (OSError, PermissionError) as e:
                    errors.append({"file": rel_path, "error": str(e)})
                    continue
                except Exception as e:
                    logger.warning("Error parsing %s: %s", rel_path, e)
                    errors.append({"file": rel_path, "error": str(e)})
                    continue
                # Parse succeeded: note this file's flows, then replace its nodes.
                # Same reasoning as the serial loop in full_build: a failed write
                # is not a failed parse. Letting it propagate stops the update
                # before the freshness anchor is advanced, so the next run still
                # sees this file as changed.
                store_parsed(rel_path, nodes, edges, fhash)
                remaining_identity.discard(rel_path)
                parsed_files += 1
                total_nodes += len(nodes)
                total_edges += len(edges)
        else:
            # See full-build comment above for executor kind rationale.
            args_list: list[tuple[str, ...]] = [(rel_path, str(repo_root)) for rel_path in to_parse]
            with _probed_executor(parser, to_parse, _MAX_PARSE_WORKERS) as executor:
                for rel_path, nodes, edges, error, fhash in _parse_results(
                    executor, args_list, 20,
                ):
                    if error:
                        logger.warning("Error parsing %s: %s", rel_path, error)
                        errors.append({"file": rel_path, "error": error})
                        continue
                    store_parsed(rel_path, nodes, edges, fhash)
                    remaining_identity.discard(rel_path)
                    parsed_files += 1
                    total_nodes += len(nodes)
                    total_edges += len(edges)

        flush_edges()
    if fast_engine_enabled():
        _save_source_copies(store, repo_root, stored_sources)

    failed_dependents = dependent_files & {error["file"] for error in errors}
    if failed_dependents != dependents_pending:
        store.set_metadata(_DEPENDENTS_PENDING_KEY, json.dumps(sorted(failed_dependents)))

    removed_files = 0
    to_remove = sorted(set(missing_paths) | set(stale_files))
    if to_remove:
        remove_paths = expand_changed_file_paths(
            store, to_remove, repo_root=repo_root,
        )
        cleared_entry_qns |= clear_flows_for_files(store, remove_paths)
        # Return incoming C# calls to their raw references while the deleted
        # declarations can still be joined, so a recreated type binds again.
        restore_csharp_references(store, to_remove)
        removed_files = store.remove_files_permanently(
            to_remove, stored_paths=True,
        )

    # Remap surviving community IDs onto replacement nodes, drop orphan flow
    # rows, and remove community rows that no longer have any members.
    if community_by_qn is None:
        remap_captured_community_assignments(store)
    else:
        remap_community_assignments(store, community_by_qn)
    remap_flow_node_ids(store, flow_node_ids)
    purge_orphan_flow_data(store)
    purge_empty_communities(store)

    flow_entry_point_qns = sorted(cleared_entry_qns)
    communities_were_affected = (
        (communities_captured > 0 and (parsed_files > 0 or bool(to_remove)))
        or bool(missing_paths)
        or bool(stale_files)
    )

    files_updated = parsed_files + removed_files
    if nested_upgrade or pending_nested:
        failed = {error["file"] for error in errors}
        store.set_metadata(_NESTED_SCOPE_METADATA_KEY, NESTED_SCOPE_IDENTITY_VERSION)
        store.set_metadata(
            _NESTED_SCOPE_PENDING_KEY, json.dumps(sorted(pending_nested & failed)),
        )
    if csharp_upgrade or pending_csharp or any(p.endswith(".cs") for p in all_files):
        store.set_metadata(_CSHARP_IDENTITY_METADATA_KEY, CSHARP_IDENTITY_VERSION)
        store.set_metadata(_CSHARP_PENDING_METADATA_KEY, json.dumps(sorted(
            error["file"] for error in errors if error["file"].endswith(".cs")
        )))
    if identity_pending is not None and remaining_identity != identity_pending:
        _store_cpp_identity_pending(store, remaining_identity)
        store.commit()

    has_graph_changes = bool(files_updated or stale_files)
    candidate_paths = set(all_files) | set(stale_files) | missing_paths

    # Only re-run language-specific resolvers when the graph actually changed
    # and the relevant language files were involved.
    python_changed = has_graph_changes and any(
        path.endswith(".py") for path in candidate_paths
    )
    python_stats = _run_python_resolver(store) if python_changed else None

    rescript_changed = has_graph_changes and any(
        rp.endswith((".res", ".resi")) for rp in all_files
    )
    rescript_stats = (
        _run_rescript_resolver(store) if rescript_changed else None
    )

    # Like python_changed above, include stale/missing paths so a deletion
    # that only surfaces through reconciliation still clears derived state
    # (e.g. virtual Spring Event nodes — issue #474).
    spring_changed = has_graph_changes and any(
        path.endswith(".java") for path in candidate_paths
    )
    spring_stats = _run_spring_resolver(store) if spring_changed else None
    aop_stats = _run_aop_resolver(store) if spring_changed else None
    spring_event_stats = (
        _run_spring_event_resolver(store) if spring_changed else None
    )
    temporal_stats = _run_temporal_resolver(store) if spring_changed else None
    hcl_changed = has_graph_changes and any(
        rp.endswith((".tf", ".hcl")) for rp in all_files
    )
    hcl_stats = _run_hcl_resolver(store) if hcl_changed else None
    # Project-only edits can rebind C# calls without reparsing a source file,
    # so a project file runs the resolver even when no source was stored.
    scoped_changed = any(
        (has_graph_changes and rp.endswith((".php", ".rs", ".cs")))
        or _is_csharp_project(rp)
        for rp in candidate_paths
    )
    scoped_stats = _run_scoped_resolver(store, repo_root) if scoped_changed else None
    reparsed_py = [p for p in reparsed_paths if p.endswith(".py")]
    jedi_stats = (
        _run_jedi_enrichment(store, repo_root, files=reparsed_py, enrich=enrich)
        if reparsed_py else None
    )
    if files_updated and followed_dirs:
        _relink_stored_edges(store, repo_root, followed_dirs)
    target_refresh_owed = False
    if has_graph_changes or scoped_changed:
        if defer_target_refresh:
            target_refresh_owed = True
        else:
            _refresh_target_resolution(store)

    # Freshness follows what was stored. A file that failed to parse is
    # reported in ``errors`` and keeps its previous rows; it must not stop the
    # successfully stored files from being recorded as current, otherwise one
    # persistently failing file pins the anchor forever (every later update
    # re-diffs the same range, and a failed full build forces full rebuilds).
    # Explicit batches (watch mode, ``--base``) record HEAD when they stored
    # something; an explicit batch that stored nothing is not evidence that
    # the graph matches HEAD, so it keeps the old anchor.
    freshness_advanced = False
    if files_updated or authoritative_git_sync:
        store.set_metadata("last_updated", time.strftime("%Y-%m-%dT%H:%M:%S"))
        store.set_metadata("last_build_type", "incremental")
        if not remaining_identity:
            store.set_metadata(_CPP_IDENTITY_METADATA_KEY, CPP_IDENTITY_VERSION)
        # Same point as in ``full_build``: the changed files are stored, so a
        # kill from here leaves only derived data to rebuild.
        advance_to_postprocess_pending(store)
        freshness_advanced = _store_vcs_metadata(repo_root, store)
        store.commit()

    if parsed_files >= 20 and hasattr(parser, "clear_caches"):
        parser.clear_caches(include_parsers=True, release_memory=(parsed_files >= 50))
    _PARSE_WORKER_STATE.__dict__.clear()
    if hasattr(store, "_invalidate_cache"):
        store._invalidate_cache()

    return {
        "target_refresh_owed": target_refresh_owed,
        "files_updated": files_updated,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "changed_files": list(changed_files),
        "dependent_files": list(dependent_files),
        # Internal: importers left as stored, which ``build`` pops.
        "kept_importers": kept_importers,
        "stale_files_removed": len(stale_files),
        "flow_entry_point_qns": flow_entry_point_qns,
        "communities_were_affected": communities_were_affected,
        "errors": errors,
        "freshness_advanced": freshness_advanced,
        "python_resolution": python_stats,
        "rescript_resolution": rescript_stats,
        "spring_resolution": spring_stats,
        "aop_resolution": aop_stats,
        "event_resolution": spring_event_stats,
        "temporal_resolution": temporal_stats,
        "hcl_resolution": hcl_stats,
        "scoped_resolution": scoped_stats,
        "jedi_enrichment": jedi_stats,
        **({"identity_rebuild": True} if csharp_upgrade else {}),
    }


# ---------------------------------------------------------------------------
# Watch mode
# ---------------------------------------------------------------------------


_DEBOUNCE_SECONDS = 1


class _WatchDebouncer(threading.Thread):
    """Batch events until a quiet interval passes, then hand them on.

    The algorithm of watchdog 6.0.0's ``EventDebouncer``, with one change:
    the wait for a first event checks for queued events and for a stop
    under the condition lock before it sleeps.  watchdog's waits
    unconditionally, so an event or a stop that arrives between ``start()``
    and that first wait is notified to nobody and then slept on.  The
    observer starts before startup work, so that event can be the only one.
    """

    def __init__(self, interval: float, callback: Callable[[list[Any]], None]) -> None:
        super().__init__(name="crg-watch-debouncer", daemon=True)
        self._interval = interval
        self._callback = callback
        self._events: list[Any] = []
        self._stopping = False
        self._cond = threading.Condition()

    def handle_event(self, event: Any) -> None:
        with self._cond:
            self._events.append(event)
            self._cond.notify()

    def requeue(self, events: list[Any]) -> None:
        """Put a batch that could not be written back, ahead of newer events.

        The run loop then waits out one quiet interval and hands it on again,
        with the condition released, so a stop still gets through meanwhile.
        """
        with self._cond:
            self._events[:0] = events
            self._cond.notify()

    def stop(self) -> None:
        """Ask the thread to exit; events still queued are dropped, as in watchdog."""
        with self._cond:
            self._stopping = True
            self._cond.notify()

    def run(self) -> None:
        with self._cond:
            while True:
                while not self._events and not self._stopping:
                    self._cond.wait()
                if self._interval:
                    # Every further event restarts the quiet interval.
                    while not self._stopping:
                        if not self._cond.wait(timeout=self._interval):
                            break
                if self._stopping:
                    break
                events, self._events = self._events, []
                # Called with the condition held, as watchdog does: events
                # arriving meanwhile wait in handle_event for the next batch.
                self._callback(events)


def _raise_watch_update_errors(result: dict, context: str) -> None:
    """Fail the watch boundary when an incremental update reports errors."""
    errors = result.get("errors") or []
    if not errors:
        return
    details = "; ".join(
        f"{error.get('file', 'unknown')}: {error.get('error', 'unknown error')}"
        for error in errors
    )
    raise RuntimeError(f"{context} reported errors: {details}")


def _raise_watch_postprocess_warnings(result: object) -> None:
    """Treat structured post-processing warnings as a failed watch update.

    One warning is exempt: an explicit embedding refresh that found no index
    to refresh. The graph update itself succeeded and the post-processing step
    has already logged the notice, so the watch keeps running. A refresh that
    fails against an existing index still fails the update.
    """
    if not isinstance(result, dict):
        return
    from .embeddings import REFRESH_SKIPPED_WARNING

    warnings = [
        warning
        for warning in result.get("warnings") or []
        if warning != REFRESH_SKIPPED_WARNING
    ]
    if warnings:
        details = "; ".join(str(warning) for warning in warnings)
        raise RuntimeError(f"post-processing reported warnings: {details}")


# ---------------------------------------------------------------------------
# Watch scheduling and supervision
# ---------------------------------------------------------------------------

# A single recursive watch on the repository root makes the OS register one
# watch per directory in the tree — including every temp directory a build tool
# churns through inside ``target/`` or ``node_modules/``.  Planning the watches
# ourselves keeps ignored trees off the OS watch list entirely.  See: #811.
_WATCH_PLAN_DEPTH = env_int("CRG_WATCH_PLAN_DEPTH", 3)
_MAX_WATCH_SCHEDULES = env_int("CRG_MAX_WATCH_SCHEDULES", 24)
# Splitting a watch costs one watchdog emitter, so it has to buy more than it
# costs: an ignored tree is only worth excluding once it holds this many
# directories.  A lone ``__pycache__`` is not worth a thread; ``target/`` is.
_WATCH_SPLIT_MIN_DIRS = env_int("CRG_WATCH_SPLIT_MIN_DIRS", 4)
_WATCH_HEALTH_INTERVAL = env_float("CRG_WATCH_HEALTH_INTERVAL", 10.0)
_WATCH_STOP_TIMEOUT = 10.0
_WATCH_TICK_SECONDS = 1.0
_WATCH_LOCK_POLL_SECONDS = 0.25
# A failed recursive promotion is retried no more often than this. Each attempt
# walks the parent subtree and, on Linux, can leave a partly built inotify
# instance behind, so retrying every tick would consume the quota it waits for.
_PROMOTION_RETRY_SECONDS = 30.0
# Upper bound on the refused-watch record.  It is pruned of directories that no
# longer exist on every reconciliation tick, so reaching this cap means a tree
# that genuinely cannot be watched is larger than anyone will read; keeping the
# most recent refusals is more useful than keeping the first ones.
_MAX_UNWATCHED_TRACKED = env_int("CRG_MAX_UNWATCHED_TRACKED", 256)


def _watch_child_dirs(
    directory: Path,
    cache: dict[Path, list[Path]] | None = None,
) -> list[Path]:
    """Return the real (non-symlink) subdirectories of *directory*."""
    if cache is not None and directory in cache:
        return cache[directory]
    children = [directory / name for name, is_dir in _child_directories(directory) if is_dir]
    if cache is not None:
        cache[directory] = children
    return children


def _ignored_tree_weight(directory: Path, cap: int) -> int:
    """Count the directories inside an ignored tree, stopping at *cap*.

    Used to decide whether excluding the tree is worth a separate watch.  The
    count stops as soon as the cap is reached, so probing ``node_modules`` is
    barely more expensive than probing an empty ``__pycache__``.
    """
    if cap <= 0:
        return 0
    total = 1
    queue = [directory]
    while queue and total < cap:
        current = queue.pop()
        for name, is_dir in _child_directories(current):
            if not is_dir:
                continue
            total += 1
            if total >= cap:
                return total
            queue.append(current / name)
    return total


def _plan_watch_subtree(
    directory: Path,
    repo_root: Path,
    ignore_patterns: list[str],
    depth: int,
    max_depth: int,
    cache: dict[Path, list[Path]],
    split_threshold: int = _WATCH_SPLIT_MIN_DIRS,
) -> tuple[bool, list[tuple[Path, bool]]]:
    """Plan the watches covering *directory*.

    Returns ``(clean, plan)``.  ``clean`` means nothing below *directory*
    within *max_depth* is worth excluding, in which case a single recursive
    watch covers it.  Otherwise the directory is watched non-recursively and
    each surviving child is planned in turn, so the ignored subtree is never
    handed to the OS at all.
    """
    ignored_weight = 0
    kept: list[Path] = []
    for child in _watch_child_dirs(directory, cache):
        if _should_ignore(child.relative_to(repo_root).as_posix(), ignore_patterns):
            if ignored_weight < split_threshold:
                ignored_weight += _ignored_tree_weight(child, split_threshold - ignored_weight)
        else:
            kept.append(child)
    clean = ignored_weight < split_threshold
    if depth >= max_depth:
        if clean:
            return True, [(directory, True)]
        return False, [(directory, False)] + [(child, True) for child in kept]
    child_plans: list[tuple[Path, bool]] = []
    for child in kept:
        child_clean, child_plan = _plan_watch_subtree(
            child, repo_root, ignore_patterns, depth + 1, max_depth, cache, split_threshold
        )
        clean = clean and child_clean
        child_plans.extend(child_plan)
    if clean:
        return True, [(directory, True)]
    return False, [(directory, False)] + child_plans


def _plan_watch_paths(
    repo_root: Path,
    ignore_patterns: list[str],
    max_depth: int = _WATCH_PLAN_DEPTH,
    max_schedules: int = _MAX_WATCH_SCHEDULES,
    split_threshold: int = _WATCH_SPLIT_MIN_DIRS,
) -> list[tuple[Path, bool]]:
    """Return the ``(path, recursive)`` watches that cover the repo.

    Deeper plans exclude more ignored trees but cost one watchdog emitter each,
    so an over-budget plan is retried at a shallower depth before falling back
    to the single recursive root watch.
    """
    plan, _ = _plan_watch_paths_with_status(
        repo_root, ignore_patterns, max_depth, max_schedules, split_threshold
    )
    return plan


def _plan_watch_paths_with_status(
    repo_root: Path,
    ignore_patterns: list[str],
    max_depth: int = _WATCH_PLAN_DEPTH,
    max_schedules: int = _MAX_WATCH_SCHEDULES,
    split_threshold: int = _WATCH_SPLIT_MIN_DIRS,
) -> tuple[list[tuple[Path, bool]], bool]:
    """Return the watch plan and whether the budget fallback was required."""
    cache: dict[Path, list[Path]] = {}
    for depth in range(max(1, max_depth), 0, -1):
        _, plan = _plan_watch_subtree(
            repo_root, repo_root, ignore_patterns, 0, depth, cache, split_threshold
        )
        if len(plan) <= max(1, max_schedules):
            return plan, False
    logger.warning(
        "%s needs more than %d watches to skip its ignored trees; "
        "falling back to one recursive watch (raise CRG_MAX_WATCH_SCHEDULES to split it)",
        repo_root,
        max_schedules,
    )
    return [(repo_root, True)], True


def _run_time_boxed(operation: Callable[[], Any], description: str, timeout: float = 10.0) -> None:
    """Run *operation* on a throwaway thread so a wedged watcher cannot hang exit.

    Watchdog's teardown joins its emitter threads, and the whole point of this
    module's health check is that one of those threads may be stuck.  Every
    watchdog thread is a daemon thread, so abandoning the join is safe.
    """

    def _call() -> None:
        try:
            operation()
        except Exception as exc:  # noqa: BLE001 - teardown must not mask the real error
            logger.debug("%s failed: %s", description, exc)

    thread = threading.Thread(target=_call, name="crg-watch-teardown", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        logger.warning(
            "%s did not finish in %.0fs; leaving it to process exit", description, timeout
        )


def _watch_health_path(repo_root: Path) -> Path | None:
    """Where this watcher publishes its health, or None if that is unavailable."""
    try:
        from .daemon import watch_health_path

        return watch_health_path(repo_root)
    except Exception as exc:  # noqa: BLE001 - health reporting is best-effort
        logger.debug("Watcher health reporting disabled: %s", exc)
        return None


def _watch_identity(path: str | Path) -> tuple[int, int, float] | None:
    """Identify a directory by inode, not by name.

    ``rm -rf src && mkdir src`` leaves the path spelled exactly as before while
    the watch on it is dead, so a name is not an identity.  ``st_birthtime``
    joins the tuple where the platform has it (macOS, Windows), which catches
    the recreated directory that happens to reuse an inode.
    """
    try:
        status = os.stat(path)
    except OSError:
        return None
    return (status.st_dev, status.st_ino, float(getattr(status, "st_birthtime", 0.0)))


class _WatchEntry(NamedTuple):
    """One scheduled watch: the watchdog handle and the directory it covers."""

    handle: Any
    identity: tuple[int, int, float] | None


class _WatchSupervisor:
    """Owns the observer's watches and reports whether they still work.

    Three jobs, all deliberately cheap:

    * schedule only the directories that survive the ignore patterns, so the OS
      never registers a watch inside an ignored tree;
    * adopt directories created later underneath a non-recursive watch, and
      notice when a watched directory has been replaced by a new one wearing
      the same name;
    * notice a dead watchdog thread and publish watcher health, so a stalled
      watcher stops looking healthy to ``crg-daemon status``.
    """

    def __init__(
        self,
        observer: Any,
        repo_root: Path,
        ignore_patterns: list[str],
        health_path: Path | None = None,
        max_schedules: int = _MAX_WATCH_SCHEDULES,
    ) -> None:
        self._observer = observer
        # One boundary resolves the path.  ``--repo .`` stays relative all the
        # way down from the CLI, and a relative root would make every
        # ``relative_to`` on an absolute event path raise.
        self._repo_root = Path(os.path.abspath(repo_root))
        self._ignore_patterns = ignore_patterns
        self._health_path = health_path
        self._max_schedules = max(1, max_schedules)
        self._handler: Any = None
        self._watches: dict[str, _WatchEntry] = {}
        # Followed symlinked folders outside the repository (#269). Kept apart
        # from the repository plan, which would otherwise release them.
        self._extra: dict[str, _WatchEntry] = {}
        self._shallow: set[str] = set()
        self._live_threads: dict[int, threading.Thread] = {}
        self._repaired_roots: set[str] = set()
        self._replan_requested = False
        self._replan_retry_at = 0.0
        self._ignored_boundaries: dict[str, bool] = {}
        self._degraded = False
        self._promotion_failed = False
        # Directories the OS refused to watch (inotify ENOSPC, the watch
        # budget in #811).  Losing coverage quietly is the worst thing a
        # watcher can do, so this record feeds `degraded` and, when it swallows
        # everything, ends the process.  A dict, not a set, because it is
        # bounded by age as well as by existence: refusals are only ever
        # dropped on a successful reschedule or an explicit release, and a
        # directory that was refused and then deleted — a build tree recreated
        # on every run — would otherwise be remembered, and published to the
        # health file, for as long as the daemon lives.  Path -> wall-clock
        # time of the most recent refusal, newest last.
        self._unwatched: dict[str, float] = {}
        self._refused_to_index: list[str] = []
        self._promotion_retry_at: dict[str, float] = {}
        self._last_health_write = 0.0
        self._last_health_state: tuple[bool, bool, tuple[str, ...]] | None = None
        self._started_at = time.time()
        self._token = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"

    # -- scheduling -----------------------------------------------------

    @property
    def watched_paths(self) -> list[str]:
        return sorted(self._watches)

    @property
    def degraded(self) -> bool:
        """True for coarser coverage, a failed promotion, or a refused watch."""
        return self._degraded or self._promotion_failed or bool(self._unwatched)

    @property
    def unwatched_paths(self) -> list[str]:
        """Directories the OS refused to watch, so they are not covered."""
        return sorted(self._unwatched)

    def attach(self, observer: Any) -> None:
        """Bind the observer that the watches are scheduled on."""
        self._observer = observer

    def schedule_initial(self, handler: Any) -> None:
        """Schedule the planned watches for *handler*."""
        self._handler = handler
        plan, fallback = _plan_watch_paths_with_status(
            self._repo_root,
            self._ignore_patterns,
            max_schedules=self._max_schedules,
        )
        self._degraded = fallback
        for path, recursive in plan:
            self._schedule(path, recursive=recursive)
        self._remember_ignored_boundaries()
        logger.info(
            "Watching %d path(s) under %s; ignored trees are never registered",
            len(self._watches),
            self._repo_root,
        )

    def _schedule(self, path: Path, *, recursive: bool) -> None:
        key = str(path)
        if key in self._watches:
            return
        try:
            handle = self._observer.schedule(self._handler, key, recursive=recursive)
        except OSError as exc:
            # Recording the loss is the whole point.  Swallowing the OSError
            # here (inotify's ENOSPC when the OS watch budget is exhausted)
            # left the supervisor watching nothing while `report_health`
            # published observer_alive=true, degraded=false and `crg-daemon
            # status` printed "ok" — blind, and claiming otherwise.
            # `_promote_to_recursive` already marked itself degraded on the
            # same failure; this path did not.
            self._note_unwatched(key)
            logger.warning(
                "Could not watch %s: %s — coverage of that directory is lost", key, exc
            )
            return
        self._unwatched.pop(key, None)
        self._watches[key] = _WatchEntry(handle, _watch_identity(key))
        if recursive:
            self._shallow.discard(key)
        else:
            self._shallow.add(key)

    def sync_extra_roots(self, roots: set[str]) -> None:
        """Keep one recursive watch on each followed folder outside the repo.

        Events inside such a folder arrive under its real path; the handler
        turns them into an update of the files stored under the link.
        """
        if self._handler is None:  # pragma: no cover - never scheduled
            return
        for key in sorted(self._extra):
            entry = self._extra[key]
            if key in roots and entry.identity == _watch_identity(key):
                continue
            del self._extra[key]
            _run_time_boxed(
                partial(self._observer.unschedule, entry.handle),
                f"unschedule {key}",
                timeout=_WATCH_STOP_TIMEOUT,
            )
        for key in sorted(roots - set(self._extra)):
            try:
                handle = self._observer.schedule(self._handler, key, recursive=True)
            except OSError as exc:
                logger.warning(
                    "Could not watch followed folder %s: %s — changes in it are "
                    "picked up by the next update",
                    key, exc,
                )
                continue
            self._extra[key] = _WatchEntry(handle, _watch_identity(key))

    def request_replan(self) -> None:
        """Reconsider the plan after a directory change seen by watchdog."""
        self._replan_requested = True

    def _remember_ignored_boundaries(self) -> None:
        boundaries: dict[str, bool] = {}
        for parent in self._shallow:
            for child in _watch_child_dirs(Path(parent)):
                relative = Path(child).relative_to(self._repo_root).as_posix()
                if _should_ignore(relative, self._ignore_patterns):
                    boundaries[str(child)] = (
                        _ignored_tree_weight(child, _WATCH_SPLIT_MIN_DIRS)
                        >= _WATCH_SPLIT_MIN_DIRS
                    )
        self._ignored_boundaries = boundaries

    def _replan_if_requested(self) -> None:
        if not self._replan_requested:
            return
        if time.monotonic() < self._replan_retry_at:
            # Still cooling down after a refusal: the old plan stays in place
            # and health keeps reporting it.
            self._promotion_failed = True
            return
        self._replan_requested = False
        plan, fallback = _plan_watch_paths_with_status(
            self._repo_root,
            self._ignore_patterns,
            max_schedules=self._max_schedules,
        )
        if fallback and self._watches:
            # Nothing fits the budget. What is installed already covers the
            # repository, and a root watch would hand every ignored tree back.
            self._remember_ignored_boundaries()
            return
        desired = {str(path): recursive for path, recursive in plan}
        current = {path: path not in self._shallow for path in self._watches}
        provisional: list[tuple[str, Any, bool]] = []
        try:
            # Keep the current plan installed until every new or replacement
            # registration succeeds.  A failed registration must not turn a
            # working parent watch into a coverage gap for its descendants.
            for planned_path, recursive in plan:
                key = str(planned_path)
                if key in current and desired[key] == current[key]:
                    continue
                if key in current and desired[key] != current[key]:
                    continue
                handle = self._observer.schedule(self._handler, key, recursive=recursive)
                provisional.append((key, handle, recursive))
            for planned_path, recursive in plan:
                key = str(planned_path)
                if key not in current or desired[key] == current[key]:
                    continue
                handle = self._observer.schedule(self._handler, key, recursive=recursive)
                provisional.append((key, handle, recursive))
        except OSError as exc:
            logger.warning(
                "Could not apply watch replan; keeping existing watches and retrying "
                "in %.0fs: %s",
                _PROMOTION_RETRY_SECONDS,
                exc,
            )
            for key, handle, _ in provisional:
                _run_time_boxed(
                    partial(self._observer.unschedule, handle),
                    f"rollback watch registration {key}",
                    timeout=_WATCH_STOP_TIMEOUT,
                )
            # Nothing else asks again on a quiet repository.
            self._replan_requested = True
            self._replan_retry_at = time.monotonic() + _PROMOTION_RETRY_SECONDS
            self._promotion_failed = True
            return

        for current_path in current:
            if current_path not in desired or desired[current_path] != current[current_path]:
                self._release_directory(current_path)
        for key, handle, recursive in provisional:
            self._watches[key] = _WatchEntry(handle, _watch_identity(key))
            if recursive:
                self._shallow.discard(key)
            else:
                self._shallow.add(key)
        # The plan in place is now exactly the one asked for, and every watch in
        # it was accepted, so nothing from an earlier plan is still outstanding.
        self._replan_retry_at = 0.0
        self._degraded = fallback
        self._unwatched.clear()
        self._promotion_retry_at.clear()
        self._remember_ignored_boundaries()

    def rewatch_all(self) -> bool:
        """Re-attempt the whole watch plan after a total loss of coverage.

        An exhausted OS watch budget is often transient — the build tool that
        consumed it finishes, or the user raises the limit — so a watcher that
        ended up watching nothing tries once more before giving up.  Returns
        True when at least one watch is live afterwards.
        """
        if self._handler is None:  # pragma: no cover - never scheduled
            return False
        self._promotion_retry_at.clear()
        plan = _plan_watch_paths(
            self._repo_root,
            self._ignore_patterns,
            max_schedules=self._max_schedules,
        )
        for path, recursive in plan:
            self._schedule(path, recursive=recursive)
        self._prune_unwatched()
        if self._watches:
            logger.warning(
                "Re-established %d watch(es) on %s after a total loss of coverage",
                len(self._watches),
                self._repo_root,
            )
        return bool(self._watches)

    def sync_watches(
        self, *, ignore_patterns: list[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        """Reconcile the watches under every non-recursive watch.

        Returns ``(adopted, vanished)`` as absolute paths, so the caller can
        index a directory that appeared and reconcile one that disappeared.

        Directory events cannot be used for this.  macOS drops every directory
        event for a child of a non-recursive watch (``FSEventsEmitter.
        _is_recursive_event``), so a brand-new top-level directory — or one
        recreated by ``rm -rf src && mkdir src`` — would never be noticed and
        would stay unindexed forever.  One ``scandir`` per non-recursive watch
        per tick (typically one or two) is nothing next to the thousands of
        kernel watches this planning saves, and it cannot go blind.
        """
        # Batch processing publishes a fresh list; scheduling remains on this
        # thread so adoption cannot race against liveness or watch promotion.
        previous_patterns = self._ignore_patterns
        if ignore_patterns is not None:
            self._ignore_patterns = ignore_patterns
        adopted: list[str] = []
        vanished: list[str] = []
        self._promotion_failed = False
        for parent in sorted(self._shallow):
            present = {
                name for name, is_dir in _child_directories(Path(parent)) if is_dir
            }
            for name in sorted(present):
                candidate_path = Path(parent) / name
                relative = candidate_path.relative_to(self._repo_root).as_posix()
                if _should_ignore(relative, self._ignore_patterns):
                    above_threshold = (
                        _ignored_tree_weight(candidate_path, _WATCH_SPLIT_MIN_DIRS)
                        >= _WATCH_SPLIT_MIN_DIRS
                    )
                    key = str(candidate_path)
                    if self._ignored_boundaries.get(key, False) != above_threshold:
                        self.request_replan()
                    self._ignored_boundaries[key] = above_threshold
            for child in sorted(self._children_of(parent)):
                if os.path.basename(child) not in present:
                    self._release_directory(child)
                    vanished.append(child)
                elif self._watches[child].identity != _watch_identity(child):
                    # Same name, different directory: the watch on it died with
                    # the old inode.  Release it now so the loop below adopts
                    # the replacement, instead of mistaking it for a corpse.
                    logger.info("Directory %s was replaced; re-watching it", child)
                    self._release_directory(child)
                    vanished.append(child)
            for name in sorted(present):
                if parent not in self._shallow:
                    # A promotion replaced this parent with one recursive
                    # watch, which already covers everything below it.
                    break
                candidate = os.path.join(parent, name)
                if candidate in self._watches:
                    continue
                newly_included = (
                    previous_patterns is not self._ignore_patterns
                    and _should_ignore(
                        Path(candidate).relative_to(self._repo_root).as_posix(),
                        previous_patterns,
                    )
                )
                refused_before = candidate in self._unwatched
                if self._adopt_directory(candidate, required=newly_included):
                    adopted.append(candidate)
                elif candidate in self._unwatched and not refused_before:
                    self._refused_to_index.append(candidate)
        self._prune_unwatched()
        self._replan_if_requested()
        return adopted, vanished

    def take_refused_to_index(self) -> list[str]:
        """Directories newly refused a watch, whose files still need indexing.

        Each is returned once. The watch is retried every tick, and re-reading
        the tree on every retry would pass for live events in watcher health.
        """
        paths, self._refused_to_index = self._refused_to_index, []
        return paths

    def _note_unwatched(self, key: str) -> None:
        """Record a directory the OS refused, newest last, and bound the record."""
        self._unwatched.pop(key, None)
        self._unwatched[key] = time.time()
        while len(self._unwatched) > _MAX_UNWATCHED_TRACKED:
            self._unwatched.pop(next(iter(self._unwatched)))

    def _prune_unwatched(self) -> None:
        """Forget refusals for directories that are no longer there.

        A refused directory never enters ``_watches``, so neither a successful
        reschedule nor ``_release_directory`` ever reaches it once it is
        deleted.  Without this the record only grows: ``degraded`` stays true
        for the daemon's whole lifetime over directories that do not exist,
        and ``crg-daemon status`` keeps reporting a gap nobody can close.
        """
        for path in [p for p in self._unwatched if not os.path.isdir(p)]:
            self._unwatched.pop(path, None)

    def _children_of(self, parent: str) -> list[str]:
        """Watched paths directly underneath *parent*."""
        return [path for path in self._watches if os.path.dirname(path) == parent]

    def _descendants_of(self, parent: str) -> list[str]:
        """Watched paths anywhere underneath *parent*, at any depth."""
        prefix = parent.rstrip(os.sep) + os.sep
        return [path for path in self._watches if path.startswith(prefix)]

    def _adopt_directory(self, candidate: str, *, required: bool = False) -> bool:
        """Watch a directory that appeared under a non-recursive watch.

        Planned the same way startup plans the repository: a module arriving
        from a branch switch must not hand its ``node_modules`` and ``target``
        straight back to the OS, which is the exposure #811 is about.
        """
        try:
            relative = Path(candidate).relative_to(self._repo_root).as_posix()
        except ValueError:
            return False
        if _should_ignore(relative, self._ignore_patterns):
            logger.debug("Not watching ignored directory %s", relative)
            return False
        plan = self._affordable_plan(Path(candidate))
        if plan is None:
            # Promoting the parent — often the repository root — hands every
            # ignored tree under it back to the OS, which is the condition
            # #811 is about.  It is the last resort, never the first.
            promoted = self._promote_to_recursive(os.path.dirname(candidate))
            if required and not promoted:
                raise RuntimeError(f"Cannot watch newly included directory: {candidate}")
            return promoted
        for path, recursive in plan:
            self._schedule(path, recursive=recursive)
            if required and str(path) not in self._watches:
                raise RuntimeError(f"Cannot watch newly included directory: {path}")
        if candidate not in self._watches:
            # Refused, and recorded in _unwatched. The next tick tries again,
            # so this is not an adoption yet.
            return False
        logger.info("Watching new directory %s (%d watch(es))", relative, len(plan))
        return True

    def _affordable_plan(self, directory: Path) -> list[tuple[Path, bool]] | None:
        """The most selective plan for *directory* that fits the budget.

        Mirrors :func:`_plan_watch_paths`: try the deepest split first, then
        shallower ones, then a single recursive watch on the directory itself.
        Only when even one slot is unavailable does the caller fall back to
        promoting the parent.
        """
        cache: dict[Path, list[Path]] = {}
        available = self._max_schedules - len(self._watches)
        if available <= 0:
            return None
        for depth in range(max(1, _WATCH_PLAN_DEPTH), 0, -1):
            _, plan = _plan_watch_subtree(
                directory, self._repo_root, self._ignore_patterns, 0, depth, cache
            )
            if len(plan) <= available:
                return plan
        # One recursive watch still filters every other directory in the repo.
        return [(directory, True)]

    def _promote_to_recursive(self, parent: str) -> bool:
        """Replace the filtered plan only after its recursive watch is live."""
        retry_at = self._promotion_retry_at.get(parent)
        if retry_at is not None and time.monotonic() < retry_at:
            # Still inside the cool-down from the last failure: coverage stays
            # as it is and health keeps reporting the gap.
            self._promotion_failed = True
            return False
        # Watchdog distinguishes handles by both path and recursive flag. Bypass
        # _schedule's path-only dedup so both parent watches can coexist briefly.
        try:
            handle = self._observer.schedule(self._handler, parent, recursive=True)
        except OSError as exc:
            self._promotion_failed = True
            self._promotion_retry_at[parent] = time.monotonic() + _PROMOTION_RETRY_SECONDS
            logger.warning(
                "Could not promote watch on %s; keeping existing watches and retrying "
                "in %.0fs: %s",
                parent,
                _PROMOTION_RETRY_SECONDS,
                exc,
            )
            return False
        self._promotion_retry_at.pop(parent, None)
        for path in [parent, *self._descendants_of(parent)]:
            self._release_directory(path)
        self._watches[parent] = _WatchEntry(handle, _watch_identity(parent))
        self._degraded = True
        logger.warning(
            "Watch budget of %d reached; watching %s recursively instead — ignored "
            "trees under it are watched again. Raise CRG_MAX_WATCH_SCHEDULES to "
            "keep filtering.",
            self._max_schedules,
            parent,
        )
        return True

    def _release_directory(self, path: str) -> None:
        entry = self._watches.pop(path, None)
        self._shallow.discard(path)
        self._repaired_roots.discard(path)
        # A directory we deliberately let go is not a coverage gap.
        self._unwatched.pop(path, None)
        if entry is None:
            return
        # unschedule() joins the emitter thread with no timeout, and a wedged
        # emitter is the very thing this class exists to survive.
        _run_time_boxed(
            lambda: self._observer.unschedule(entry.handle),
            f"unschedule {path}",
            timeout=_WATCH_STOP_TIMEOUT,
        )

    # -- liveness -------------------------------------------------------

    def _watchdog_threads(self) -> list[tuple[threading.Thread, str | None]]:
        """Every thread the observer depends on, with the root it watches.

        The dispatcher, each emitter, and any reader thread an emitter owns
        (inotify keeps its buffer thread there) can die on their own; the
        process survives all three, which is what makes the failure silent.
        """
        threads: list[tuple[threading.Thread, str | None]] = []
        observer = self._observer
        if isinstance(observer, threading.Thread):
            threads.append((observer, None))
        try:
            emitters = list(getattr(observer, "emitters", ()) or ())
        except TypeError:  # a stub or mock observer — nothing to inspect
            return threads
        for emitter in emitters:
            root = getattr(getattr(emitter, "watch", None), "path", None)
            root = root if isinstance(root, str) else None
            if isinstance(emitter, threading.Thread):
                threads.append((emitter, root))
            try:
                members = list(vars(emitter).values())
            except TypeError:
                continue
            threads.extend(
                (member, root)
                for member in members
                if isinstance(member, threading.Thread) and member is not emitter
            )
        return threads

    def check_liveness(self) -> tuple[list[str], list[str]]:
        """Return ``(dead_thread_names, repaired_roots)``.

        A thread that stopped is only a death if the watch it belonged to is
        still the live watch for a directory that is still the same directory.
        Three things are deliberately not deaths:

        * a thread not yet started — an emitter caught between construction
          and start is not a corpse;
        * a thread whose watch we have already released, or whose root is gone.
          Both backends stop an emitter when its own root disappears, so a
          plain ``rm -rf lib/`` would otherwise exit the watcher, and the
          daemon would restart it every 30s forever;
        * a thread whose root has been replaced since we scheduled it.
          ``rm -rf src && mkdir src`` inside one tick leaves the name in place
          but kills the watch, and calling that a death both exits the process
          and loses the recreated directory's contents.

        The remaining case — the watch is current, the directory is the same
        one, and its thread died anyway — is repaired once per root by
        rescheduling it, so an inode the filesystem handed straight back does
        not cost a restart.  A second death of the same root is reported, and
        the caller exits: that is #811's crash, and it must stay loud.
        """
        dead: list[str] = []
        repaired: list[str] = []
        still_present: dict[int, threading.Thread] = {}
        for thread, root in self._watchdog_threads():
            key = id(thread)
            if thread.is_alive():
                still_present[key] = thread
                continue
            # Thread.ident survives termination, so a thread that started
            # and died before our first tick still counts as a death (#891).
            if key not in self._live_threads and thread.ident is None:
                continue
            if root is None:
                dead.append(thread.name)
                continue
            entry = self._watches.get(root)
            if entry is None:
                logger.debug("Watch on %s was already released; not a death", root)
                continue
            if entry.identity != _watch_identity(root):
                logger.info(
                    "Watch root %s is gone or replaced; not a death — sync_watches "
                    "releases the stale watch and adopts the replacement",
                    root,
                )
                continue
            if root in self._repaired_roots:
                dead.append(thread.name)
                continue
            logger.warning(
                "Watch on %s stopped while the directory is still there; "
                "rescheduling it once before giving up",
                root,
            )
            recursive = root not in self._shallow
            self._release_directory(root)  # also clears the repair mark
            self._schedule(Path(root), recursive=recursive)
            if root not in self._watches:
                # Rescheduling failed — ENOSPC from inotify is the very trigger
                # behind #811 — so the directory is now unwatched.  That is a
                # loss of coverage, and the one thing it must not do is pass
                # quietly as a repair.
                logger.error("Could not reschedule the watch on %s", root)
                dead.append(thread.name)
                continue
            self._repaired_roots.add(root)
            repaired.append(root)
        self._live_threads = still_present
        return dead, repaired

    # -- health reporting ------------------------------------------------

    def report_health(
        self,
        *,
        observer_alive: bool,
        last_event_at: float | None = None,
        events_seen: int = 0,
        dead_threads: tuple[str, ...] = (),
        phase: str = "watching",
        force: bool = False,
    ) -> None:
        """Publish watcher health, rate-limited to one write per interval."""
        if self._health_path is None:
            return
        now = time.time()
        state = (observer_alive, self.degraded, tuple(dead_threads))
        if (
            not force
            and state == self._last_health_state
            and now - self._last_health_write < _WATCH_HEALTH_INTERVAL
        ):
            return
        payload = {
            "repo": str(self._repo_root),
            "pid": os.getpid(),
            "started_at": self._started_at,
            "updated_at": now,
            "observer_alive": observer_alive,
            "last_event_at": last_event_at,
            "events_seen": events_seen,
            "watched_paths": len(self._watches),
            "dead_threads": list(dead_threads),
            "degraded": self.degraded,
            "failed_paths": self.unwatched_paths,
            "phase": phase,
        }
        try:
            self._health_path.parent.mkdir(parents=True, exist_ok=True)
            # Unique per writer, not per process: two supervisors in one
            # process would otherwise race on the same temp file and hand a
            # reader a torn document.
            temporary = self._health_path.with_name(f"{self._health_path.name}.{self._token}.tmp")
            temporary.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(temporary, self._health_path)
        except OSError as exc:
            logger.debug("Could not write watcher health to %s: %s", self._health_path, exc)
            return
        self._last_health_write = now
        self._last_health_state = state

    def clear_health(self) -> None:
        """Remove the health file on a clean shutdown."""
        if self._health_path is None:
            return
        try:
            self._health_path.unlink(missing_ok=True)
        except OSError:  # pragma: no cover - best-effort cleanup
            pass


def _is_csharp_project(relative_path: str) -> bool:
    """A ``.csproj`` decides C# project ownership, so it rebinds calls (#964)."""
    return relative_path.lower().endswith(".csproj")


def _event_only_touches(event: Any, target: Path) -> bool:
    """True when every path *event* names is *target*, however it is spelled."""
    paths = [
        os.fsdecode(path)
        for path in (event.src_path, getattr(event, "dest_path", ""))
        if path
    ]
    if not paths or any(os.path.basename(path) != target.name for path in paths):
        return False
    wanted = os.path.normcase(os.path.realpath(target))
    return all(os.path.normcase(os.path.realpath(path)) == wanted for path in paths)


def _holds_symlink(directory: Path, relative: str, ignore_patterns: list[str]) -> bool:
    """Return whether a symlink that is not ignored sits below *directory*."""
    for current, dirnames, filenames in os.walk(directory):
        current_rel = Path(relative, os.path.relpath(current, directory)).as_posix()
        kept = []
        for name in [*dirnames, *filenames]:
            entry_rel = f"{current_rel}/{name}"
            if _should_ignore(entry_rel, ignore_patterns):
                continue
            if os.path.islink(os.path.join(current, name)):
                return True
            if name in dirnames:
                kept.append(name)
        dirnames[:] = kept
    return False


def _create_watch_handler(
    repo_root: Path,
    store: GraphStore,
    on_files_updated: Optional[Callable],
    on_directory_changed: Optional[Callable[[], None]] = None,
    follow_symlinks: bool | None = None,
):
    """Create the debounced watchdog handler for one repository."""
    from watchdog.events import FileSystemEvent, FileSystemEventHandler

    ignore_patterns = _load_ignore_patterns(repo_root)
    parser = _get_code_parser_cls()(repo_root)
    lexical_root = Path(os.path.abspath(repo_root))
    resolved_root = lexical_root.resolve()
    manifest_names = set().union(*NESTED_OUTPUT_DIR_MARKERS.values())
    follow = follow_symlinks_enabled(follow_symlinks)

    class WatchBatchProcessor:
        def __init__(self) -> None:
            # Followed symlinked folders, known before any of them can go:
            # once a link is deleted nothing on disk says it was one.
            self.followed_links: set[str] = set()
            # Followed folders outside the repository. The OS reports their
            # changes under their real paths, so the supervisor watches them
            # on top of the repository.
            self.outside_roots: set[str] = set()
            # Followed folders inside the repository, by their own path.
            self.inside_roots: set[str] = set()
            if follow:
                self._remember_followed()
            self.failure: BaseException | None = None
            self.last_event_at: float | None = None
            self.events_seen: int = 0
            # Every graph write this watcher makes holds this lock: event
            # batches here, and startup reconciliation and post-processing in
            # watch().  The store's one connection cannot take two writers.
            self.lock = threading.Lock()
            # The same again across processes, taken per batch: a watcher lives
            # for days, and holding this throughout would stop every build.
            self.write_lock = WriteLock(store.db_path)

        def _relative_path(self, path: str, *, apply_ignores: bool = True) -> str | None:
            candidate = Path(os.path.abspath(path))
            try:
                relative = candidate.relative_to(lexical_root)
            except ValueError:
                return None
            try:
                existing = candidate
                while not existing.exists() and existing != lexical_root:
                    existing = existing.parent
                existing.resolve().relative_to(resolved_root)
                if any(
                    component.is_symlink()
                    for component in [
                        lexical_root / Path(*relative.parts[:index])
                        for index in range(1, len(relative.parts) + 1)
                    ]
                ):
                    return None
            except ValueError:
                return None
            except OSError as exc:
                # A path the OS cannot stat — a component past NAME_MAX, a
                # broken mount — is nothing the graph can hold. Drop the event
                # the way an ignored one is dropped instead of letting the error
                # reach process() and end the watch loop (#897).
                logger.debug("Skipping unstattable watch path %s: %s", path[:120], exc)
                return None
            if apply_ignores and _should_ignore(str(relative), ignore_patterns):
                return None
            return str(relative)

        def _refresh_ignore_patterns(
            self, events: list[FileSystemEvent],
        ) -> tuple[int, set[str]]:
            nonlocal ignore_patterns
            # Only metadata/topology changes invalidate the bounded module scan.
            # The normal source-edit path reads the explicit rules and uses cache.
            invalidate = False
            for event in events:
                for path in (event.src_path, getattr(event, "dest_path", "")):
                    if not path:
                        continue
                    relative = self._relative_path(os.fsdecode(path), apply_ignores=False)
                    if relative is None:
                        continue
                    # An inferred future output directory can instead become a
                    # regular source file. Recheck only that exact reserved path;
                    # explicit exclusions still apply when the rules reload.
                    output_became_file = (
                        not event.is_directory
                        and event.event_type in {"created", "moved"}
                        and Path(relative).name in NESTED_OUTPUT_DIR_MARKERS
                        and f"/{Path(relative).as_posix()}/**" in ignore_patterns
                        and (repo_root / relative).is_file()
                    )
                    if output_became_file or relative == ".code-review-graphignore" or (
                        not _should_ignore(relative, ignore_patterns)
                        and (
                            (
                                event.is_directory
                                and event.event_type in {"created", "deleted", "moved"}
                            )
                            or Path(relative).name in manifest_names
                            or Path(relative).name.endswith(".gemspec")
                        )
                    ):
                        invalidate = True
            if invalidate:
                clear_nested_ignore_cache(repo_root)
            refreshed = _load_ignore_patterns(repo_root)
            if set(refreshed) == set(ignore_patterns):
                return 0, set()
            previous = ignore_patterns
            ignore_patterns = refreshed
            _assert_graph_matches_root(repo_root, store)
            newly_included = set()
            if set(previous) - set(refreshed):
                # Relaxed exclusions need an inventory, even without source events.
                # Only previously excluded files join this batch's update inputs.
                newly_included = {
                    path for path in collect_all_files(repo_root, follow_symlinks=follow)
                    if _should_ignore(path, previous)
                    and self._relative_path(str(repo_root / path)) is not None
                }
            # Purge by stored path only: no repository inventory, stats or reads.
            ignored_files = []
            for stored_path in store.get_all_files():
                try:
                    stored_relative = PurePosixPath(normalize_file_path(stored_path)).relative_to(
                        PurePosixPath(normalize_file_path(repo_root))
                    )
                except ValueError:
                    continue
                if _should_ignore(stored_relative.as_posix(), ignore_patterns):
                    ignored_files.append(stored_path)
            removed = (
                store.remove_files_permanently(ignored_files, stored_paths=True)
                if ignored_files else 0
            )
            return removed, newly_included

        def _stored_descendants(self, relative_directory: str) -> set[str]:
            # Stored file paths use POSIX separators (#774).
            directory = normalize_file_path(repo_root / relative_directory) + "/"
            return {
                str(Path(file_path).relative_to(repo_root))
                for file_path in store.get_all_files()
                if file_path.startswith(directory)
            }

        def _parseable_file(self, relative_path: str) -> bool:
            absolute_path = repo_root / relative_path
            resolved_path = absolute_path.resolve()
            try:
                resolved_path.relative_to(resolved_root)
            except ValueError:
                return False
            return (
                absolute_path.is_file()
                and not absolute_path.is_symlink()
                and parser.detect_language(absolute_path) is not None
                and not _is_binary(absolute_path)
            )

        def _parseable_descendants(self, relative_directory: str) -> set[str]:
            directory = repo_root / relative_directory
            if not directory.is_dir() or directory.is_symlink():
                return set()
            return {
                str(path.relative_to(repo_root))
                for path in directory.rglob("*")
                if self._parseable_file(str(path.relative_to(repo_root)))
                and not _should_ignore(str(path.relative_to(repo_root)), ignore_patterns)
            }

        def _event_paths(self, event: FileSystemEvent) -> set[str]:
            paths: set[str] = set()
            source = self._relative_path(os.fsdecode(event.src_path))
            destination_path = getattr(event, "dest_path", "")
            destination = (
                self._relative_path(os.fsdecode(destination_path))
                if destination_path
                else None
            )
            if event.is_directory:
                if source is not None and event.event_type in {"deleted", "moved"}:
                    paths.update(self._stored_descendants(source))
                if destination is not None:
                    paths.update(self._parseable_descendants(destination))
                elif source is not None and event.event_type == "created":
                    paths.update(self._parseable_descendants(source))
            else:
                if source is not None and event.event_type in {"deleted", "moved"}:
                    paths.add(source)
                elif source is not None and (
                    self._parseable_file(source) or _is_csharp_project(source)
                ):
                    paths.add(source)
                if destination is not None and (
                    self._parseable_file(destination) or _is_csharp_project(destination)
                ):
                    paths.add(destination)
            return paths

        def _remember_followed(self) -> None:
            tree = _followed_tree(repo_root, ignore_patterns)
            self.followed_links = set(tree.links)
            self.outside_roots = _outermost(tree.outside)
            self.inside_roots = _outermost(tree.inside)

        def _touches_followed(self, events: list[FileSystemEvent]) -> tuple[bool, bool]:
            """Whether a batch changes a symlinked folder, and whether it
            changes a file in a followed folder outside the repository or
            adds or removes one in a followed folder inside it."""
            links_changed = False
            contents_changed = False
            for event in events:
                for raw in (event.src_path, getattr(event, "dest_path", "")):
                    if not raw:
                        continue
                    candidate = Path(os.path.abspath(os.fsdecode(raw)))
                    try:
                        relative = candidate.relative_to(lexical_root).as_posix()
                    except ValueError:
                        spelled = normalize_file_path(candidate)
                        if any(
                            spelled == root or spelled.startswith(root.rstrip("/") + "/")
                            for root in self.outside_roots
                        ):
                            contents_changed = True
                            if os.path.islink(candidate):
                                links_changed = True
                        continue
                    if relative == "." or _should_ignore(relative, ignore_patterns):
                        continue
                    if os.path.islink(candidate):
                        links_changed = True
                        continue
                    if event.event_type in {"created", "deleted", "moved"} and any(
                        relative == root or relative.startswith(root + "/")
                        for root in self.inside_roots
                    ):
                        # The file is in the graph only through the link, so
                        # the record must hold it for it to go with the link.
                        contents_changed = True
                    prefix = relative + "/"
                    if any(
                        link == relative or link.startswith(prefix)
                        for link in self.followed_links
                    ) or (
                        event.is_directory
                        and _holds_symlink(candidate, relative, ignore_patterns)
                    ):
                        links_changed = True
            return links_changed, contents_changed

        def _reconcile_followed(self) -> int:
            # The files behind a link raise no events under the link's path,
            # so compare what the links reach now with the graph, the way an
            # update does: new files are added, gone ones dropped, and only
            # the followed files are read again. A link inside a followed
            # folder may have changed too, so the set of links is re-read.
            result = incremental_update(
                repo_root, store, changed_files=[], reconcile_stale=False,
                follow_symlinks=True, reconcile_followed=True,
            )
            _raise_watch_update_errors(result, "symlinked folder reconciliation")
            self._remember_followed()
            return int(result["files_updated"])

        def process(self, events: list[FileSystemEvent]) -> None:
            with self.lock:
                if not self.write_lock.acquire():
                    # Another process is writing this graph. Never wait for it
                    # here: the debouncer calls this with its condition held,
                    # so waiting would stop the watcher from shutting down.
                    logger.debug(
                        "Watch batch for %s waits on the write lock (PID %s)",
                        repo_root, self.write_lock.holder_pid(),
                    )
                    debouncer.requeue(events)
                    return
                # Recorded before the work so a stalled watcher is distinguishable
                # from a watcher whose repository is simply quiet.
                self.last_event_at = time.time()
                self.events_seen += len(events)
                try:
                    patterns_before = ignore_patterns
                    files_updated, newly_included = self._refresh_ignore_patterns(events)
                    changed_files = sorted(
                        newly_included
                        | {path for event in events for path in self._event_paths(event)}
                    )
                    if changed_files:
                        result = incremental_update(
                            repo_root,
                            store,
                            changed_files=changed_files,
                            reconcile_stale=False,
                            follow_symlinks=follow,
                        )
                        _raise_watch_update_errors(result, "incremental update")
                        files_updated += result["files_updated"]
                    if follow:
                        links_changed, contents_changed = self._touches_followed(events)
                        links_changed = links_changed or ignore_patterns is not patterns_before
                        if links_changed or contents_changed:
                            files_updated += self._reconcile_followed()
                    if on_files_updated is not None and (
                        files_updated > 0
                        # A project file change parses nothing but can rebind
                        # C# calls in unchanged files; the binder marks flows.
                        or (changed_files and store.get_metadata("csharp_flows_dirty") == "1")
                    ):
                        postprocess_result = on_files_updated(store)
                        _raise_watch_postprocess_warnings(postprocess_result)
                except BaseException as exc:
                    self.failure = exc
                finally:
                    self.write_lock.release()

        def raise_if_failed(self) -> None:
            if self.failure is not None:
                raise RuntimeError("watch update failed") from self.failure

    processor = WatchBatchProcessor()
    debouncer = _WatchDebouncer(_DEBOUNCE_SECONDS, processor.process)
    write_lock_file = write_lock_path(store.db_path)

    class GraphUpdateHandler(FileSystemEventHandler):
        def dispatch(self, event: FileSystemEvent) -> None:
            if event.event_type not in {"created", "modified", "deleted", "moved"}:
                return
            if event.is_directory and event.event_type == "modified":
                return
            if _event_only_touches(event, write_lock_file):
                # Every batch rewrites the lock file when it takes the lock. A
                # watch on the whole repository sees that, and acting on it
                # would take the lock again, once a debounce, for ever.
                return
            if (
                event.is_directory
                and on_directory_changed is not None
                and _inside_lexical_root(event.src_path)
            ):
                # A followed folder outside the repository is not part of
                # the repository's watch plan.
                on_directory_changed()
            debouncer.handle_event(event)

        def start(self) -> None:
            debouncer.start()

        def stop(self) -> None:
            debouncer.stop()
            debouncer.join()

        def process(self, events: list[FileSystemEvent]) -> None:
            processor.process(events)

        def serialized(self) -> threading.Lock:
            """The lock event batches hold while they write to the graph."""
            return processor.lock

        def raise_if_failed(self) -> None:
            processor.raise_if_failed()

        @property
        def ignore_patterns(self) -> list[str]:
            # Lists are replaced, never mutated, by the batch processor. The
            # supervisor can therefore adopt one consistent snapshot per tick.
            return ignore_patterns

        @property
        def last_event_at(self) -> float | None:
            return processor.last_event_at

        @property
        def events_seen(self) -> int:
            return processor.events_seen

        @property
        def outside_roots(self) -> set[str]:
            """Followed folders outside the repository, to watch as well."""
            return processor.outside_roots

    def _inside_lexical_root(raw: Any) -> bool:
        try:
            Path(os.path.abspath(os.fsdecode(raw))).relative_to(lexical_root)
        except (TypeError, ValueError):
            return False
        return True

    return GraphUpdateHandler()


def _sync_watch_tree(supervisor: _WatchSupervisor, handler: Any) -> None:
    """Reconcile watches, then bring the graph in line with what changed.

    A directory adopted this tick may already hold files, and one that
    vanished may still have nodes in the graph — on macOS neither produces a
    single event, so the sync has to do the bookkeeping itself.  The work goes
    through the debouncer, exactly as a real event would, so indexing a large
    new directory never blocks the loop that publishes the heartbeat.
    """
    from watchdog.events import DirCreatedEvent, DirDeletedEvent

    adopted, vanished = supervisor.sync_watches(ignore_patterns=handler.ignore_patterns)
    outside_roots = getattr(handler, "outside_roots", None)
    if isinstance(outside_roots, (set, frozenset)):
        supervisor.sync_extra_roots(set(outside_roots))
    for path in [*adopted, *supervisor.take_refused_to_index()]:
        handler.dispatch(DirCreatedEvent(path))
    for path in vanished:
        handler.dispatch(DirDeletedEvent(path))


def _wait_for_watch_write_lock(
    lock: WriteLock,
    supervisor: _WatchSupervisor,
    stop_event: threading.Event | None,
) -> bool:
    """Take the write lock for startup, waiting out whoever holds it.

    A watcher started during a build has work to do once the build ends, so it
    waits rather than stands down, and the daemon does not see it die. It polls:
    a blocking lock could not notice *stop_event* and would hold up an MCP
    server's shutdown, and the heartbeat has to keep going or a healthy watcher
    reads as stalled. Returns False if told to stop first.
    """
    while not lock.acquire():
        supervisor.report_health(observer_alive=True, phase="initial-build")
        if stop_event is None:
            time.sleep(_WATCH_LOCK_POLL_SECONDS)
        elif stop_event.wait(_WATCH_LOCK_POLL_SECONDS):
            return False
    return True


def _install_sigterm_interrupt() -> Callable[[], None]:
    """Make SIGTERM unwind like Ctrl+C, and return an undo callable.

    ``crg-daemon stop`` terminates its children, so without this the watcher
    dies at 143 and leaves its health file behind, which then reads as a
    stalled watcher forever.  Only the main thread may install handlers.
    """
    def _raise_interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    try:
        previous = signal.signal(signal.SIGTERM, _raise_interrupt)
    except (ValueError, OSError, AttributeError):  # not the main thread, or no SIGTERM
        return lambda: None

    def _restore() -> None:
        try:
            signal.signal(signal.SIGTERM, previous)
        except (ValueError, OSError):  # pragma: no cover - shutdown race
            pass

    return _restore


def watch(
    repo_root: Path,
    store: GraphStore,
    on_files_updated: Optional[Callable] = None,
    stop_event: threading.Event | None = None,
    follow_symlinks: bool | None = None,
) -> None:
    """Watch for file changes and auto-update the graph.

    Uses a one-second debounce to batch rapid-fire saves into a single update.

    Ignored trees are never handed to the OS watcher, and every tick checks
    that watchdog's own threads are still running: a dead one raises, so the
    process exits non-zero and the daemon restarts it instead of the graph
    going quietly stale.  See: #811.

    Args:
        repo_root: Repository root to watch.
        store: Graph database to update.
        on_files_updated: Optional callback invoked after each debounced
            batch of file updates completes.  Receives the store as its
            only argument.  Used by the CLI and MCP auto-watch to run post-processing
            (FTS, flows, communities) after watch updates.
        stop_event: Optional event that ends the loop cleanly, for callers
            that run ``watch`` on a thread they need to shut down.
        follow_symlinks: Follow symlinked folders inside the repository, as
            :func:`full_build` does. When *None*, falls back to the
            ``CRG_FOLLOW_SYMLINKS`` env var. Default: off.

    Raises:
        RuntimeError: if a watch update fails, or if the filesystem observer
            stops running.
    """
    from watchdog.events import DirCreatedEvent, DirDeletedEvent
    from watchdog.observers import Observer

    # One boundary, once: ``--repo .`` reaches here relative, and every path
    # comparison below — stored file paths, watch keys, event paths — assumes
    # they are all spelled the same way.
    repo_root = _canonical_repo_root(repo_root)
    # Refuse a graph built for another root before anything can queue a write
    # to it.  Startup reconciliation checks this too, but only once the
    # observer below is running: a batch captured meanwhile waits on the
    # processing lock, and batches skip the check (reconcile_stale=False), so
    # it would write to the refused graph as soon as startup let go.
    _assert_graph_matches_root(repo_root, store)
    supervisor = _WatchSupervisor(
        None,
        repo_root,
        _load_ignore_patterns(repo_root),
        health_path=_watch_health_path(repo_root),
    )
    # The first build of a large repository takes minutes.  Without a
    # heartbeat up front, ``crg-daemon status`` calls that healthy watcher
    # stalled for the whole build.
    supervisor.report_health(observer_alive=True, phase="initial-build", force=True)

    observer = Observer()
    supervisor.attach(observer)
    handler = _create_watch_handler(
        repo_root, store, on_files_updated, supervisor.request_replan,
        follow_symlinks=follow_symlinks,
    )
    supervisor.schedule_initial(handler)
    outside_roots = getattr(handler, "outside_roots", None)
    if isinstance(outside_roots, (set, frozenset)) and outside_roots:
        supervisor.sync_extra_roots(set(outside_roots))
    handler.start()
    observer_started = False
    try:
        # The observer starts before reconciliation reads anything, so a file
        # saved during startup — post-processing a large graph takes seconds —
        # is either read by reconciliation or captured as an event.  The batch
        # lock is taken first: captured events wait in the debouncer and are
        # written to the graph only after startup, never alongside it.  Nothing
        # here may dispatch to the handler while holding the lock: the
        # debouncer holds its own lock while it waits for this one.
        with handler.serialized():
            observer.start()
            observer_started = True
            write_lock = WriteLock(store.db_path)
            if _wait_for_watch_write_lock(write_lock, supervisor, stop_event):
                try:
                    initial = incremental_update(
                        repo_root, store, changed_files=[], follow_symlinks=follow_symlinks,
                    )
                    _raise_watch_update_errors(initial, "initial watch reconciliation")
                    if initial["files_updated"] > 0 and on_files_updated is not None:
                        postprocess_result = on_files_updated(store)
                        _raise_watch_postprocess_warnings(postprocess_result)
                finally:
                    write_lock.release()
    except BaseException:
        # Outside the lock, so a batch already waiting can finish; stopping the
        # debouncer joins it, and no writer outlives this call.
        _run_time_boxed(observer.stop, "observer stop")
        if observer_started:
            observer.join(timeout=_WATCH_STOP_TIMEOUT)
        handler.stop()
        raise
    supervisor.report_health(observer_alive=True, force=True)

    logger.info("Watching %s for changes... (Ctrl+C to stop)", repo_root)
    restore_sigterm = _install_sigterm_interrupt()
    try:
        import time as _time

        while True:
            if stop_event is not None:
                if stop_event.wait(_WATCH_TICK_SECONDS):
                    break
            else:
                _time.sleep(_WATCH_TICK_SECONDS)
            handler.raise_if_failed()
            _sync_watch_tree(supervisor, handler)
            if not supervisor.watched_paths:
                # Nothing is being watched at all: every schedule was refused,
                # or every watched directory went away. Either way the process
                # would otherwise sit here forever reporting perfect health
                # while the graph silently froze. Try to recover once, then
                # exit loudly so the daemon restarts it.
                if not supervisor.rewatch_all():
                    supervisor.report_health(
                        observer_alive=False,
                        last_event_at=handler.last_event_at,
                        events_seen=handler.events_seen,
                        dead_threads=("no filesystem watches",),
                        force=True,
                    )
                    logger.error(
                        "No filesystem watches could be established on %s (the OS "
                        "watch limit is the usual cause); this watcher is exiting "
                        "rather than reporting health while watching nothing. "
                        "Raise the limit (Linux: fs.inotify.max_user_watches) or "
                        "CRG_MAX_WATCH_SCHEDULES, then restart it.",
                        repo_root,
                    )
                    raise RuntimeError(
                        f"watch observer has no watches on {repo_root}: the OS "
                        "refused every watch (watch limit exhausted)"
                    )
            dead, repaired = supervisor.check_liveness()
            for path in repaired:
                # A rescheduled watch missed whatever happened while it was
                # down, so re-read the directory rather than trust the gap.
                # Both halves are needed: the deletion contributes the stored
                # descendants, without which a file removed during the outage
                # keeps its rows, and the creation contributes what is on disk
                # now.  Watch batches run with reconcile_stale=False, so
                # nothing else would ever catch the stale side.
                handler.dispatch(DirDeletedEvent(path))
                handler.dispatch(DirCreatedEvent(path))
            if dead:
                names = ", ".join(dead)
                supervisor.report_health(
                    observer_alive=False,
                    last_event_at=handler.last_event_at,
                    events_seen=handler.events_seen,
                    dead_threads=tuple(dead),
                    force=True,
                )
                logger.error(
                    "Filesystem watcher thread(s) died (%s); %s would stop updating "
                    "silently, so this watcher is exiting for the daemon to restart it",
                    names,
                    repo_root,
                )
                raise RuntimeError(f"watch observer stopped: dead thread(s) {names}")
            supervisor.report_health(
                observer_alive=True,
                last_event_at=handler.last_event_at,
                events_seen=handler.events_seen,
            )
        supervisor.clear_health()
    except KeyboardInterrupt:
        supervisor.clear_health()
        _run_time_boxed(observer.stop, "observer stop")
    finally:
        restore_sigterm()
        _run_time_boxed(observer.stop, "observer stop")
        observer.join(timeout=_WATCH_STOP_TIMEOUT)
        handler.stop()
    logger.info("Watch stopped.")


def start_watch_thread(
    repo_root: Path,
    store: GraphStore,
    daemon: bool = True,
    *,
    on_files_updated: Optional[Callable] = None,
    stop_event: threading.Event | None = None,
) -> threading.Thread | None:
    """Start watch mode in a background thread.

    ``on_files_updated`` is forwarded to ``watch`` for post-processing
    after changed batches, including startup reconciliation.

    Returns the started thread, or None if watchdog is unavailable. Set
    *stop_event* and join the returned thread before closing its store.
    """
    try:
        import watchdog  # noqa: F401
    except ImportError:
        logger.warning("watchdog not installed; auto-watch disabled")
        return None

    def _run() -> None:
        # A thread cannot take the process down, so the one thing it must not
        # do is die quietly: the server would keep serving a frozen graph.
        try:
            if stop_event is None:
                watch(repo_root, store, on_files_updated=on_files_updated)
            else:
                watch(
                    repo_root, store,
                    on_files_updated=on_files_updated, stop_event=stop_event,
                )
        except RuntimeError as exc:
            logger.error("Auto-watch for %s stopped: %s", repo_root, exc)

    thread = threading.Thread(
        target=_run,
        daemon=daemon,
        name="crg-watch",
    )
    thread.start()
    logger.info("Auto-watch started for %s", repo_root)
    return thread

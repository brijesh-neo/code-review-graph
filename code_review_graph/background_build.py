"""``build`` that returns once every file is stored, under the fast engine.

On a large repository post-processing (resolvers, flows, communities, search
index) takes as long as parsing and storing. A ``build`` typed in a terminal
under ``CRG_FAST_ENGINE`` therefore runs in a detached child: the terminal
gets the build's counts as soon as the files are stored, and the child goes
on to post-process under the same write lock, in the same process, so nothing
it holds in memory (the deferred indexes, the first-build journal) has to be
handed over. Until it finishes the graph's build state reads
``postprocess_pending``, and a later ``build`` or ``update`` waits for or
skips past it like any other writer.

Scripts, hooks and tests do not get this: their standard output is not a
terminal, and they expect a finished graph when the command returns. Neither
does ``--foreground``.
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404
import sys
from pathlib import Path
from typing import Any

#: Set in the child: where its output goes once the parent has returned.
CHILD_LOG_ENV = "CRG_BACKGROUND_BUILD_LOG"
#: Starts the one line the child writes to the parent when the files are stored.
_STORED_MARKER = "\x00crg-stored "
#: Summary fields the parent needs to report the build.
_REPORTED = ("files_parsed", "total_nodes", "total_edges", "errors")
LOG_NAME = "background-build.log"


def wanted(foreground: bool, postprocess: str) -> bool:
    """Whether this ``build`` should return before post-processing."""
    if foreground or postprocess == "none" or os.environ.get(CHILD_LOG_ENV):
        return False
    from .parser import fast_engine_enabled

    try:
        interactive = sys.stdout.isatty()
    except (AttributeError, ValueError):
        interactive = False
    return interactive and fast_engine_enabled()


def run_child(argv: list[str], log_path: Path) -> tuple[dict[str, Any], int]:
    """Start the build in a detached child and wait until its files are stored.

    Returns the stored summary and the child's pid. When the child finishes
    without storing (the lock was taken, an error), its output has already
    been relayed and this process exits with the child's code.
    """
    env = {**os.environ, CHILD_LOG_ENV: str(log_path)}
    proc = subprocess.Popen(  # nosec B603
        [sys.executable, "-m", "code_review_graph", *argv],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        env=env,
        start_new_session=True,
        text=True,
    )
    if proc.stdout is None:  # pragma: no cover - PIPE always gives one
        raise RuntimeError("background build has no output pipe")
    try:
        for line in proc.stdout:
            if line.startswith(_STORED_MARKER):
                return json.loads(line[len(_STORED_MARKER):]), proc.pid
            sys.stdout.write(line)
            sys.stdout.flush()
        sys.exit(proc.wait())
    except KeyboardInterrupt:
        # Before the files are stored the child is this command's work.
        proc.terminate()
        raise


def stored_reporter() -> Any:
    """In the child: the ``on_stored`` callback that hands back to the parent."""
    log_path = os.environ.get(CHILD_LOG_ENV)
    if not log_path:
        return None

    def report(result: dict[str, Any]) -> None:
        summary = {key: result.get(key) for key in _REPORTED}
        sys.stdout.write(_STORED_MARKER + json.dumps(summary, default=str) + "\n")
        sys.stdout.flush()
        sys.stderr.flush()
        # The parent stops reading now; everything after goes to the log.
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)

    return report

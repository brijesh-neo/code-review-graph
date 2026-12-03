"""Mermaid (.mmd) diagrams drawn from the stored graph, with no AI involved.

Every diagram reads data the build already stored (nodes, edges, flows) plus,
for "changes", the Git diff against a base. Nothing is written to the graph.

* services: one box per service (a source folder) with the calls and
  imports between services.
* users: entry points grouped by the service that holds them, and the
  services their execution flows reach.
* changes: per service, how many functions and classes the change adds,
  changes and removes, with the names listed and the services that call
  into changed code.
* flow: one stored execution flow as a flow chart, grouped by service.

A service is the folder of a file, up to "depth" segments, with generic
container folders (src, lib, packages, ...) left out, so
src/services/payments/api.ts belongs to "payments" and
code_review_graph/tools/build.py to "code_review_graph/tools".
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess  # nosec B404
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

from .graph import GraphNode, GraphStore, _sanitize_name
from .parser import is_test_file

logger = logging.getLogger(__name__)

KINDS = ("services", "users", "changes", "flow")

#: Folders that hold code without naming what it does.
CONTAINER_DIRS = frozenset({
    "src", "lib", "libs", "app", "apps", "packages", "services", "service",
    "modules", "features", "source", "pkg", "internal", "cmd", "main",
    "java", "kotlin", "python", "js", "ts",
})

_CODE_KINDS = ("Function", "Class", "Test")
_SAFE_GIT_REF = re.compile(r"^[A-Za-z0-9_.~^/@{}\-]+$")
_GIT_TIMEOUT = 30


def _label(text: str) -> str:
    """Text safe inside a quoted Mermaid label."""
    text = _sanitize_name(str(text)).replace("\n", " ")
    for raw, entity in (("&", "#amp;"), ('"', "#quot;"), ("<", "#lt;"), (">", "#gt;"),
                        ("|", "#124;"), ("\x60", "#96;")):
        text = text.replace(raw, entity)
    return text


def _rel(path: str, root: str) -> str:
    """Project-relative POSIX path for a stored file path."""
    p = path.replace("\\", "/")
    if p.startswith("./"):
        return p[2:]
    if os.path.isabs(path):
        try:
            return os.path.relpath(path, root).replace("\\", "/")
        except ValueError:  # another drive on Windows
            return p
    return p


def service_of(rel_path: str, depth: int = 2) -> str:
    """The service a project-relative file belongs to."""
    parts = [s for s in rel_path.split("/")[:-1] if s and s != "."]
    named = [s for s in parts if s.lower() not in CONTAINER_DIRS]
    if named:
        return "/".join(named[:depth])
    return parts[0] if parts else "(root)"


class _Services:
    """Maps stored file paths to services, skipping test files."""

    def __init__(self, root: str, depth: int, include_tests: bool) -> None:
        self.root = root
        self.depth = depth
        self.include_tests = include_tests
        self._cache: dict[str, Optional[str]] = {}

    def of(self, file_path: str) -> Optional[str]:
        if file_path in self._cache:
            return self._cache[file_path]
        rel = _rel(file_path, self.root)
        svc: Optional[str]
        if not self.include_tests and is_test_file(rel, None):
            svc = None
        else:
            svc = service_of(rel, self.depth)
        self._cache[file_path] = svc
        return svc


class _Ids:
    """Stable Mermaid node ids for arbitrary keys."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self._ids: dict[str, str] = {}

    def __call__(self, key: str) -> str:
        if key not in self._ids:
            self._ids[key] = f"{self.prefix}{len(self._ids) + 1}"
        return self._ids[key]


def _root(store: GraphStore, repo_root: Optional[Path]) -> str:
    if repo_root is not None:
        return str(repo_root)
    return store.get_repo_root() or os.getcwd()


def _service_sizes(store: GraphStore, svcs: _Services) -> Counter:
    sizes: Counter = Counter()
    rows = store._conn.execute(
        "SELECT file_path, COUNT(*) FROM nodes WHERE kind IN ('Function', 'Class') "
        "AND is_test = 0 GROUP BY file_path"
    ).fetchall()
    for file_path, count in rows:
        svc = svcs.of(file_path)
        if svc is not None:
            sizes[svc] += count
    return sizes


def _service_links(store: GraphStore, svcs: _Services) -> dict[tuple[str, str], Counter]:
    """Calls and imports between services: (from, to) -> {kind: count}."""
    links: dict[tuple[str, str], Counter] = defaultdict(Counter)
    rows = store._conn.execute(
        "SELECT e.kind, s.file_path, t.file_path, COUNT(*) FROM edges e "
        "JOIN nodes s ON s.qualified_name = e.source_qualified "
        "JOIN nodes t ON t.qualified_name = e.target_qualified "
        "WHERE e.kind IN ('CALLS', 'IMPORTS_FROM') "
        "GROUP BY e.kind, s.file_path, t.file_path"
    ).fetchall()
    for kind, src_file, dst_file, count in rows:
        a, b = svcs.of(src_file), svcs.of(dst_file)
        if a is None or b is None or a == b:
            continue
        links[(a, b)][kind] += count
    return links


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _link_text(counts: Counter) -> str:
    parts = []
    if counts.get("CALLS"):
        parts.append(_count(counts["CALLS"], "call"))
    if counts.get("IMPORTS_FROM"):
        parts.append(_count(counts["IMPORTS_FROM"], "import"))
    return ", ".join(parts)


def services_diagram(
    store: GraphStore,
    repo_root: Optional[Path] = None,
    *,
    depth: int = 2,
    max_services: int = 30,
    max_links: int = 60,
    include_tests: bool = False,
) -> str:
    """Services and the calls and imports between them."""
    svcs = _Services(_root(store, repo_root), depth, include_tests)
    sizes = _service_sizes(store, svcs)
    links = _service_links(store, svcs)
    weight: Counter = Counter()
    for (a, b), counts in links.items():
        total = sum(counts.values())
        weight[a] += total
        weight[b] += total
    names = set(sizes) | set(weight)
    keep = sorted(names, key=lambda s: (-(sizes[s] + weight[s]), s))[:max_services]
    kept = set(keep)
    ids = _Ids("s")
    lines = ["flowchart LR"]
    for svc in sorted(keep):
        lines.append(f'  {ids(svc)}["{_label(svc)}<br/>{sizes[svc]} functions and classes"]')
    shown = sorted(
        ((a, b, c) for (a, b), c in links.items() if a in kept and b in kept),
        key=lambda x: (-sum(x[2].values()), x[0], x[1]),
    )[:max_links]
    for a, b, counts in sorted(shown, key=lambda x: (x[0], x[1])):
        lines.append(f'  {ids(a)} -->|"{_link_text(counts)}"| {ids(b)}')
    hidden = len(names) - len(keep)
    if hidden > 0:
        lines.append(f'  more["{hidden} smaller services not shown"]')
    return "\n".join(lines) + "\n"


def _flow_services(store: GraphStore, svcs: _Services) -> dict[int, set[str]]:
    reached: dict[int, set[str]] = defaultdict(set)
    rows = store._conn.execute(
        "SELECT fm.flow_id, n.file_path FROM flow_memberships fm "
        "JOIN nodes n ON n.id = fm.node_id"
    ).fetchall()
    for flow_id, file_path in rows:
        svc = svcs.of(file_path)
        if svc is not None:
            reached[flow_id].add(svc)
    return reached


def users_diagram(
    store: GraphStore,
    repo_root: Optional[Path] = None,
    *,
    depth: int = 2,
    max_services: int = 30,
    include_tests: bool = False,
) -> str:
    """Entry points by service, and the services their flows reach."""
    svcs = _Services(_root(store, repo_root), depth, include_tests)
    rows = store._conn.execute(
        "SELECT f.id, n.file_path FROM flows f JOIN nodes n ON n.id = f.entry_point_id"
    ).fetchall()
    reached = _flow_services(store, svcs)
    entries: Counter = Counter()
    targets: dict[tuple[str, str], int] = defaultdict(int)
    for flow_id, file_path in rows:
        origin = svcs.of(file_path)
        if origin is None:
            continue
        entries[origin] += 1
        for svc in reached.get(flow_id, ()):
            if svc != origin:
                targets[(origin, svc)] += 1
    if not entries:
        return 'flowchart LR\n  none["No execution flows stored. Run code-review-graph build."]\n'
    ranked = sorted(entries.items(), key=lambda x: (-x[1], x[0]))[:max_services]
    keep = {s for s, _ in ranked}
    eid, sid = _Ids("u"), _Ids("s")
    lines = ["flowchart LR", '  subgraph users["Entry points"]']
    for svc in sorted(keep):
        lines.append(f'    {eid(svc)}(["{_label(svc)}<br/>{_count(entries[svc], "entry point")}"])')
    lines.append("  end")
    for svc in sorted({b for (a, b) in targets if a in keep}):
        lines.append(f'  {sid(svc)}["{_label(svc)}"]')
    for (a, b), n in sorted(targets.items()):
        if a in keep:
            lines.append(f'  {eid(a)} -->|"{_count(n, "flow")}"| {sid(b)}')
    return "\n".join(lines) + "\n"


def _git_bytes(repo_root: str, *args: str) -> Optional[bytes]:
    try:
        result = subprocess.run(  # nosec B603 B607
            ["git", *args],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            cwd=repo_root,
            timeout=_GIT_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("git %s failed: %s", args[0], exc)
        return None
    if result.returncode != 0:
        return None
    return result.stdout


_Symbol = tuple[str, str, str, int, int]  # kind, parent, name, line_start, line_end


def _symbols(repo_root: str, rel: str, source: Optional[bytes]) -> list[_Symbol]:
    """The functions and classes in *source*, parsed as file *rel*.

    Both sides of a change go through the same parser, so a graph built by
    another engine, or left stale, cannot make a symbol look added or removed.
    """
    from .parser import CodeParser

    if source is None:
        return []  # the file does not exist on that side
    nodes, _ = CodeParser().parse_bytes(Path(repo_root) / rel, source)
    return [
        (n.kind, n.parent_name or "", n.name, n.line_start or 0, n.line_end or 0)
        for n in nodes
        if n.kind in _CODE_KINDS
    ]


def _working_bytes(repo_root: str, rel: str) -> Optional[bytes]:
    try:
        return (Path(repo_root) / rel).read_bytes()
    except OSError:
        return None  # deleted in the working tree


def _changed_ranges(repo_root: str, base: str) -> dict[str, list[tuple[int, int]]]:
    from .changes import _parse_unified_diff

    out = _git_bytes(repo_root, "diff", "--unified=0", base, "--")
    if out is None:
        return {}
    parsed = _parse_unified_diff(out.decode("utf-8", errors="replace"))
    return {_rel(path, repo_root): ranges for path, ranges in parsed.items()}


def _display(key: tuple[str, str, str]) -> str:
    return f"{key[1]}.{key[2]}" if key[1] else key[2]


_Item = tuple[str, str, tuple[str, str, str]]  # display name, file, (kind, parent, name)


def _summarize(
    repo_root: Path,
    changed_files: Iterable[str],
    base: str,
    *,
    depth: int,
    include_tests: bool,
) -> dict[str, dict[str, list[_Item]]]:
    if not _SAFE_GIT_REF.match(base):
        raise ValueError(f"invalid git ref: {base}")
    root = str(repo_root)
    svcs = _Services(root, depth, include_tests)
    ranges = _changed_ranges(root, base)
    summary: dict[str, dict[str, list[_Item]]] = {}
    for changed in sorted(set(changed_files)):
        rel = _rel(changed, root)
        svc = svcs.of(str(repo_root / rel))
        if svc is None:
            continue
        parts = summary.setdefault(svc, {"added": [], "changed": [], "removed": []})
        current = _symbols(root, rel, _working_bytes(root, rel))
        old = _symbols(root, rel, _git_bytes(root, "show", f"{base}:{rel}"))
        before = Counter(sym[:3] for sym in old)
        now = Counter(sym[:3] for sym in current)
        hunks = ranges.get(rel, [])
        for kind, parent, name, start, end in current:
            key = (kind, parent, name)
            if before[key] > 0:
                before[key] -= 1
                if any(a <= end and b >= start for a, b in hunks):
                    parts["changed"].append((_display(key), rel, key))
            else:
                parts["added"].append((_display(key), rel, key))
        for key, left in before.items():
            if left > 0 and now[key] == 0:
                parts["removed"].extend([(_display(key), rel, key)] * left)
    return {
        svc: {k: sorted(v) for k, v in parts.items()}
        for svc, parts in summary.items()
        if any(parts.values())
    }


def summarize_changes(
    repo_root: Path,
    changed_files: Iterable[str],
    base: str,
    *,
    depth: int = 2,
    include_tests: bool = False,
) -> dict[str, dict[str, list[str]]]:
    """Per service: the "added", "changed" and "removed" function and class names."""
    summary = _summarize(
        repo_root, changed_files, base, depth=depth, include_tests=include_tests,
    )
    return {
        svc: {k: [item[0] for item in v] for k, v in parts.items()}
        for svc, parts in summary.items()
    }


def _callers_of_changed(
    store: GraphStore, repo_root: Path, changed_files: list[str], svcs: _Services,
) -> Counter:
    callers: Counter = Counter()
    root = str(repo_root)
    for changed in changed_files:
        target = str(repo_root / _rel(changed, root))
        dst = svcs.of(target)
        if dst is None:
            continue
        rows = store._conn.execute(
            "SELECT s.file_path, COUNT(*) FROM nodes t "
            "JOIN edges e ON e.target_qualified = t.qualified_name AND e.kind = 'CALLS' "
            "JOIN nodes s ON s.qualified_name = e.source_qualified "
            "WHERE t.file_path = ? GROUP BY s.file_path",
            (target,),
        ).fetchall()
        for src_file, n in rows:
            src = svcs.of(src_file)
            if src is not None and src != dst:
                callers[(src, dst)] += n
    return callers


class _GraphLookup:
    """The graph node for a symbol the diff names, read once per file."""

    def __init__(self, store: GraphStore, repo_root: Path) -> None:
        self._store = store
        self._root = repo_root
        self._files: dict[str, dict[tuple[str, str, str], GraphNode]] = {}

    def node(self, rel: str, key: tuple[str, str, str]) -> Optional[GraphNode]:
        if rel not in self._files:
            self._files[rel] = {
                (n.kind, n.parent_name or "", n.name): n
                for n in self._store.get_nodes_by_file(str(self._root / rel))
            }
        return self._files[rel].get(key)


def _untested(store: GraphStore, node: GraphNode) -> bool:
    """A function the graph finds no test for, directly or through its callees."""
    if node.kind != "Function" or node.is_test:
        return False
    return not store.get_transitive_tests(node.qualified_name, include_helper_routes=False)


def _calls_between(store: GraphStore, qns: list[str]) -> list[tuple[str, str]]:
    if not qns:
        return []
    marks = ",".join("?" for _ in qns)
    rows = store._conn.execute(
        "SELECT DISTINCT source_qualified, target_qualified FROM edges "  # nosec B608
        f"WHERE kind = 'CALLS' AND source_qualified IN ({marks}) "
        f"AND target_qualified IN ({marks})",
        (*qns, *qns),
    ).fetchall()
    return sorted((r[0], r[1]) for r in rows if r[0] != r[1])


def _flows_through(store: GraphStore, qns: list[str]) -> dict[int, tuple[str, float, set[str]]]:
    """Stored flows that pass through any of *qns*: id -> (name, criticality, members)."""
    flows: dict[int, tuple[str, float, set[str]]] = {}
    for start in range(0, len(qns), 500):
        chunk = qns[start:start + 500]
        marks = ",".join("?" for _ in chunk)
        rows = store._conn.execute(
            "SELECT f.id, f.name, f.criticality, n.qualified_name "  # nosec B608
            "FROM flow_memberships fm JOIN flows f ON f.id = fm.flow_id "
            "JOIN nodes n ON n.id = fm.node_id "
            f"WHERE n.qualified_name IN ({marks})",
            chunk,
        ).fetchall()
        for flow_id, name, crit, qn in rows:
            flows.setdefault(flow_id, (name, crit or 0.0, set()))[2].add(qn)
    return flows


def changes_diagram(
    store: GraphStore,
    repo_root: Path,
    changed_files: Iterable[str],
    base: str,
    *,
    depth: int = 2,
    max_items: int = 10,
    max_flows: int = 5,
    include_tests: bool = False,
) -> str:
    """What a change adds, changes and removes, per service.

    Inside the diagram: calls between the changed functions, the stored
    execution flows the change passes through, and the changed functions
    the graph finds no test for (dashed red border, "no tests").
    """
    files = list(changed_files)
    summary = _summarize(repo_root, files, base, depth=depth, include_tests=include_tests)
    if not summary:
        return f'flowchart LR\n  none["No function or class changes against {_label(base)}"]\n'
    svcs = _Services(str(repo_root), depth, include_tests)
    lookup = _GraphLookup(store, repo_root)
    sid, nid = _Ids("s"), _Ids("n")

    # Graph nodes of everything added or changed (removed code is gone from the graph).
    live: dict[tuple[str, str, tuple[str, str, str]], GraphNode] = {}
    for parts in summary.values():
        for item in parts["added"] + parts["changed"]:
            node = lookup.node(item[1], item[2])
            if node is not None:
                live[item] = node
    untested = {item for item, node in live.items() if _untested(store, node)}

    lines = [f"%% changes against {_label(base)}", "flowchart LR"]
    missing = sum(
        1 for parts in summary.values() for k in ("added", "changed")
        for item in parts[k] if item not in live
    )
    if missing:
        lines.insert(1, f"%% {_count(missing, 'symbol')} not in the graph yet: no calls, "
                        "flows or test status for them. Run code-review-graph update.")
    shown_id: dict[str, str] = {}  # qualified name -> Mermaid id of a drawn item
    marked: list[str] = []
    for svc in sorted(summary):
        parts = summary[svc]
        counts = (f"+{len(parts['added'])} new, ~{len(parts['changed'])} changed, "
                  f"-{len(parts['removed'])} removed")
        gaps = sum(1 for k in ("added", "changed") for item in parts[k] if item in untested)
        if gaps:
            counts += f", {gaps} without tests"
        unknown = sum(1 for k in ("added", "changed") for item in parts[k] if item not in live)
        if unknown:
            counts += f", {unknown} not in graph"
        lines.append(f'  subgraph {sid(svc)}["{_label(svc)}: {counts}"]')
        lines.append("    direction TB")
        shown = 0
        for mark, key in (("+", "added"), ("~", "changed"), ("-", "removed")):
            # Untested items first, so a long list still shows what needs a test.
            for item in sorted(parts[key], key=lambda it: (it not in untested, it)):
                if shown >= max_items:
                    break
                node_id = nid(f"{svc}\0{key}\0{item[1]}\0{item[0]}\0{shown}")
                text = f"{mark} {_label(item[0])}"
                if item in untested:
                    text += "<br/>no tests"
                    marked.append(node_id)
                elif key != "removed" and item not in live:
                    text += "<br/>not in graph"
                lines.append(f'    {node_id}["{text}"]:::{key}')
                if item in live:
                    shown_id.setdefault(live[item].qualified_name, node_id)
                shown += 1
        total = sum(len(v) for v in parts.values())
        if total > shown:
            lines.append(f'    {nid(svc + chr(0) + "more")}["... {total - shown} more"]')
        lines.append("  end")

    for src, dst in _calls_between(store, sorted(shown_id)):
        if src in shown_id and dst in shown_id:
            lines.append(f"  {shown_id[src]} --> {shown_id[dst]}")

    flows = _flows_through(store, sorted({n.qualified_name for n in live.values()}))
    if flows:
        top = sorted(flows.items(), key=lambda f: (-f[1][1], f[1][0], f[0]))[:max_flows]
        title = f"Flows touched: {len(flows)}"
        if len(flows) > len(top):
            title += f", top {len(top)} by criticality"
        lines.append(f'  subgraph touched["{title}"]')
        lines.append("    direction TB")
        for flow_id, (name, crit, members) in top:
            lines.append(
                f'    f{flow_id}(["{_label(name)}<br/>criticality {crit:.2f}, '
                f'{_count(len(members), "changed step")}"])'
            )
        lines.append("  end")
        for flow_id, (_, _, members) in top:
            for qn in sorted(members):
                if qn in shown_id:
                    lines.append(f"  f{flow_id} -.- {shown_id[qn]}")

    callers = _callers_of_changed(store, repo_root, files, svcs)
    declared: set[str] = set()
    for (caller, svc), n in sorted(callers.items()):
        if svc in summary and caller not in summary:
            if caller not in declared:
                declared.add(caller)
                lines.append(f'  {sid(caller)}["{_label(caller)}"]')
            lines.append(f'  {sid(caller)} -.->|"{_count(n, "call")}"| {sid(svc)}')
    lines.append("  classDef added fill:#e6ffed,stroke:#2da44e")
    lines.append("  classDef changed fill:#fff8c5,stroke:#bf8700")
    lines.append("  classDef removed fill:#ffebe9,stroke:#cf222e")
    if marked:
        lines.append("  classDef untested stroke:#cf222e,stroke-width:3px,stroke-dasharray:5 5")
        lines.append(f"  class {','.join(marked)} untested")
    return "\n".join(lines) + "\n"


def _pick_flow(store: GraphStore, flow: Optional[str]) -> Optional[tuple[int, str, list[int]]]:
    if flow is None:
        row = store._conn.execute(
            "SELECT id, name, path_json FROM flows ORDER BY criticality DESC, id LIMIT 1"
        ).fetchone()
    elif flow.isdigit():
        row = store._conn.execute(
            "SELECT id, name, path_json FROM flows WHERE id = ?", (int(flow),)
        ).fetchone()
    else:
        row = store._conn.execute(
            "SELECT id, name, path_json FROM flows WHERE name = ? "
            "ORDER BY criticality DESC, id LIMIT 1",
            (flow,),
        ).fetchone()
    if row is None:
        return None
    return row[0], row[1], json.loads(row[2])


def flow_diagram(
    store: GraphStore,
    repo_root: Optional[Path] = None,
    *,
    flow: Optional[str] = None,
    depth: int = 2,
    max_steps: int = 40,
) -> str:
    """One stored execution flow, its steps grouped by service."""
    picked = _pick_flow(store, flow)
    if picked is None:
        which = "stored" if flow is None else f"named {flow}"
        return f'flowchart TD\n  none["No flow {_label(which)}"]\n'
    flow_id, name, path = picked
    svcs = _Services(_root(store, repo_root), depth, include_tests=True)
    nodes: list[GraphNode] = [
        n for n in (store.get_node_by_id(i) for i in path[:max_steps]) if n is not None
    ]
    ids = _Ids("f")
    groups: dict[str, list[GraphNode]] = defaultdict(list)
    for node in nodes:
        groups[svcs.of(node.file_path) or "(root)"].append(node)
    lines = [f"%% flow {flow_id}: {_label(name)}", "flowchart TD"]
    for gi, svc in enumerate(sorted(groups), 1):
        lines.append(f'  subgraph g{gi}["{_label(svc)}"]')
        for node in groups[svc]:
            key = (node.kind, node.parent_name or "", node.name)
            lines.append(f'    {ids(node.qualified_name)}["{_label(_display(key))}"]')
        lines.append("  end")
    qns = sorted({n.qualified_name for n in nodes})
    if qns:
        marks = ",".join("?" for _ in qns)
        rows = store._conn.execute(
            "SELECT DISTINCT source_qualified, target_qualified FROM edges "  # nosec B608
            f"WHERE kind = 'CALLS' AND source_qualified IN ({marks}) "
            f"AND target_qualified IN ({marks})",
            (*qns, *qns),
        ).fetchall()
        for src, dst in sorted((r[0], r[1]) for r in rows):
            if src != dst:
                lines.append(f"  {ids(src)} --> {ids(dst)}")
        lines.append(f"  style {ids(nodes[0].qualified_name)} stroke-width:3px")
    if len(path) > max_steps:
        lines.append(f'  more["... {len(path) - max_steps} more steps"]')
    return "\n".join(lines) + "\n"

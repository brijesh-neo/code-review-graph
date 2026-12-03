"""Readable diagrams of a diff: an overview by file, and the call flow through the changed code.

Both sides of the change are parsed, so the diagrams do not depend on the stored graph
being fresh; the graph only adds calls between methods and test status. Boxes are
explained by the code's own docstrings and module docstrings. No model is called.

Abstractions, so the pictures stay small:

* a function defined inside another one is folded into it;
* a new class is one box; a changed class is shown as its changed methods;
* changed code that calls, and is called by, no other changed code is listed in one
  "also" line per file instead of a box each;
* tests and files with no code (docs, wheels) are one line each in the overview.
"""

from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from .graph import GraphStore
from .mermaid import (
    _SAFE_GIT_REF,
    _changed_ranges,
    _count,
    _git_bytes,
    _Ids,
    _label,
    _rel,
    _Services,
    _working_bytes,
)

_CODE = ("Function", "Class", "Test")
_DOC_LEN = 70


@dataclass
class _Unit:
    file: str  # repository-relative
    name: str  # Class.method or function
    status: str  # added, changed or removed
    doc: str = ""
    qn: str = ""
    line: int = 0
    folded: list[str] = field(default_factory=list)
    untested: bool = False


@dataclass
class _File:
    rel: str
    purpose: str = ""
    new: bool = False
    units: list[_Unit] = field(default_factory=list)


def _sentence(text: str) -> str:
    text = " ".join(text.replace("``", "").replace("`", "").split())
    match = re.match(r"(.+?[.!?])(\s|$)", text)
    text = match.group(1) if match else text
    text = text.rstrip(".")
    return text if len(text) <= _DOC_LEN else text[: _DOC_LEN - 3].rstrip() + "..."


def _purpose(rel: str, source: Optional[bytes]) -> str:
    """The first sentence of the file's module docstring or leading comment."""
    if not source:
        return ""
    text = source.decode("utf-8", errors="replace")
    if rel.endswith(".py"):
        try:
            doc = ast.get_docstring(ast.parse(text))
        except (SyntaxError, ValueError):
            doc = None
        return _sentence(doc) if doc else ""
    lines: list[str] = []
    for raw in text.splitlines()[:40]:
        line = raw.strip()
        if not lines and (not line or line.startswith("#!")):
            continue
        found = re.match(r"^(//!|///|//|#|/\*\*?|\*/?|--)\s?(.*)$", line)
        if not found:
            break
        body = found.group(2).strip().rstrip("*/").strip()
        if body and not re.match(r"(?i)(copyright|spdx|license|@)", body):
            lines.append(body)
        elif lines:
            break
    return _sentence(" ".join(lines)) if lines else ""


def _parse(root: str, rel: str, source: Optional[bytes]) -> tuple[list, list]:
    from .parser import CodeParser

    if source is None:
        return [], []
    return CodeParser().parse_bytes(Path(root) / rel, source)


def _qn(node) -> str:
    owner = f"{node.parent_name}." if node.parent_name else ""
    return f"{node.file_path}::{owner}{node.name}"


def _key(node) -> tuple[str, str, str]:
    return (node.kind, node.parent_name or "", node.name)


def _file_units(
    root: str, rel: str, base: str, hunks: list[tuple[int, int]],
) -> tuple[_File, dict[str, _Unit], dict[str, list[_Unit]], list]:
    """The boxes of one changed file, which qualified names they stand for, and its calls."""
    now_src = _working_bytes(root, rel)
    old_src = _git_bytes(root, "show", f"{base}:{rel}")
    cur_nodes, cur_edges = _parse(root, rel, now_src)
    old_nodes, _ = _parse(root, rel, old_src)
    info = _File(rel, _purpose(rel, now_src or old_src), new=old_src is None)
    code = [n for n in cur_nodes if n.kind in _CODE]
    before = Counter(_key(n) for n in old_nodes if n.kind in _CODE)
    now = Counter(_key(n) for n in code)
    status: dict[int, Optional[str]] = {}
    for i, n in enumerate(code):
        k = _key(n)
        if before[k] > 0:
            before[k] -= 1
            touched = any(a <= n.line_end and b >= n.line_start for a, b in hunks)
            status[i] = "changed" if touched else None
        else:
            status[i] = "added"

    def inside(inner, outer) -> bool:
        return (outer is not inner and outer.line_start <= inner.line_start
                and inner.line_end <= outer.line_end
                and (outer.line_start, outer.line_end) != (inner.line_start, inner.line_end))

    # Fold each function into the outermost function around it, and the methods of
    # a new class into the class.
    rep = list(range(len(code)))
    for i, n in enumerate(code):
        if n.kind == "Class":
            continue
        around = [j for j, o in enumerate(code) if o.kind != "Class" and inside(n, o)]
        if around:
            rep[i] = min(around, key=lambda j: code[j].line_start)
            continue
        owner = [j for j, o in enumerate(code)
                 if o.kind == "Class" and o.name == n.parent_name and inside(n, o)]
        if owner and status[owner[0]] == "added":
            rep[i] = owner[0]
    for i, n in enumerate(code):  # a changed class shows as its changed methods
        if n.kind == "Class" and status[i] == "changed" and any(
            status[j] and code[j].parent_name == n.name and rep[j] == j and inside(code[j], n)
            for j in range(len(code))
        ):
            status[i] = None
    units: dict[int, _Unit] = {}
    for i, n in enumerate(code):
        r = rep[i]
        if status[i] is None:
            continue
        if r not in units:
            head = code[r]
            name = f"{head.parent_name}.{head.name}" if head.parent_name else head.name
            units[r] = _Unit(
                rel, name, status[r] or "changed",
                doc=_sentence(head.extra.get("docstring") or ""), qn=_qn(head),
                line=head.line_start,
            )
        if r != i:
            units[r].folded.append(n.name)
    for k, left in before.items():
        if left > 0 and now[k] == 0 and k[0] != "Test":
            name = f"{k[1]}.{k[2]}" if k[1] else k[2]
            if not any(u.name == k[1] and u.status == "removed" for u in units.values()):
                units[-len(units) - 1] = _Unit(rel, name, "removed")
    info.units = sorted(units.values(), key=lambda u: (u.status == "removed", u.line, u.name))
    by_qn = {_qn(n): units[rep[i]] for i, n in enumerate(code) if rep[i] in units}
    names: dict[str, list[_Unit]] = defaultdict(list)
    for i, n in enumerate(code):
        if rep[i] in units:
            names[n.name].append(units[rep[i]])
    text = (now_src or b"").decode("utf-8", errors="replace")
    calls = [(e.source, e.target, text) for e in cur_edges if e.kind == "CALLS"]
    return info, by_qn, names, calls


def _calls(
    files: list[_File], by_qn: dict[str, _Unit], names: dict[str, list[_Unit]],
    raw_calls: list, store: Optional[GraphStore],
) -> set[tuple[int, int]]:
    """Calls between boxes, as pairs of id(unit)."""
    pairs: set[tuple[int, int]] = set()
    keep: dict[int, _Unit] = {}

    def add(a: _Unit, b: _Unit) -> None:
        if a is not b and b.status != "removed":
            pairs.add((id(a), id(b)))
            keep[id(a)], keep[id(b)] = a, b

    for source, target, text in raw_calls:
        caller = by_qn.get(source)
        if caller is None:
            continue
        bare = re.split(r"[.:]+", target)[-1]
        options = names.get(bare, [])
        same = [u for u in options if u.file == caller.file]
        if same:
            add(caller, same[0])
            continue
        for unit in {id(u): u for u in options}.values():
            stem = Path(unit.file).stem
            if re.search(rf"\b{re.escape(stem)}(\.|::){re.escape(bare)}\b", text) or re.search(
                rf"(import|use)\s[^;]*?\b{re.escape(bare)}\b", text, re.S,
            ):
                add(caller, unit)
    if store is not None and by_qn:
        qns = sorted(by_qn)
        for i in range(0, len(qns), 500):
            chunk = qns[i: i + 500]
            marks = ",".join("?" * len(chunk))
            rows = store._conn.execute(
                f"SELECT source_qualified, target_qualified FROM edges "  # nosec B608
                f"WHERE kind = 'CALLS' AND source_qualified IN ({marks})", chunk,
            ).fetchall()
            for src, dst in rows:
                if src in by_qn and dst in by_qn:
                    add(by_qn[src], by_qn[dst])
    return pairs


def _mark_untested(store: GraphStore, files: list[_File]) -> None:
    """Flag changed functions with no test, in files where the graph links some test.

    Files with no linked test at all (scripts, languages whose tests the graph cannot
    tie to code) say nothing, rather than flag every function in them.
    """
    for info in files:
        live = [u for u in info.units if u.status != "removed" and u.qn]
        if not live:
            continue
        path = live[0].qn.split("::", 1)[0]
        tested = store._conn.execute(
            "SELECT 1 FROM edges e JOIN nodes n ON n.qualified_name = e.source_qualified "
            "WHERE e.kind = 'TESTED_BY' AND n.file_path = ? LIMIT 1", (path,),
        ).fetchone()
        if not tested:
            continue
        for unit in live:
            node = store.get_node(unit.qn)
            if node is None or node.kind != "Function" or node.is_test:
                continue
            if not store.get_transitive_tests(unit.qn):
                unit.untested = True


_CLASSES = (
    "  classDef added fill:#e6ffed,stroke:#2da44e",
    "  classDef changed fill:#fff8c5,stroke:#bf8700",
    "  classDef removed fill:#ffebe9,stroke:#cf222e",
    "  classDef muted fill:#f6f8fa,stroke:#d0d7de,color:#57606a",
    "  classDef untested stroke:#cf222e,stroke-width:3px,stroke-dasharray:5 5",
)
_MARK = {"added": "+", "changed": "~", "removed": "-"}


def _order(units: list[_Unit], pairs: set[tuple[int, int]]) -> list[_Unit]:
    """Callers before callees (cycles broken by file order)."""
    out_edges: dict[int, list[int]] = defaultdict(list)
    indeg: Counter = Counter()
    for a, b in pairs:
        out_edges[a].append(b)
        indeg[b] += 1
    rank = {id(u): i for i, u in enumerate(units)}
    by_id = {id(u): u for u in units}
    done: list[_Unit] = []
    seen: set[int] = set()
    while len(done) < len(units):
        ready = [i for i in rank if i not in seen and indeg[i] == 0]
        nxt = min(ready or [i for i in rank if i not in seen], key=rank.__getitem__)
        seen.add(nxt)
        done.append(by_id[nxt])
        for b in out_edges[nxt]:
            indeg[b] -= 1
    return done


def _counts(units: list[_Unit]) -> str:
    c = Counter(u.status for u in units)
    parts = [f"{_MARK[k]}{c[k]} {w}" for k, w in
             (("added", "new"), ("changed", "changed"), ("removed", "removed")) if c[k]]
    return " · ".join(parts)


def _box(unit: _Unit) -> str:
    text = f"{_MARK[unit.status]} {_label(unit.name)}"
    if unit.doc:
        text += f"<br/><small>{_label(unit.doc)}</small>"
    if unit.untested:
        text += "<br/><b>no tests</b>"
    return text


def change_story(
    store: Optional[GraphStore],
    repo_root: Path,
    changed_files: Iterable[str],
    base: str,
    *,
    depth: int = 2,
    include_tests: bool = False,
    max_boxes: int = 24,
) -> dict[str, str]:
    """{"overview": ..., "flow": ...}: a diff by file, and the calls through it."""
    if not _SAFE_GIT_REF.match(base):
        raise ValueError(f"invalid git ref: {base}")
    root = str(repo_root)
    code_svcs = _Services(root, depth, include_tests)
    any_svcs = _Services(root, depth, True)
    hunks = _changed_ranges(root, base)
    files: list[_File] = []
    tests: list[str] = []
    other: list[str] = []
    by_qn: dict[str, _Unit] = {}
    names: dict[str, list[_Unit]] = defaultdict(list)
    raw_calls: list = []
    for changed in sorted(set(changed_files)):
        rel = _rel(changed, root)
        if code_svcs.of(str(repo_root / rel)) is None:
            (tests if any_svcs.of(str(repo_root / rel)) is not None else other).append(rel)
            continue
        info, qns, file_names, calls = _file_units(root, rel, base, hunks.get(rel, []))
        if not info.units:
            other.append(rel)
            continue
        files.append(info)
        by_qn.update(qns)
        for name, units in file_names.items():
            names[name].extend(units)
        raw_calls.extend(calls)
    head = f"%% changes against {_label(base)}"
    if not files:
        empty = f'flowchart LR\n  none["No function or class changes against {_label(base)}"]\n'
        return {"overview": head + "\n" + empty, "flow": head + "\n" + empty}
    pairs = _calls(files, by_qn, names, raw_calls, store)
    if store is not None:
        _mark_untested(store, files)
    return {
        "overview": _overview(head, files, tests, other, pairs),
        "flow": _flow(head, files, pairs, max_boxes),
    }


def _other_files(paths: list[str]) -> str:
    """Up to three names, then the rest counted by extension."""
    by_ext: Counter = Counter(Path(p).suffix or Path(p).name for p in paths)
    named = [Path(p).name for p in paths if by_ext[Path(p).suffix or Path(p).name] == 1][:3]
    rest = Counter(Path(p).suffix or Path(p).name for p in paths if Path(p).name not in named)
    return ", ".join(named + [f"{n} {ext} files" if n > 1 else f"1 {ext} file"
                              for ext, n in sorted(rest.items())])


def _overview(head: str, files: list[_File], tests: list[str], other: list[str],
              pairs: set[tuple[int, int]]) -> str:
    fid = _Ids("m")
    unit_file = {id(u): info.rel for info in files for u in info.units}
    names = {id(u): u.name for info in files for u in info.units}
    links: dict[tuple[str, str], list[str]] = defaultdict(list)
    for a, b in pairs:
        fa, fb = unit_file[a], unit_file[b]
        if fa != fb and names[b] not in links[(fa, fb)]:
            links[(fa, fb)].append(names[b])
    lines = [head, "flowchart LR"]
    dirs: dict[str, list[_File]] = defaultdict(list)
    for info in files:
        dirs[str(Path(info.rel).parent)].append(info)
    did = _Ids("d")
    for d, infos in sorted(dirs.items()):
        nested = len(dirs) > 1
        if nested:
            lines.append(f'  subgraph {did(d)}["{_label(d if d != "." else "(root)")}/"]')
        for info in infos:
            text = f"<b>{_label(Path(info.rel).name)}</b>"
            if info.purpose:
                text += f"<br/><small>{_label(info.purpose)}</small>"
            text += f"<br/>{_counts(info.units)}"
            gaps = sum(u.untested for u in info.units)
            if gaps:
                text += f"<br/>{_count(gaps, 'function')} without tests"
            style = "added" if info.new else "changed"
            lines.append(f'{"    " if nested else "  "}{fid(info.rel)}["{text}"]:::{style}')
        if nested:
            lines.append("  end")
    for (fa, fb), called in sorted(links.items()):
        label = ", ".join(called[:2]) + (f" +{len(called) - 2}" if len(called) > 2 else "")
        lines.append(f'  {fid(fa)} -->|"{_label(label)}"| {fid(fb)}')
    if tests:
        lines.append(f'  tests["tests: {_count(len(tests), "file")} changed"]:::muted')
    if other:
        lines.append(f'  other["also: {_label(_other_files(other))}"]:::muted')
    lines.extend(_CLASSES[:4])
    return "\n".join(lines) + "\n"


def _rest_groups(units: list[_Unit]) -> list[str]:
    groups = []
    for status, word in (("added", "new"), ("changed", "changed"), ("removed", "removed")):
        names = [u.name for u in units if u.status == status]
        if names:
            more = f" +{len(names) - 5}" if len(names) > 5 else ""
            groups.append(f"{word}: {', '.join(names[:5])}{more}")
    gaps = sum(u.untested for u in units)
    if gaps:
        groups.append(f"{_count(gaps, 'function')} without tests")
    return groups


def _flow(head: str, files: list[_File], pairs: set[tuple[int, int]], max_boxes: int) -> str:
    all_units = [u for info in files for u in info.units]
    degree: Counter = Counter()
    for a, b in pairs:
        degree[a] += 1
        degree[b] += 1
    linked = [u for u in all_units if degree[id(u)]]
    if len(linked) > max_boxes:
        keep = {id(u) for u in sorted(linked, key=lambda u: -degree[id(u)])[:max_boxes]}
        linked = [u for u in linked if id(u) in keep]
    shown = {id(u) for u in linked}
    order = _order(linked, {(a, b) for a, b in pairs if a in shown and b in shown})
    pos = {id(u): i for i, u in enumerate(order)}
    nid = _Ids("u")
    fid = _Ids("f")
    lines = [head, "flowchart TD"]
    marked: list[str] = []
    ranked = sorted(files, key=lambda f: min(
        [pos[id(u)] for u in f.units if id(u) in pos] or [len(pos)]))
    quiet: list[_File] = []
    for info in ranked:
        if not any(id(u) in pos for u in info.units):
            quiet.append(info)
            continue
        title = _label(info.rel) + (f" · {_label(info.purpose)}" if info.purpose else "")
        lines.append(f'  subgraph {fid(info.rel)}["{title}"]')
        lines.append("    direction TB")
        for unit in sorted((u for u in info.units if id(u) in pos), key=lambda u: pos[id(u)]):
            lines.append(f'    {nid(str(id(unit)))}["{_box(unit)}"]:::{unit.status}')
            if unit.untested:
                marked.append(nid(str(id(unit))))
        rest = [u for u in info.units if id(u) not in pos]
        if rest:
            text = "<br/>".join(_label(g) for g in _rest_groups(rest))
            lines.append(f'    {nid("rest" + info.rel)}["{text}"]:::muted')
        lines.append("  end")
    if quiet:
        lines.append(f'  subgraph {fid("quiet")}["Other changes, no calls to the code above"]')
        lines.append("    direction TB")
        for info in quiet:
            lines.append(f'    {nid("rest" + info.rel)}["<b>{_label(info.rel)}</b><br/>'
                         f'{"<br/>".join(_label(g) for g in _rest_groups(info.units))}"]:::muted')
        lines.append("  end")
    for a, b in sorted(pairs, key=lambda p: (pos.get(p[0], 0), pos.get(p[1], 0))):
        if a in shown and b in shown:
            lines.append(f"  {nid(str(a))} --> {nid(str(b))}")
    lines.extend(_CLASSES[:4])
    if marked:
        lines.append(_CLASSES[4])
        lines.append(f"  class {','.join(marked)} untested")
    return "\n".join(lines) + "\n"

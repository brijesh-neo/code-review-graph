"""Readable diagrams of a diff: the changes grouped by intent, and the flow inside each group.

No model is called. The grouping and the words come from the people who wrote the code:

* each changed function belongs to the commit that wrote most of its changed lines, and
  the commit subject names the group ("perf: ..." is classed as performance work);
  uncommitted work, and a commit too large to draw at once, is split along its call
  chains, each named by the docstring of the function it starts from;
* boxes are explained by docstrings, files by their module docstring;
* in Python, a call made under an ``if`` is drawn behind a decision diamond labelled
  with the docstring of the function the condition calls, calls in a loop are marked
  "each" and calls in an ``except`` "on error";
* the three riskiest changes (the risk score of ``detect-changes``) get a red border.

Both sides of the change are parsed, so the boxes never depend on a stale graph. Calls
come from the graph when it is fresh for both files; a call matched by name only, across
files the graph has not seen in their current state, is drawn dashed.
"""

from __future__ import annotations

import ast
import hashlib
import re
import textwrap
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
_UNCOMMITTED = "0" * 40
_MAX_GROUP = 14  # boxes in one flow before a group is split along its call chains

# Conventional-commit prefixes, and what a reader calls them.
_TYPES = {
    "feat": "Feature", "feature": "Feature", "fix": "Fix", "bugfix": "Fix",
    "perf": "Performance", "refactor": "Refactor", "test": "Tests", "tests": "Tests",
    "docs": "Docs", "doc": "Docs", "chore": "Maintenance", "build": "Maintenance",
    "ci": "Maintenance", "style": "Maintenance", "revert": "Revert",
}
_TYPE_STYLE = {
    "Feature": "fill:#ddf4ff,stroke:#0969da",
    "Fix": "fill:#ffebe9,stroke:#cf222e",
    "Performance": "fill:#fbefff,stroke:#8250df",
    "Refactor": "fill:#fff8c5,stroke:#bf8700",
    "Tests": "fill:#f6f8fa,stroke:#57606a",
    "Docs": "fill:#f6f8fa,stroke:#57606a",
    "Maintenance": "fill:#f6f8fa,stroke:#57606a",
    "Revert": "fill:#ffebe9,stroke:#cf222e",
    "Change": "fill:#fff8c5,stroke:#bf8700",
}


@dataclass(eq=False)
class _Unit:
    file: str  # repository-relative
    name: str  # Class.method or function
    status: str  # added, changed or removed
    doc: str = ""
    qn: str = ""
    line: int = 0
    end: int = 0
    language: str = ""
    folded: list[str] = field(default_factory=list)
    untested: bool = False
    risk: float = 0.0
    risk_why: str = ""
    group: str = ""  # commit sha, or _UNCOMMITTED
    endpoint: str = ""  # "GET /users", "MCP tool", "CLI command", "entry point"

    @property
    def short(self) -> str:
        return self.name.rsplit(".", 1)[-1]


@dataclass
class _File:
    rel: str
    purpose: str = ""
    new: bool = False
    fresh: bool = False  # the graph has parsed this file as it is now
    text: str = ""
    units: list[_Unit] = field(default_factory=list)


@dataclass
class _Group:
    key: str
    kind: str
    title: str
    units: list[_Unit] = field(default_factory=list)
    extra_files: list[str] = field(default_factory=list)  # tests, docs, data
    stem: str = ""


@dataclass
class _Call:
    src: _Unit
    dst: _Unit
    guessed: bool = False


# ---------------------------------------------------------------------------
# Words


def _sentence(text: str) -> str:
    text = " ".join(text.replace("``", "").replace("`", "").split())
    match = re.match(r"(.+?[.!?])(\s|$)", text)
    text = (match.group(1) if match else text).rstrip(".")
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


def _slug(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return "-".join(words[:6]) or "change"


def _classify_subject(subject: str) -> tuple[str, str]:
    """("Performance", "fast build returns early") from "perf(build): fast build ..."."""
    found = re.match(r"^\s*([A-Za-z]+)(\([^)]*\))?!?:\s*(.+)$", subject)
    if found and found.group(1).lower() in _TYPES:
        return _TYPES[found.group(1).lower()], found.group(3).strip()
    return "", subject.strip()


def _classify_files(paths: list[str], tests: set[str]) -> str:
    if paths and all(p in tests for p in paths):
        return "Tests"
    if paths and all(Path(p).suffix.lower() in (".md", ".rst", ".txt") for p in paths):
        return "Docs"
    if paths and all(re.match(r"(scripts|bench|benchmarks|tools|examples)/", p) for p in paths):
        return "Maintenance"
    return "Change"


_HTTP = ("get", "post", "put", "patch", "delete", "head", "options", "websocket")
_JAVA_HTTP = {"GetMapping": "GET", "PostMapping": "POST", "PutMapping": "PUT",
              "PatchMapping": "PATCH", "DeleteMapping": "DELETE", "RequestMapping": "ANY"}


def _endpoint(name: str, line: int, text: str) -> str:
    """What outside world reaches this function through, read from its decorators."""
    lines = text.splitlines()
    above: list[str] = []
    i = line - 2
    while i >= 0 and len(above) < 8:
        raw = lines[i].strip()
        if raw.startswith("@"):
            above.append(raw)
        elif raw and not raw.startswith(("#", "//", "*", "/*", ")")) and not above:
            break
        elif raw and not raw.startswith("@") and above and not raw.startswith((")", "#")):
            break
        i -= 1
    # the def line itself may carry an annotation (Java, Kotlin): look at it too
    if 0 <= line - 1 < len(lines) and lines[line - 1].lstrip().startswith("@"):
        above.append(lines[line - 1].strip())
    for deco in above:
        found = re.match(r"@([\w.]+)\s*(\((.*))?", deco)
        if not found:
            continue
        path, args = found.group(1), found.group(3) or ""
        last = path.rsplit(".", 1)[-1]
        route = re.search(r"[\"']([^\"']*)[\"']", args)
        where = f" {route.group(1)}" if route else ""
        if last.lower() in _HTTP and "." in path:
            return f"{last.upper()}{where}"
        if last in _JAVA_HTTP:
            return f"{_JAVA_HTTP[last]}{where}"
        if last in ("route", "api_route", "api_view", "Path"):
            methods = re.search(r"methods\s*=\s*\[([^\]]*)\]", args)
            verb = ",".join(re.findall(r"\w+", methods.group(1))).upper() if methods else "HTTP"
            return f"{verb}{where}"
        if last in ("tool", "prompt", "resource") and "." in path:
            return f"MCP {last}"
        if last in ("command", "group") and "." in path:
            return "CLI command"
        if last in ("task", "shared_task", "job", "scheduled", "Scheduled", "cron"):
            return "background job"
        if last in ("on_event", "listener", "EventListener", "receiver", "subscriber"):
            return "event handler"
    if name in ("main", "__main__"):
        return "entry point"
    return ""


# ---------------------------------------------------------------------------
# Parsing both sides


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
    root: str, rel: str, base: str, hunks: list[tuple[int, int]], docs: dict[str, str],
) -> tuple[_File, dict[str, _Unit], dict[str, list[_Unit]], list]:
    """The boxes of one changed file, which qualified names they stand for, and its calls."""
    now_src = _working_bytes(root, rel)
    old_src = _git_bytes(root, "show", f"{base}:{rel}")
    cur_nodes, cur_edges = _parse(root, rel, now_src)
    old_nodes, _ = _parse(root, rel, old_src)
    text = (now_src or b"").decode("utf-8", errors="replace")
    info = _File(rel, _purpose(rel, now_src or old_src), new=old_src is None, text=text)
    code = [n for n in cur_nodes if n.kind in _CODE]
    for n in code:
        doc = n.extra.get("docstring")
        if doc:
            docs.setdefault(n.name, _sentence(doc))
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
                line=head.line_start, end=head.line_end, language=head.language or "",
                endpoint=_endpoint(head.name, head.line_start, text) if head.kind != "Class"
                else "",
            )
        if r != i:
            units[r].folded.append(n.name)
    removed = 0
    for k, left in before.items():
        if left > 0 and now[k] == 0 and k[0] != "Test":
            name = f"{k[1]}.{k[2]}" if k[1] else k[2]
            if not any(u.name == k[1] and u.status == "removed" for u in units.values()):
                removed += 1
                units[-removed] = _Unit(rel, name, "removed")
    info.units = sorted(units.values(), key=lambda u: (u.status == "removed", u.line, u.name))
    by_qn = {_qn(n): units[rep[i]] for i, n in enumerate(code) if rep[i] in units}
    names: dict[str, list[_Unit]] = defaultdict(list)
    for i, n in enumerate(code):
        if rep[i] in units:
            names[n.name].append(units[rep[i]])
    calls = [(e.source, e.target, rel) for e in cur_edges if e.kind == "CALLS"]
    return info, by_qn, names, calls


# ---------------------------------------------------------------------------
# Calls


def _calls(
    files: dict[str, _File], by_qn: dict[str, _Unit], names: dict[str, list[_Unit]],
    raw_calls: list, store: Optional[GraphStore],
) -> list[_Call]:
    """Calls between boxes. Graph calls are certain; name matches across stale files are not."""
    solid: set[tuple[int, int]] = set()
    guessed: set[tuple[int, int]] = set()
    units = {id(u): u for u in by_qn.values()}

    def note(a: _Unit, b: _Unit, sure: bool) -> None:
        if a is b or b.status == "removed":
            return
        (solid if sure else guessed).add((id(a), id(b)))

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
                    note(by_qn[src], by_qn[dst], True)
    for source, target, rel in raw_calls:
        caller = by_qn.get(source)
        if caller is None:
            continue
        bare = re.split(r"[.:]+", target)[-1]
        options = names.get(bare, [])
        same = [u for u in options if u.file == caller.file]
        if same:
            note(caller, same[0], True)
            continue
        text = files[rel].text
        for unit in {id(u): u for u in options}.values():
            if files[caller.file].fresh and files[unit.file].fresh:
                continue  # the graph has both files as they are: it already said
            stem = Path(unit.file).stem
            if re.search(rf"\b{re.escape(stem)}(\.|::){re.escape(bare)}\b", text) or re.search(
                rf"(import|use)\s[^;]*?\b{re.escape(bare)}\b", text, re.S,
            ):
                note(caller, unit, False)
    out = [_Call(units[a], units[b]) for a, b in sorted(solid)]
    out += [_Call(units[a], units[b], True) for a, b in sorted(guessed - solid)]
    return out


# ---------------------------------------------------------------------------
# Decisions inside a Python function


@dataclass
class _Step:
    src: str  # Mermaid id of a box or a diamond
    dst: Optional[_Unit]  # None when the step leads to a diamond
    label: str = ""
    dst_id: str = ""  # the diamond's id


@dataclass
class _Diamond:
    id: str
    text: str


def _call_names(node: ast.AST) -> list[str]:
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name):
                out.append(func.id)
            elif isinstance(func, ast.Attribute):
                out.append(func.attr)
    return out


def _question(test: ast.expr, docs: dict[str, str]) -> tuple[str, bool]:
    """A label for an if condition, and whether its yes/no are swapped (if not ...)."""
    negated = False
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        test, negated = test.operand, True
    for name in _call_names(test):
        doc = docs.get(name)
        if doc:
            return doc.rstrip("?") + "?", negated
    try:
        text = ast.unparse(test)
    except (ValueError, AttributeError):
        text = "condition"
    text = " ".join(text.split())
    text = text if len(text) <= 48 else text[:45] + "..."
    return text + "?", negated


def _steps(
    unit: _Unit, box: str, text: str, callees: dict[str, _Unit], docs: dict[str, str],
    diamonds: list[_Diamond], did: _Ids,
) -> Optional[list[_Step]]:
    """The calls *unit* makes to other changed code, behind the decisions that guard them.

    None when the function cannot be read as Python; the caller then draws plain arrows.
    """
    if unit.language != "python" or not unit.end:
        return None
    body = "\n".join(text.splitlines()[unit.line - 1: unit.end])
    try:
        tree = ast.parse(textwrap.dedent(body))
    except (SyntaxError, ValueError):
        return None
    if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef,
                                                      ast.ClassDef)):
        return None
    steps: list[_Step] = []
    seen: set[tuple[str, int, str]] = set()

    def has_callee(nodes: list) -> bool:
        return any(name in callees for n in nodes for name in _call_names(n))

    def emit(src: str, node: ast.AST, label: str) -> None:
        for name in _call_names(node):
            dst = callees.get(name)
            if dst is not None and (src, id(dst), label) not in seen:
                seen.add((src, id(dst), label))
                steps.append(_Step(src, dst, label))

    def walk(stmts: list, src: str, label: str) -> None:
        for st in stmts:
            visit(st, src, label)

    def visit(st: ast.stmt, src: str, label: str) -> None:
        if isinstance(st, ast.If):
            emit(src, st.test, label)
            if not (has_callee(st.body) or has_callee(st.orelse)):
                return
            question, negated = _question(st.test, docs)
            node_id = did(f"{box}\0{len(diamonds)}")
            diamonds.append(_Diamond(node_id, question))
            steps.append(_Step(src, None, label, node_id))
            yes, no = ("no", "yes") if negated else ("yes", "no")
            walk(st.body, node_id, yes)
            walk(st.orelse, node_id, no)
        elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
            emit(src, st.iter if isinstance(st, (ast.For, ast.AsyncFor)) else st.test, label)
            walk(st.body, src, "each")
            walk(st.orelse, src, label)
        elif isinstance(st, ast.Try) or type(st).__name__ == "TryStar":
            walk(st.body, src, label)  # type: ignore[attr-defined]
            for handler in st.handlers:  # type: ignore[attr-defined]
                walk(handler.body, src, "on error")
            walk(st.orelse, src, label)  # type: ignore[attr-defined]
            walk(st.finalbody, src, "always")  # type: ignore[attr-defined]
        elif isinstance(st, (ast.With, ast.AsyncWith)):
            for item in st.items:
                emit(src, item.context_expr, label)
            walk(st.body, src, label)
        elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            walk(st.body, src, label)
        else:
            emit(src, st, label)

    walk(tree.body[0].body, box, "")
    return steps


# ---------------------------------------------------------------------------
# Graph facts: freshness, tests, risk


def _fresh_files(store: GraphStore, root: str, files: dict[str, _File]) -> None:
    hashes = store.get_file_hashes()
    for info in files.values():
        stored = hashes.get(str(Path(root) / info.rel)) or hashes.get(
            (Path(root) / info.rel).as_posix())
        info.fresh = bool(stored) and stored == hashlib.sha256(
            info.text.encode("utf-8")).hexdigest() and bool(info.text)


def _mark_tests_and_risk(store: GraphStore, files: dict[str, _File], top: int = 3) -> None:
    """Flag untested functions (only where the graph links some test to the file),
    and score each change with the risk score of detect-changes."""
    from .changes import risk_signals

    scored: list[_Unit] = []
    for info in files.values():
        live = [u for u in info.units if u.status != "removed" and u.qn]
        if not live:
            continue
        path = live[0].qn.split("::", 1)[0]
        tested_file = store._conn.execute(
            "SELECT 1 FROM edges e JOIN nodes n ON n.qualified_name = e.source_qualified "
            "WHERE e.kind = 'TESTED_BY' AND n.file_path = ? LIMIT 1", (path,),
        ).fetchone() is not None
        for unit in live:
            node = store.get_node(unit.qn)
            if node is None or node.is_test:
                continue
            if tested_file and node.kind == "Function" and not store.get_transitive_tests(unit.qn):
                unit.untested = True
            signals = risk_signals(store, node)
            unit.risk = round(min(1.0, sum(s["score"] for s in signals.values())), 2)
            why = []
            if signals["tests"]["count"] == 0 and node.kind == "Function" and tested_file:
                why.append("untested")
            if signals["security"]["score"]:
                why.append("security-sensitive")
            if signals["callers"]["count"]:
                why.append(_count(int(signals["callers"]["count"]), "caller"))
            if signals["flows"]["count"]:
                why.append(f"in {_count(int(signals['flows']['count']), 'flow')}")
            if signals["cross_community"]["count"]:
                why.append(f"called from {int(signals['cross_community']['count'])} other areas")
            unit.risk_why = ", ".join(why[:3])
            scored.append(unit)
    ranked = sorted(scored, key=lambda u: -u.risk)
    for unit in ranked[top:]:
        unit.risk_why = ""
    for unit in ranked[:top]:
        if unit.risk < 0.3:
            unit.risk_why = ""


# ---------------------------------------------------------------------------
# Grouping


def _blame(root: str, rel: str, commits: set[str]) -> dict[int, str]:
    """Line -> the commit in the range that last wrote it (uncommitted lines included)."""
    out = _git_bytes(root, "blame", "--porcelain", "--", rel)
    if out is None:
        return {}
    lines: dict[int, str] = {}
    for raw in out.decode("utf-8", errors="replace").splitlines():
        found = re.match(r"^([0-9a-f]{40}) \d+ (\d+)", raw)
        if found and (found.group(1) in commits or found.group(1) == _UNCOMMITTED):
            lines[int(found.group(2))] = found.group(1)
    return lines


def _commits(root: str, base: str) -> list[tuple[str, str, list[str]]]:
    """(sha, subject, files) for each commit after *base*, oldest first."""
    out = _git_bytes(root, "log", "--reverse", "--no-merges", "--name-only",
                     "--format=%x1e%H%x1f%s", f"{base}..HEAD", "--")
    if out is None:
        return []
    commits = []
    for chunk in out.decode("utf-8", errors="replace").split("\x1e")[1:]:
        head, _, names = chunk.partition("\n")
        sha, _, subject = head.partition("\x1f")
        commits.append((sha, subject, [n for n in names.splitlines() if n.strip()]))
    return commits


def _components(units: list[_Unit], calls: list[_Call]) -> list[list[_Unit]]:
    """Call chains: units joined by calls, ignoring helpers many of them call."""
    ids = {id(u) for u in units}
    inside = [c for c in calls if id(c.src) in ids and id(c.dst) in ids]
    fan_in = Counter(id(c.dst) for c in inside)
    fan_out = Counter(id(c.src) for c in inside)
    hubs = {i for i, n in fan_in.items() if n >= 3 and not fan_out[i]}
    parent = {id(u): id(u) for u in units}

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for c in inside:
        if id(c.dst) not in hubs:
            parent[find(id(c.src))] = find(id(c.dst))
    groups: dict[int, list[_Unit]] = defaultdict(list)
    for u in units:
        groups[find(id(u))].append(u)
    for u in units:  # a hub joins the chain that calls it most
        if id(u) in hubs and len(groups[find(id(u))]) == 1:
            callers = Counter(find(id(c.src)) for c in inside if c.dst is u)
            best = callers.most_common(1)[0][0]
            groups[best].append(u)
            del groups[find(id(u))]
    return sorted(groups.values(), key=lambda g: (-len(g), g[0].file, g[0].line))


def _entry(units: list[_Unit], calls: list[_Call]) -> _Unit:
    """The function a chain starts from: called by none of it, calling the most."""
    ids = {id(u) for u in units}
    called = {id(c.dst) for c in calls if id(c.src) in ids and id(c.dst) in ids}
    out = Counter(id(c.src) for c in calls if id(c.src) in ids and id(c.dst) in ids)
    roots = [u for u in units if id(u) not in called] or units
    return max(roots, key=lambda u: (out[id(u)], u.status == "added", -u.line))


def _split(group: _Group, calls: list[_Call], tests: set[str]) -> list[_Group]:
    """A group as its call chains, named by each chain's entry docstring."""
    chains = _components(group.units, calls)
    parts: list[_Group] = []
    loose: list[_Unit] = []
    for chain in chains:
        if len(chain) == 1:
            loose.extend(chain)
            continue
        entry = _entry(chain, calls)
        what = entry.doc or f"{entry.name} and what it calls"
        title = what if group.key == _UNCOMMITTED else f"{group.title}: {what}"
        kind = group.kind if group.key != _UNCOMMITTED else _classify_files(
            sorted({u.file for u in chain}), tests)
        parts.append(_Group(group.key, kind, title, chain))
    if loose:
        title = "Smaller edits" if group.key == _UNCOMMITTED else f"{group.title}: smaller edits"
        kind = group.kind if group.key != _UNCOMMITTED else _classify_files(
            sorted({u.file for u in loose}), tests)
        parts.append(_Group(group.key, kind, title, loose))
    if parts:
        parts[-1].extra_files = list(group.extra_files)
    return parts or [group]


def _group(
    root: str, base: str, files: dict[str, _File], other: list[str], tests: set[str],
    calls: list[_Call],
) -> list[_Group]:
    commits = _commits(root, base)
    subjects = {sha: subject for sha, subject, _ in commits}
    order = {sha: i for i, (sha, _, _) in enumerate(commits)}
    order[_UNCOMMITTED] = len(commits)
    touched_by: dict[str, list[str]] = defaultdict(list)
    for sha, _, names in commits:
        for name in names:
            touched_by[name].append(sha)
    for info in files.values():
        lines = _blame(root, info.rel, set(subjects)) if not info.new or commits else {}
        last = (touched_by.get(info.rel) or [_UNCOMMITTED])[-1]
        for unit in info.units:
            votes = Counter(lines.get(n) for n in range(unit.line, unit.end + 1))
            votes.pop(None, None)
            unit.group = votes.most_common(1)[0][0] if votes else last
    groups: dict[str, _Group] = {}
    for unit in (u for info in files.values() for u in info.units):
        if unit.group not in groups:
            kind, title = _classify_subject(subjects.get(unit.group, ""))
            if unit.group == _UNCOMMITTED:
                title = "Not committed yet"
            groups[unit.group] = _Group(unit.group, kind, title)
        groups[unit.group].units.append(unit)
    for path in other:
        shas = touched_by.get(path) or [_UNCOMMITTED]
        key = next((s for s in reversed(shas) if s in groups), shas[-1])
        if key not in groups:
            kind, title = _classify_subject(subjects.get(key, ""))
            groups[key] = _Group(key, kind, title if key != _UNCOMMITTED else "Not committed yet")
        groups[key].extra_files.append(path)
    out: list[_Group] = []
    for key in sorted(groups, key=lambda k: order.get(k, len(order))):
        group = groups[key]
        if not group.kind:
            group.kind = _classify_files(
                sorted({u.file for u in group.units} | set(group.extra_files)), tests)
        if key == _UNCOMMITTED or len(group.units) > _MAX_GROUP:
            out.extend(_split(group, calls, tests))
        else:
            out.append(group)
    used: set[str] = set()
    for i, group in enumerate(out, 1):
        stem = f"flow-{i}-{_slug(group.title)}"
        while stem in used:
            stem += "-"
        used.add(stem)
        group.stem = stem
    return out


# ---------------------------------------------------------------------------
# Drawing


_MARK = {"added": "+", "changed": "~", "removed": "-"}
_BASE_CLASSES = (
    "  classDef added fill:#e6ffed,stroke:#2da44e",
    "  classDef changed fill:#fff8c5,stroke:#bf8700",
    "  classDef removed fill:#ffebe9,stroke:#cf222e",
    "  classDef muted fill:#f6f8fa,stroke:#d0d7de,color:#57606a",
    "  classDef decision fill:#ffffff,stroke:#57606a",
)
_RISK_CLASS = "  classDef risk stroke:#cf222e,stroke-width:4px"
_UNTESTED_CLASS = "  classDef untested stroke:#cf222e,stroke-width:2px,stroke-dasharray:5 5"


def _front(title: str) -> list[str]:
    safe = title.replace('"', "'").replace("\n", " ")
    return ["---", f'title: "{safe}"', "---"]


def _box(unit: _Unit) -> str:
    text = f"{_MARK[unit.status]} {_label(unit.name)}"
    if unit.doc:
        text += f"<br/><small>{_label(unit.doc)}</small>"
    if unit.risk_why:
        text += f"<br/><b>risk {unit.risk:.2f}</b>: {_label(unit.risk_why)}"
    elif unit.untested:
        text += "<br/><b>no tests</b>"
    return text


def _counts(units: list[_Unit]) -> str:
    c = Counter(u.status for u in units)
    return " · ".join(f"{_MARK[k]}{c[k]} {w}" for k, w in
                      (("added", "new"), ("changed", "changed"), ("removed", "removed"))
                      if c[k])


def _overview(
    head: list[str], title: str, groups: list[_Group], calls: list[_Call],
) -> str:
    gid = _Ids("g")
    lines = _front(title) + head + ["flowchart TB"]
    group_of = {id(u): g.stem for g in groups for u in g.units}
    for g in groups:
        units = g.units
        entries = []
        if units:
            ids = {id(u) for u in units}
            hit = {id(c.dst) for c in calls if id(c.src) in ids and id(c.dst) in ids}
            entries = [u.name for u in units if id(u) not in hit and u.status != "removed"][:3]
        files = sorted({u.file for u in units})
        parts = [f"<b>{_label(g.kind)}</b>: {_label(g.title)}"]
        if units:
            where = ", ".join(Path(f).name for f in files[:3])
            more = f" +{len(files) - 3}" if len(files) > 3 else ""
            parts.append(f"{_counts(units)} in {_label(where + more)}")
        if entries:
            parts.append(f"starts at {_label(', '.join(entries))}")
        extra_tests = sum(1 for p in g.extra_files if "test" in p.lower())
        extra_other = len(g.extra_files) - extra_tests
        if extra_tests or extra_other:
            bits = []
            if extra_tests:
                bits.append(_count(extra_tests, "test file"))
            if extra_other:
                bits.append(_count(extra_other, "other file"))
            parts.append("also " + ", ".join(bits))
        risky = [u for u in units if u.risk_why]
        if risky:
            parts.append(f"<b>risk</b>: {_label(', '.join(u.name for u in risky))}")
        gaps = sum(u.untested for u in units)
        if gaps:
            parts.append(f"{_count(gaps, 'function')} without tests")
        lines.append(f'  {gid(g.stem)}["{"<br/>".join(parts)}"]:::{g.kind.lower()}')
        lines.append(f'  click {gid(g.stem)} href "{g.stem}.mmd"')
    links: dict[tuple[str, str], list[str]] = defaultdict(list)
    for c in calls:
        a, b = group_of.get(id(c.src)), group_of.get(id(c.dst))
        if a and b and a != b and c.dst.short not in links[(a, b)]:
            links[(a, b)].append(c.dst.short)
    for (a, b), called in sorted(links.items()):
        label = ", ".join(called[:2]) + (f" +{len(called) - 2}" if len(called) > 2 else "")
        lines.append(f'  {gid(a)} -->|"calls {_label(label)}"| {gid(b)}')
    for kind in sorted({g.kind for g in groups}):
        lines.append(f"  classDef {kind.lower()} {_TYPE_STYLE.get(kind, _TYPE_STYLE['Change'])}")
    return "\n".join(lines) + "\n"


def _flow(
    head: list[str], group: _Group, calls: list[_Call], files: dict[str, _File],
    docs: dict[str, str], stems: dict[int, str], services: dict[str, str],
    service_purpose: dict[str, str],
) -> str:
    units = group.units
    ids = {id(u) for u in units}
    nid = _Ids("u")
    did = _Ids("d")
    fid = _Ids("f")
    lines = _front(f"{group.kind}: {group.title}") + head + ["flowchart TD"]
    marked_risk: list[str] = []
    marked_gap: list[str] = []
    entry_boxes: list[str] = []
    # Boxes sit inside their module (file), and modules inside their service, the way
    # a person draws a system: one frame per service, one per module that has several.
    by_service: dict[str, dict[str, list[_Unit]]] = defaultdict(lambda: defaultdict(list))
    for u in units:
        by_service[services.get(u.file, "") or "(root)"][u.file].append(u)
    many_services = len(by_service) > 1

    def draw(u: _Unit, indent: str, module_shown: bool) -> None:
        box = nid(str(id(u)))
        text = _box(u)
        if not module_shown:
            text += f"<br/><small>in {_label(Path(u.file).name)}</small>"
        if u.endpoint and u.status != "removed":
            text = f"<b>{_label(u.endpoint)}</b><br/>{text}"
            lines.append(f'{indent}{box}(["{text}"]):::{u.status}')
            entry_boxes.append(box)
        else:
            lines.append(f'{indent}{box}["{text}"]:::{u.status}')
        if u.risk_why:
            marked_risk.append(box)
        elif u.untested:
            marked_gap.append(box)

    for svc, modules in by_service.items():
        indent = "  "
        if many_services:
            purpose = service_purpose.get(svc, "")
            title = f"<b>{_label(svc)}</b>" + (f" · {_label(purpose)}" if purpose else "")
            lines.append(f'  subgraph {fid("svc" + chr(0) + svc)}["{title}"]')
            lines.append("    direction TB")
            indent = "    "
        for rel, members in modules.items():
            info = files[rel]
            framed = len(members) > 1 and (len(modules) > 1 or many_services)
            if framed:
                title = _label(Path(rel).name) + (
                    f" · {_label(info.purpose)}" if info.purpose else "")
                lines.append(f'{indent}subgraph {fid(rel)}["{title}"]')
                lines.append(f"{indent}  direction TB")
            for u in members:
                draw(u, indent + ("  " if framed else ""), framed or len(modules) == 1)
            if framed:
                lines.append(f"{indent}end")
        if many_services:
            lines.append("  end")
    if not many_services and units:
        svc = next(iter(by_service))
        only = next(iter(by_service[svc])) if len(by_service[svc]) == 1 else ""
        note = f"  %% {only or svc}"
        purpose = files[only].purpose if only else service_purpose.get(svc, "")
        lines.insert(len(_front("x")) + len(head) + 1, note + (f": {purpose}" if purpose else ""))
    outside: dict[int, str] = {}

    def target(u: _Unit) -> str:
        if id(u) in ids:
            return nid(str(id(u)))
        if id(u) not in outside:
            outside[id(u)] = nid(f"out\0{id(u)}")
            where = stems.get(id(u), "")
            lines.append(f'  {outside[id(u)]}(["{_label(u.name)}<br/><small>'
                         f'in {_label(where)}.mmd</small>"]):::muted')
        return outside[id(u)]

    arrows: list[str] = []
    diamonds: list[_Diamond] = []
    for u in units:
        mine = [c for c in calls if c.src is u]
        if not mine:
            continue
        callees: dict[str, _Unit] = {}
        for c in mine:
            callees.setdefault(c.dst.short, c.dst)
            for extra in c.dst.folded:
                callees.setdefault(extra, c.dst)
        steps = _steps(u, nid(str(id(u))), files[u.file].text, callees, docs, diamonds, did)
        guessed = {id(c.dst) for c in mine if c.guessed}
        if steps is None:
            steps = [_Step(nid(str(id(u))), c.dst) for c in mine]
        reached = set()
        for st in steps:
            if st.dst is None:
                dst = st.dst_id
            else:
                dst = target(st.dst)
                reached.add(id(st.dst))
            arrow = "-.->" if st.dst is not None and id(st.dst) in guessed else "-->"
            label = f'|"{st.label}"|' if st.label else ""
            arrows.append(f"  {st.src} {arrow}{label} {dst}")
        for c in mine:  # calls the function makes in ways the walk did not see
            if id(c.dst) not in reached:
                arrow = "-.->" if c.guessed else "-->"
                arrows.append(f"  {nid(str(id(u)))} {arrow} {target(c.dst)}")
    for c in calls:  # callers in other groups
        if id(c.dst) in ids and id(c.src) not in ids:
            arrows.append(f"  {target(c.src)} -.-> {nid(str(id(c.dst)))}")
    for d in diamonds:
        lines.append(f'  {d.id}{{"{_label(d.text)}"}}:::decision')
    lines.extend(dict.fromkeys(arrows))
    if group.extra_files:
        names = ", ".join(Path(p).name for p in group.extra_files[:4])
        more = f" +{len(group.extra_files) - 4}" if len(group.extra_files) > 4 else ""
        lines.append(f'  extra["also changed: {_label(names + more)}"]:::muted')
    lines.extend(_BASE_CLASSES)
    if entry_boxes:
        lines.append("  classDef endpoint stroke:#0969da,stroke-width:3px")
        lines.append(f"  class {','.join(entry_boxes)} endpoint")
    if marked_risk:
        lines.append(_RISK_CLASS)
        lines.append(f"  class {','.join(marked_risk)} risk")
    if marked_gap:
        lines.append(_UNTESTED_CLASS)
        lines.append(f"  class {','.join(marked_gap)} untested")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Entry point


def _tracked(root: str, paths: list[str]) -> set[str]:
    out = _git_bytes(root, "ls-files", "-z", "--", *paths) if paths else b""
    return set((out or b"").decode("utf-8", errors="replace").split("\0")) - {""}


def change_story(
    store: Optional[GraphStore],
    repo_root: Path,
    changed_files: Iterable[str],
    base: str,
    *,
    depth: int = 2,
    include_tests: bool = False,
    include_untracked: bool = False,
    base_name: str = "",
) -> dict[str, str]:
    """{"overview": ..., "flow-1-...": ..., ...}: a diff grouped by intent, one flow per group."""
    if not _SAFE_GIT_REF.match(base):
        raise ValueError(f"invalid git ref: {base}")
    root = str(repo_root)
    code_svcs = _Services(root, depth, include_tests)
    any_svcs = _Services(root, depth, True)
    hunks = _changed_ranges(root, base)
    rels = sorted({_rel(p, root) for p in changed_files})
    dropped = 0
    if not include_untracked:
        tracked = _tracked(root, rels)
        dropped = sum(1 for p in rels if p not in tracked)
        rels = [p for p in rels if p in tracked]
    files: dict[str, _File] = {}
    tests: set[str] = set()
    other: list[str] = []
    by_qn: dict[str, _Unit] = {}
    names: dict[str, list[_Unit]] = defaultdict(list)
    docs: dict[str, str] = {}
    raw_calls: list = []
    for rel in rels:
        if code_svcs.of(str(repo_root / rel)) is None:
            if any_svcs.of(str(repo_root / rel)) is not None:
                tests.add(rel)
            other.append(rel)
            continue
        info, qns, file_names, calls = _file_units(root, rel, base, hunks.get(rel, []), docs)
        if not info.units:
            other.append(rel)
            continue
        files[rel] = info
        by_qn.update(qns)
        for name, units in file_names.items():
            names[name].extend(units)
        raw_calls.extend(calls)
    shown_base = base_name or base[:12]
    head = [f"%% changes against {_label(shown_base)} ({_label(base[:12])})"]
    if dropped:
        head.append(f"%% {_count(dropped, 'untracked file')} left out (--untracked to include)")
    if not files and not other:
        return {"overview": "\n".join(head) + "\nflowchart LR\n  none[\"No changes\"]\n"}
    if store is not None:
        _fresh_files(store, root, files)
        stale = [rel for rel, info in files.items() if not info.fresh]
        if stale:
            head.append(f"%% graph not current for {_count(len(stale), 'file')}: calls between "
                        "them matched by name (dashed); run with --update for exact calls")
    calls = _calls(files, by_qn, names, raw_calls, store)
    if store is not None:
        _mark_tests_and_risk(store, files)
    groups = _group(root, base, files, other, tests, calls)
    stems = {id(u): g.stem for g in groups for u in g.units}
    n_commits = len({g.key for g in groups} - {_UNCOMMITTED})
    title = (f"Changes against {shown_base}: {_count(n_commits, 'commit')}, "
             f"{_count(len(files), 'code file')}, {_count(len(groups), 'group')}")
    services = {rel: code_svcs.of(str(repo_root / rel)) or "" for rel in files}
    service_purpose = {}
    for svc in set(services.values()):
        init = repo_root / svc / "__init__.py"
        if svc and init.is_file():
            service_purpose[svc] = _purpose(init.name, init.read_bytes())
    out = {"overview": _overview(head, title, groups, calls)}
    for g in groups:
        if g.units:
            out[g.stem] = _flow(head, g, calls, files, docs, stems, services, service_purpose)
    return out

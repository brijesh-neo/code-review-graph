"""Step flows: one function drawn as the steps it takes, in order, with its decisions and exits.

No model is called. The words come from the code:

* each call to a function of the repository is a step, labelled with the first sentence of
  that function's docstring (or its name in plain words) and its name in small type;
* an ``if`` is a diamond labelled with the docstring of the function its condition calls,
  or with the condition in plain words; ``not`` swaps yes and no;
* a loop is a hexagon whose steps lead back to it; an ``except`` hangs off the steps it
  guards as "on <Error>";
* a ``return`` or ``raise`` of the drawn function is a rounded exit box;
* a called function with steps of its own is drawn as a framed stage, its docstring the
  frame's title, down to *depth* levels and while the diagram stays readable.

Python, JavaScript and TypeScript: JavaScript and TypeScript bodies are read with Tree-sitter
into the same ``ast`` nodes (see ``js_ast``); other languages are not drawn.
"""

from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .change_story import _sentence
from .graph import GraphNode, GraphStore
from .js_ast import GRAMMARS, LANGUAGES, function_defs
from .mermaid import _label

# Diagrams past this many boxes stop opening stages and draw calls as single boxes.
MAX_NODES = 60
# A called function becomes a framed stage only when it has at least this many steps,
# and stays one only while it fits in this many boxes (else it is redrawn one level
# shallower, then as a single box).
_MIN_STAGE_STEPS = 3
_MAX_STAGE_BOXES = 25
_FUNCS = ("Function", "Test")
# A function called from this many places is a utility: a step only inside a condition.
_UTILITY_CALLERS = 6
# A called function opens as a stage only when its body runs at least this many lines.
_STAGE_LINES = 60
_QUESTION_LEN = 60
_ROLE = re.compile(r":[a-z]+:(?=`)")
# Languages whose function bodies can be drawn.
_DRAWN = LANGUAGES | {"python"}

Ends = list[tuple[str, str]]  # open ends of the flow: (node id, label of the next edge)


@dataclass
class _Fn:
    node: GraphNode
    tree: ast.FunctionDef | ast.AsyncFunctionDef
    doc: str
    callees: dict[str, GraphNode] = field(default_factory=dict)


def _in_tests(qualified_name: str) -> bool:
    path = qualified_name.split("::", 1)[0].replace("\\", "/")
    base = path.rsplit("/", 1)[-1]
    return "/tests/" in path or "/test/" in path or base.startswith("test_")


def _words(name: str) -> str:
    """A Python name in plain words: _reconcile_stale_files -> reconcile stale files."""
    name = name.rsplit(".", 1)[-1].strip("_")
    out = []
    for i, ch in enumerate(name):
        if ch.isupper() and i and name[i - 1].islower():
            out.append(" ")
        out.append(" " if ch == "_" else ch.lower() if ch.isupper() and i else ch)
    return " ".join("".join(out).split())


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _short(text: str, limit: int = _QUESTION_LEN) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _calls_in_order(node: ast.AST) -> list[ast.Call]:
    """Calls inside *node* in the order they run: arguments before the call that takes them."""
    out: list[ast.Call] = []

    def visit(n: ast.AST) -> None:
        if isinstance(n, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        for child in ast.iter_child_nodes(n):
            visit(child)
        if isinstance(n, ast.Call):
            out.append(n)

    visit(node)
    return out


class _Flow:
    def __init__(self, store: GraphStore, root: str, depth: int) -> None:
        self.store = store
        self.root = root
        self.depth = depth
        self.out: list[str] = []
        self.count = 0
        self.stack: list[str] = []
        self._fns: dict[str, Optional[_Fn]] = {}
        self._callers: dict[str, int] = {}
        # Names known to hold a constant on the path being drawn (arguments bound to
        # literals by the call, and defaults), so a decided branch draws no diamond.
        self.env: dict[str, object] = {}
        self._files: dict[str, Optional[list]] = {}

    # -- reading functions -------------------------------------------------

    def _defs(self, path: str) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
        """Every function in the file, with the class that holds it ("" at module level)."""
        if path not in self._files:
            full = path if os.path.isabs(path) else os.path.join(self.root, path)
            found: Optional[list] = None
            grammar = GRAMMARS.get(os.path.splitext(path)[1].lower())
            tree: Optional[ast.Module] = None
            if grammar is not None:
                try:
                    found = function_defs(Path(full).read_bytes(), grammar)
                except OSError:
                    found = None
            else:
                try:
                    tree = ast.parse(Path(full).read_bytes())
                except (OSError, SyntaxError, ValueError):
                    tree = None
            if tree is not None:
                defs: list = []

                def visit(node: ast.AST, owner: str) -> None:
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            defs.append((owner, child))
                            visit(child, owner)
                        elif isinstance(child, ast.ClassDef):
                            visit(child, child.name)
                        else:
                            visit(child, owner)

                visit(tree, "")
                found = defs
            self._files[path] = found
        return self._files[path] or []

    def fn(self, node: GraphNode) -> Optional[_Fn]:
        """The parsed body of a stored function (Python, JS or TS), with what it calls by name.

        The function is found by name in the file as it is now, nearest the stored
        line, so a graph a few edits behind still draws the current code.
        """
        if node.qualified_name in self._fns:
            return self._fns[node.qualified_name]
        found: Optional[_Fn] = None
        if node.language in _DRAWN:
            owner = (node.parent_name or "").rsplit(".", 1)[-1]
            defs = [d for o, d in self._defs(node.file_path)
                    if d.name == node.name and (not owner or o == owner)]
            if defs:
                best = min(defs, key=lambda d: abs(d.lineno - (node.line_start or 0)))
                found = _Fn(node, best, _sentence(_ROLE.sub("", ast.get_docstring(best) or "")))
                found.callees = self._callees(node, best)
        self._fns[node.qualified_name] = found
        return found

    def _callees(
        self, node: GraphNode, tree: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> dict[str, GraphNode]:
        """Repository functions *tree* calls, by the name it calls them with.

        The graph's call edges decide first; a name they miss is matched to the one
        function of that name in the same file, else in the whole graph.
        """
        out: dict[str, GraphNode] = {}
        for edge in self.store.get_edges_by_source(node.qualified_name):
            if edge.kind != "CALLS":
                continue
            target = self.store.get_node(edge.target_qualified)
            if target is not None and target.kind in _FUNCS:
                out.setdefault(target.name, target)
        for call in _calls_in_order(tree):
            name = _call_name(call)
            if not name or name in out:
                continue
            cands = [n for n in self.store.get_nodes_by_name(name)
                     if n.kind in _FUNCS and not n.is_test]
            local = [n for n in cands if n.file_path == node.file_path]
            pick = local if local else cands
            if len(pick) == 1:
                out[name] = pick[0]
        return out

    def _label_of(self, node: GraphNode) -> str:  # noqa: D401
        fn = self.fn(node)
        return fn.doc if fn and fn.doc else _cap(_words(node.name))

    def _fan_in(self, node: GraphNode) -> int:
        qn = node.qualified_name
        if qn not in self._callers:
            self._callers[qn] = len({
                e.source_qualified for e in self.store.get_edges_by_target(qn)
                if e.kind == "CALLS" and not _in_tests(e.source_qualified)
            })
        return self._callers[qn]

    def _worth_a_step(self, node: GraphNode) -> bool:
        """Leave out utilities and tiny helpers with no docstring: boxes, not meaning."""
        fn = self.fn(node)
        if fn is None:
            return self._fan_in(node) < _UTILITY_CALLERS
        if self._fan_in(node) >= _UTILITY_CALLERS and not self._is_stage(fn):
            return False
        return bool(fn.doc) or len(fn.tree.body) >= 3

    def _is_stage(self, fn: _Fn) -> bool:
        """Big enough to open as a stage, or a thin wrapper around its private twin."""
        tree = fn.tree
        if (tree.end_lineno or tree.lineno) - tree.lineno >= _STAGE_LINES:
            return True
        twin = fn.callees.get("_" + fn.node.name)
        twin_fn = self.fn(twin) if twin is not None else None
        return twin_fn is not None and self._is_stage(twin_fn)

    # -- writing Mermaid ---------------------------------------------------

    def _id(self) -> str:
        self.count += 1
        return f"n{self.count}"

    def _line(self, indent: str, text: str) -> None:
        self.out.append(indent + text)

    def _join(self, ends: Ends, target: str, indent: str) -> None:
        for src, label in ends:
            arrow = f'-->|"{_label(label)}"|' if label else "-->"
            self._line(indent, f"{src} {arrow} {target}")

    def _mark(self) -> tuple[int, int]:
        return len(self.out), self.count

    def _rollback(self, mark: tuple[int, int]) -> None:
        del self.out[mark[0]:]
        self.count = mark[1]

    # -- statements ----------------------------------------------------------

    def walk(self, fn: _Fn, stmts: list[ast.stmt], ends: Ends, level: int, indent: str,
             entry: bool) -> Ends:
        for st in stmts:
            if not ends:
                break  # nothing after a return or raise runs
            ends = self.visit(fn, st, ends, level, indent, entry)
        return ends

    def visit(self, fn: _Fn, st: ast.stmt, ends: Ends, level: int, indent: str,
              entry: bool) -> Ends:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return ends
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            return ends  # docstring
        if isinstance(st, ast.If):
            return self._if(fn, st, ends, level, indent, entry)
        if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
            return self._loop(fn, st, ends, level, indent, entry)
        if isinstance(st, ast.Try) or type(st).__name__ == "TryStar":
            return self._try(fn, st, ends, level, indent, entry)
        if isinstance(st, (ast.With, ast.AsyncWith)):
            for item in st.items:
                ends = self._calls(fn, item.context_expr, ends, level, indent)
            return self.walk(fn, st.body, ends, level, indent, entry)
        if isinstance(st, ast.Return):
            if st.value is not None:
                ends = self._calls(fn, st.value, ends, level, indent)
            if not entry:
                return ends  # back to the caller's next step
            return self._exit(_exit_text(st.value), ends, indent, stop=False)
        if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            self._assign(st)
        if isinstance(st, ast.Raise):
            ends = self._calls(fn, st.exc, ends, level, indent) if st.exc else ends
            return self._exit("Fail: " + _raised(st.exc), ends, indent, stop=True)
        return self._calls(fn, st, ends, level, indent)

    def _assign(self, st: ast.Assign | ast.AnnAssign | ast.AugAssign) -> None:
        targets = st.targets if isinstance(st, ast.Assign) else [st.target]
        value = st.value
        for target in targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name) and name.id in self.env:
                    del self.env[name.id]
            if (isinstance(target, ast.Name) and isinstance(value, ast.Constant)
                    and not isinstance(st, ast.AugAssign)):
                self.env[target.id] = value.value

    def _exit(self, text: str, ends: Ends, indent: str, stop: bool) -> Ends:
        nid = self._id()
        cls = ":::stop" if stop else ":::done"
        self._line(indent, f'{nid}(["{_label(text)}"]){cls}')
        self._join(ends, nid, indent)
        return []

    def _calls(self, fn: _Fn, node: ast.AST, ends: Ends, level: int, indent: str) -> Ends:
        seen: set[str] = set()
        for call in _calls_in_order(node):
            target = fn.callees.get(_call_name(call))
            if target is None or target.qualified_name in seen:
                continue
            seen.add(target.qualified_name)
            if not self._worth_a_step(target):
                continue
            ends = self._step(target, ends, level, indent, call)
        return ends

    def _step(self, target: GraphNode, ends: Ends, level: int, indent: str,
              call: Optional[ast.Call] = None) -> Ends:
        callee = self.fn(target)
        shown = target
        twin = self._twin(callee) if callee is not None else None
        if twin is not None:
            callee, target = twin, twin.node  # a thin wrapper: draw what it wraps
        if (callee is not None and level < self.depth and self.count < MAX_NODES
                and target.qualified_name not in self.stack and self._is_stage(callee)):
            for limit in (self.depth, level + 1):
                stage = self._stage(callee, target, shown, ends, level, indent, call, limit)
                if stage is not None:
                    return stage
        nid = self._id()
        self._line(indent, f'{nid}[["{_label(self._label_of(shown))}<br/>'
                           f'<small>{_label(shown.name)}</small>"]]:::step')
        self._join(ends, nid, indent)
        return [(nid, "")]

    def _twin(self, fn: _Fn) -> Optional[_Fn]:
        """The private function a short public one only wraps (full_build -> _full_build)."""
        tree = fn.tree
        if (tree.end_lineno or tree.lineno) - tree.lineno >= _STAGE_LINES:
            return None
        twin = fn.callees.get("_" + fn.node.name)
        return self.fn(twin) if twin is not None else None

    def _stage(self, callee: _Fn, target: GraphNode, shown: GraphNode, ends: Ends, level: int,
               indent: str, call: Optional[ast.Call], limit: int) -> Optional[Ends]:
        """Draw *callee* framed, its steps inside; None (nothing drawn) if it will not fit."""
        depth, self.depth = self.depth, limit
        try:
            mark = self._mark()
            sid = self._id()
            shown_fn = self.fn(shown)
            title = (shown_fn.doc if shown_fn else "") or callee.doc or _cap(_words(shown.name))
            self._line(indent, f'subgraph {sid}["<b>{_label(title)}</b> '
                               f'<small>{_label(shown.name)}</small>"]')
            self._line(indent + "  ", "direction TB")
            first = self.count
            self.stack.append(target.qualified_name)
            outer_env, self.env = self.env, _bind(callee.tree, call)
            inner = self.walk(callee, callee.tree.body, [("", "")], level + 1, indent + "  ",
                              entry=False)
            self.env = outer_env
            self.stack.pop()
            if _MIN_STAGE_STEPS <= self.count - first <= _MAX_STAGE_BOXES:
                self._line(indent, "end")
                # The stage's first box takes the edges from before the stage.
                head = self._first_after(mark[0])
                self._retarget(mark[0], head, ends, indent)
                return [(src, label) for src, label in inner if src] or [(sid, "")]
            self._rollback(mark)
            return None
        finally:
            self.depth = depth

    def _first_after(self, start: int) -> str:
        for text in self.out[start + 2:]:
            text = text.strip()
            if text.startswith("n") and ("[" in text or "{" in text or "(" in text):
                return text.split("[", 1)[0].split("{", 1)[0].split("(", 1)[0]
        return ""

    def _retarget(self, start: int, head: str, ends: Ends, indent: str) -> None:
        """Edges the stage drew from its placeholder start now come from *ends*."""
        kept: list[str] = []
        for text in self.out[start:]:
            stripped = text.strip()
            if stripped.startswith("--") or stripped.startswith(" --"):
                # "" --> x : an edge from the stage's start; replace it with real ones.
                continue
            kept.append(text)
        del self.out[start:]
        self.out.extend(kept)
        if head:
            self._join(ends, head, indent)

    def _if(self, fn: _Fn, st: ast.If, ends: Ends, level: int, indent: str,
            entry: bool) -> Ends:
        decided = _truth(st.test, self.env)
        if decided is not None:
            return self.walk(fn, st.body if decided else st.orelse, ends, level, indent, entry)
        question, negated, asked = _question(st.test, fn.callees, self)
        # Calls in the condition that the question does not already name are steps.
        ends = self._calls_except(fn, st.test, asked, ends, level, indent)
        mark = self._mark()
        did = self._id()
        self._line(indent, f'{did}{{"{_label(question)}"}}:::check')
        self._join(ends, did, indent)
        yes, no = ("no", "yes") if negated else ("yes", "no")
        drawn = self.count
        before = dict(self.env)
        body = self.walk(fn, st.body, [(did, yes)], level, indent, entry)
        after_body, self.env = self.env, dict(before)
        orelse = self.walk(fn, st.orelse, [(did, no)], level, indent, entry)
        self.env = {k: v for k, v in self.env.items()
                    if k in after_body and after_body[k] == v}
        if self.count == drawn:
            self._rollback(mark)  # neither branch does anything worth a box
            return ends
        return body + orelse

    def _calls_except(self, fn: _Fn, node: ast.AST, skip: str, ends: Ends, level: int,
                      indent: str) -> Ends:
        for call in _calls_in_order(node):
            target = fn.callees.get(_call_name(call))
            if target is None or target.qualified_name == skip:
                continue
            if self._worth_a_step(target):
                ends = self._step(target, ends, level, indent, call)
        return ends

    def _loop(self, fn: _Fn, st: ast.For | ast.AsyncFor | ast.While, ends: Ends, level: int,
              indent: str, entry: bool) -> Ends:
        if isinstance(st, ast.While):
            text = "While " + _plain(st.test)
            ends = self._calls(fn, st.test, ends, level, indent)
        else:
            text = f"For each {_plain(st.target)} in {_plain(st.iter)}"
            ends = self._calls(fn, st.iter, ends, level, indent)
        mark = self._mark()
        lid = self._id()
        self._line(indent, f'{lid}{{{{"{_label(_short(text))}"}}}}:::loop')
        self._join(ends, lid, indent)
        drawn = self.count
        body = self.walk(fn, st.body, [(lid, "")], level, indent, entry)
        if self.count == drawn:
            self._rollback(mark)
            return self.walk(fn, st.orelse, ends, level, indent, entry)
        for src, label in body:
            if src != lid:
                self._line(indent, f'{src} -.->|"next"| {lid}')
        return self.walk(fn, st.orelse, [(lid, "done")], level, indent, entry)

    def _try(self, fn: _Fn, st: ast.stmt, ends: Ends, level: int, indent: str,
             entry: bool) -> Ends:
        start = self.count
        body = self.walk(fn, st.body, ends, level, indent, entry)  # type: ignore[attr-defined]
        guard = f"n{start + 1}" if self.count > start else (ends[0][0] if ends else "")
        out = self.walk(fn, st.orelse, body, level, indent, entry)  # type: ignore[attr-defined]
        for handler in st.handlers:  # type: ignore[attr-defined]
            label = "on " + (_plain(handler.type) if handler.type is not None else "error")
            if not guard:
                continue
            drawn = self.count
            mark = self._mark()
            h_ends = self.walk(fn, handler.body, [(guard, label)], level, indent, entry)
            if self.count == drawn:
                self._rollback(mark)
                continue
            out += h_ends
        final = getattr(st, "finalbody", [])
        return self.walk(fn, final, out, level, indent, entry) if final else out


# ---------------------------------------------------------------------------
# Words for conditions and exits


def _plain(node: Optional[ast.AST]) -> str:
    """An expression in plain words: names spaced out, calls without their arguments."""
    if node is None:
        return ""
    if isinstance(node, ast.Name):
        return _words(node.id)
    if isinstance(node, ast.Attribute):
        return _words(node.attr)
    if isinstance(node, ast.Call):
        name = _call_name(node)
        if name in ("getattr", "hasattr") and len(node.args) >= 2:
            return _plain(node.args[1]).strip("'")
        if name in ("len", "bool", "any", "all", "str", "int") and node.args:
            return _plain(node.args[0])
        return _words(name) or "call"
    if isinstance(node, ast.Tuple):
        return ", ".join(_plain(e) for e in node.elts)
    if isinstance(node, ast.Constant):
        return repr(node.value) if isinstance(node.value, str) else str(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "not " + _plain(node.operand)
    if isinstance(node, ast.BoolOp):
        joiner = " and " if isinstance(node.op, ast.And) else " or "
        return joiner.join(_plain(v) for v in node.values)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        op, right = node.ops[0], node.comparators[0]
        left = _plain(node.left)
        if isinstance(right, ast.Constant) and right.value is None:
            return f"no {left}" if isinstance(op, ast.Is) else f"{left} set"
        if isinstance(op, (ast.In, ast.NotIn)):
            word = "in" if isinstance(op, ast.In) else "not in"
            return f"{left} {word} {_plain(right)}"
        try:
            sym = ast.unparse(ast.Compare(ast.Name("a"), [op], [ast.Name("b")]))[2:-2]
        except (ValueError, AttributeError):
            sym = "vs"
        return f"{left} {sym} {_plain(right)}"
    if isinstance(node, ast.Subscript):
        return _plain(node.value)
    if isinstance(node, (ast.List, ast.Set)):
        return "list"
    return "value"


_ASKING = ("return whether ", "returns whether ", "check whether ", "check if ",
           "whether ", "true if ", "true when ", "is ")


def _ask(doc: str) -> str:
    """A docstring that asks a yes/no question, as that question; else ""."""
    low = doc.lower()
    for lead in _ASKING:
        if low.startswith(lead):
            return doc[len(lead) if lead != "is " else 0:].rstrip("?.")
    return ""


def _question(test: ast.expr, callees: dict[str, GraphNode], flow: _Flow
              ) -> tuple[str, bool, str]:
    """A diamond's text, whether yes and no swap, and the function it names (if any)."""
    negated = False
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        test, negated = test.operand, True
    if isinstance(test, ast.Call):
        target = callees.get(_call_name(test))
        if target is not None:
            fn = flow.fn(target)
            ask = _ask(fn.doc) if fn is not None else ""
            if ask:
                return _short(_cap(ask)) + "?", negated, target.qualified_name
            return _cap(_short(_words(target.name))) + "?", negated, target.qualified_name
    return _cap(_short(_plain(test))) + "?", negated, ""


def _bind(tree: ast.FunctionDef | ast.AsyncFunctionDef, call: Optional[ast.Call]
          ) -> dict[str, object]:
    """Parameters of *tree* the call pins to a literal, defaults included."""
    args = tree.args
    positional = [a.arg for a in args.posonlyargs + args.args]
    env: dict[str, object] = {}
    spread = call is not None and (
        any(k.arg is None for k in call.keywords)
        or any(isinstance(a, ast.Starred) for a in call.args)
    )
    if not spread:
        defaults = args.defaults
        for name, default in zip(positional[len(positional) - len(defaults):], defaults):
            if isinstance(default, ast.Constant):
                env[name] = default.value
        for kw, default in zip(args.kwonlyargs, args.kw_defaults):
            if isinstance(default, ast.Constant):
                env[kw.arg] = default.value
    if call is None:
        return env
    is_method = bool(positional) and positional[0] in ("self", "cls")
    for name in positional[1 if is_method else 0:][: len(call.args)]:
        env.pop(name, None)
    for value, name in zip(call.args, positional[1 if is_method else 0:]):
        if isinstance(value, ast.Constant):
            env[name] = value.value
    for given in call.keywords:
        if given.arg is None:
            continue
        if isinstance(given.value, ast.Constant):
            env[given.arg] = given.value.value
        else:
            env.pop(given.arg, None)
    return env


def _truth(test: ast.expr, env: dict[str, object]) -> Optional[bool]:
    """The value of a condition when the known constants decide it, else None."""
    if isinstance(test, ast.Constant):
        return bool(test.value)
    if isinstance(test, ast.Name):
        return bool(env[test.id]) if test.id in env else None
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        inner = _truth(test.operand, env)
        return None if inner is None else not inner
    if isinstance(test, ast.BoolOp):
        values = [_truth(v, env) for v in test.values]
        if isinstance(test.op, ast.And):
            if False in values:
                return False
            return True if all(v is True for v in values) else None
        if True in values:
            return True
        return False if all(v is False for v in values) else None
    if (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.left, ast.Name) and test.left.id in env
            and isinstance(test.comparators[0], ast.Constant)):
        left, right, op = env[test.left.id], test.comparators[0].value, test.ops[0]
        if isinstance(op, (ast.Eq, ast.Is)):
            return left == right if isinstance(op, ast.Eq) else left is right
        if isinstance(op, (ast.NotEq, ast.IsNot)):
            return left != right if isinstance(op, ast.NotEq) else left is not right
    return None


def _exit_text(value: Optional[ast.expr]) -> str:
    if value is None or (isinstance(value, ast.Constant) and value.value is None):
        return "Done"
    if isinstance(value, ast.Dict):
        for key, val in zip(value.keys, value.values):
            if (isinstance(key, ast.Constant) and key.value == "status"
                    and isinstance(val, ast.Constant)):
                return "Return: " + str(val.value)
        return "Return result"
    if isinstance(value, ast.Constant):
        return f"Return {value.value!r}"
    return "Return " + _short(_plain(value), 40)


def _raised(exc: Optional[ast.expr]) -> str:
    if isinstance(exc, ast.Call):
        return _call_name(exc) or "error"
    return _plain(exc) or "error"


# ---------------------------------------------------------------------------


def find_function(store: GraphStore, name: str) -> list[GraphNode]:
    """Stored functions that can be drawn, called *name* or whose qualified name ends with it."""
    exact = store.get_node(name)
    if exact is not None and exact.kind in _FUNCS:
        return [exact]
    short = name.rsplit(".", 1)[-1]
    nodes = [n for n in store.get_nodes_by_name(short)
             if n.kind in _FUNCS and n.language in _DRAWN and not n.is_test]
    if "." in name:
        nodes = [n for n in nodes if n.qualified_name.endswith(name)
                 or n.qualified_name.endswith(name.replace(".", "::"))]
    return nodes


def step_flow(store: GraphStore, repo_root: str, node: GraphNode, depth: int = 1) -> str:
    """The Mermaid flowchart of the steps *node* takes, opening called functions as stages."""
    flow = _Flow(store, repo_root, depth)
    fn = flow.fn(node)
    if fn is None:
        raise ValueError(f"{node.name} is not a Python, JavaScript or TypeScript function "
                         "this command can read")
    start = flow._id()
    title = fn.doc or _cap(_words(node.name))
    flow._line("  ", f'{start}(["<b>{_label(node.name)}</b><br/><small>{_label(title)}</small>"])'
                     ":::start")
    flow.stack.append(node.qualified_name)
    ends = flow.walk(fn, fn.tree.body, [(start, "")], 0, "  ", entry=True)
    if ends:
        flow._exit("Done", ends, "  ", stop=False)
    return "\n".join([
        "---",
        f'title: "{_label("Steps of " + node.name)}"',
        "---",
        "flowchart TD",
        *flow.out,
        "  classDef start fill:#ddf4ff,stroke:#0969da",
        "  classDef done fill:#dafbe1,stroke:#1a7f37",
        "  classDef stop fill:#ffebe9,stroke:#cf222e",
        "",
    ])

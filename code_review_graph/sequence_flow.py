"""The sequence diagram of one Python, JavaScript or TypeScript function.

Which components it calls, in order.

Built from the source and the stored graph, with no AI. Each module is a component
(a lifeline), grouped in boxes by service (its folder). A call from one function into
another is an arrow labelled by the callee's docstring, followed by the callee's own
calls (nested up to *depth* functions), then a dashed return arrow. Branches the
call's literals do not decide become `alt` / `opt` blocks, loops `loop` blocks,
exception handlers `opt on Error`, and raises a note. The same filters as the step
diagram leave out utilities and tiny helpers.
"""

from __future__ import annotations

import ast
import os
import re
from typing import Optional

from .graph import GraphNode, GraphStore
from .mermaid import service_of
from .step_flow import (
    _bind,
    _call_name,
    _calls_in_order,
    _Flow,
    _Fn,
    _plain,
    _question,
    _short,
    _truth,
)

# Arrows drawn at most; past it, callees are drawn as one arrow without their calls.
MAX_ARROWS = 70
_TEXT = 48
# Calls followed inside one component (drawn as no arrow) between two arrows.
_HOPS = 3
# A called component's own calls are drawn only while they fit in this many arrows.
_MAX_INNER = 12
_UNSAFE = re.compile(r"[;#\n\r]+")


def _text(s: str, n: int = _TEXT) -> str:
    return _UNSAFE.sub(" ", _short(s, n)).strip()


class _Seq(_Flow):
    def __init__(self, store: GraphStore, root: str, depth: int) -> None:
        super().__init__(store, root, depth)
        self.ids: dict[str, str] = {}  # component (relative module path) -> participant id
        self.arrows = 0
        self.expanded: set[str] = set()  # functions whose calls are already drawn once
        self.hops = 0  # calls followed inside one component, below the current arrow

    def _comp(self, node: GraphNode) -> str:
        path = node.file_path
        rel = os.path.relpath(path, self.root) if os.path.isabs(path) else path
        rel = rel.replace(os.sep, "/")
        if rel not in self.ids:
            self.ids[rel] = f"p{len(self.ids) + 1}"
        return self.ids[rel]

    def _mark2(self) -> tuple[int, int]:
        return len(self.out), self.arrows

    def _back(self, mark: tuple[int, int]) -> None:
        del self.out[mark[0]:]
        self.arrows = mark[1]

    # -- statements: each returns True when the block ends there (return/raise) --

    def block(self, fn: _Fn, stmts: list[ast.stmt], me: str, level: int, ind: str) -> bool:
        for st in stmts:
            if self.stmt(fn, st, me, level, ind):
                return True
        return False

    def stmt(self, fn: _Fn, st: ast.stmt, me: str, level: int, ind: str) -> bool:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return False
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            return False
        if isinstance(st, ast.If):
            return self._alt(fn, st, me, level, ind)
        if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
            if isinstance(st, ast.While):
                text, head = "while " + _plain(st.test), st.test
            else:
                text, head = f"for each {_plain(st.target)} in {_plain(st.iter)}", st.iter
            self.calls(fn, head, me, level, ind)
            self._wrap(f"loop {_text(text)}", lambda: self.block(fn, st.body, me, level,
                                                                  ind + "  "), ind)
            self.block(fn, st.orelse, me, level, ind)
            return False
        if isinstance(st, ast.Try) or type(st).__name__ == "TryStar":
            ended = self.block(fn, st.body, me, level, ind)  # type: ignore[attr-defined]
            for h in st.handlers:  # type: ignore[attr-defined]
                label = "on " + (_plain(h.type) if h.type is not None else "error")
                self._wrap(f"opt {_text(label)}",
                           lambda h=h: self.block(fn, h.body, me, level, ind + "  "), ind)
            if not ended:
                ended = self.block(fn, st.orelse, me, level, ind)  # type: ignore[attr-defined]
            final = getattr(st, "finalbody", [])
            return self.block(fn, final, me, level, ind) or ended
        if isinstance(st, (ast.With, ast.AsyncWith)):
            for item in st.items:
                self.calls(fn, item.context_expr, me, level, ind)
            return self.block(fn, st.body, me, level, ind)
        if isinstance(st, ast.Return):
            if st.value is not None:
                self.calls(fn, st.value, me, level, ind)
            return True
        if isinstance(st, ast.Raise):
            if st.exc is not None:
                self.calls(fn, st.exc, me, level, ind)
            if level == 1:  # a raise deep in a callee is its detail, not this diagram's
                from .step_flow import _raised
                self.out.append(f"{ind}Note over {me}: Fail: {_text(_raised(st.exc))}")
            return True
        if isinstance(st, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            self._assign(st)
        self.calls(fn, st, me, level, ind)
        return False

    def _wrap(self, head: str, body, ind: str) -> bool:
        """Draw *body* inside a block; nothing at all when it draws no arrow."""
        mark = self._mark2()
        self.out.append(ind + head)
        before = self.arrows
        ended = body()
        if self.arrows == before:
            self._back(mark)
            return False
        self.out.append(ind + "end")
        return ended

    def _alt(self, fn: _Fn, st: ast.If, me: str, level: int, ind: str) -> bool:
        decided = _truth(st.test, self.env)
        if decided is not None:
            return self.block(fn, st.body if decided else st.orelse, me, level, ind)
        question, negated, asked = _question(st.test, fn.callees, self)
        for call in _calls_in_order(st.test):
            target = fn.callees.get(_call_name(call))
            if target is not None and target.qualified_name != asked:
                self.call(fn, target, call, me, level, ind)
        yes, no = ("no", "yes") if negated else ("yes", "no")
        mark = self._mark2()
        self.out.append(f"{ind}alt {_text(question)} {yes}")
        start = self.arrows
        before = dict(self.env)
        body_ended = self.block(fn, st.body, me, level, ind + "  ")
        after_body, self.env = self.env, dict(before)
        body_drew = self.arrows > start
        else_mark = self._mark2()
        self.out.append(f"{ind}else {no}")
        start = self.arrows
        else_ended = self.block(fn, st.orelse, me, level, ind + "  ")
        else_drew = self.arrows > start
        self.env = {k: v for k, v in self.env.items() if after_body.get(k, object()) == v}
        if not body_drew and not else_drew:
            self._back(mark)
            return False
        if not else_drew:
            self._back(else_mark)
            self.out[mark[0]] = f"{ind}opt {_text(question)} {yes}"
        elif not body_drew:
            # Only the else branch does something: one opt block for it.
            inner = self.out[else_mark[0] + 1:]
            self._back(mark)
            self.out.append(f"{ind}opt {_text(question)} {no}")
            self.out.extend(inner)
            self.arrows = else_mark[1] + (self.arrows - else_mark[1])
        self.out.append(ind + "end")
        return body_ended and else_ended

    # -- calls -------------------------------------------------------------

    def calls(self, fn: _Fn, node: ast.AST, me: str, level: int, ind: str) -> None:
        seen: set[str] = set()
        for call in _calls_in_order(node):
            target = fn.callees.get(_call_name(call))
            if target is None or target.qualified_name in seen:
                continue
            seen.add(target.qualified_name)
            self.call(fn, target, call, me, level, ind)

    def call(self, fn: _Fn, target: GraphNode, call: Optional[ast.Call], me: str, level: int,
             ind: str) -> None:
        if not self._worth_a_step(target):
            return
        callee = self.fn(target)
        shown = target
        twin = self._twin(callee) if callee is not None else None
        if twin is not None:
            callee, target = twin, twin.node
        them = self._comp(target)
        qn = target.qualified_name
        if them == me:
            # Inside one component: no arrow, follow it for the calls it sends out.
            if (callee is not None and qn not in self.stack and qn not in self.expanded
                    and self.hops < _HOPS and self.arrows < MAX_ARROWS):
                self.expanded.add(qn)
                self.hops += 1
                self._into(callee, call, them, level, ind)
                self.hops -= 1
            return
        label = _text(self._label_of(shown), _TEXT)
        self.out.append(f"{ind}{me}->>{them}: {label} ({shown.name})")
        self.arrows += 1
        if (callee is not None and level < self.depth and self.arrows < MAX_ARROWS
                and qn not in self.stack and qn not in self.expanded):
            self.expanded.add(qn)
            hops, self.hops = self.hops, 0
            mark = self._mark2()
            self._into(callee, call, them, level + 1, ind)
            if self.arrows - mark[1] > _MAX_INNER:
                self._back(mark)  # too busy to open here: the one arrow stands for it
            self.hops = hops
        back = _returns(callee) if callee is not None else ""
        if back:
            self.out.append(f"{ind}{them}-->>{me}: {_text(back, 30)}")

    def _into(self, callee: _Fn, call: Optional[ast.Call], me: str, level: int,
              ind: str) -> None:
        self.stack.append(callee.node.qualified_name)
        outer, self.env = self.env, _bind(callee.tree, call)
        self.block(callee, callee.tree.body, me, level, ind)
        self.env = outer
        self.stack.pop()


def _returns(fn: _Fn) -> str:
    """What the function hands back, in words from its last return with a value."""
    last = ""
    for node in ast.walk(fn.tree):
        if isinstance(node, ast.Return) and node.value is not None:
            value = node.value
            if isinstance(value, ast.Constant):
                continue  # None, True, 0, "": not worth an arrow back
            if isinstance(value, ast.Dict):
                last = "result"
            elif isinstance(value, (ast.Name, ast.Attribute, ast.Tuple)):
                last = _plain(value)
    return last


def sequence_flow(store: GraphStore, repo_root: str, node: GraphNode, depth: int = 3) -> str:
    """The Mermaid sequence diagram of the calls *node* makes across components."""
    seq = _Seq(store, repo_root, depth)
    fn = seq.fn(node)
    if fn is None:
        raise ValueError(f"{node.name} is not a Python, JavaScript or TypeScript function "
                         "this checkout can read")
    seq.stack.append(node.qualified_name)
    me = seq._comp(node)
    seq.out.append(f"caller->>{me}: {_text(fn.doc or node.name)} ({node.name})")
    seq.block(fn, fn.tree.body, me, 1, "")
    # Participants, grouped by service in order of first appearance.
    by_service: dict[str, list[tuple[str, str]]] = {}
    used = " ".join(seq.out)
    for rel, pid in seq.ids.items():
        if not re.search(rf"\b{pid}\b", used):
            continue
        by_service.setdefault(service_of(rel), []).append((rel, pid))
    head = ["---", f'title: "Sequence of {node.name}"', "---", "sequenceDiagram",
            "  autonumber", "  actor caller as Caller"]
    for svc, members in by_service.items():
        head.append(f"  box rgb(246,248,250) {_text(svc)}")
        for rel, pid in members:
            head.append(f"    participant {pid} as {_text(rel.rsplit('/', 1)[-1])}")
        head.append("  end")
    return "\n".join(head + ["  " + line for line in seq.out]) + "\n"

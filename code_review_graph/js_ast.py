"""JavaScript and TypeScript functions read into Python ``ast`` nodes, for the diagrams.

The diagrams walk a function's statements in order with Python's ``ast``. Here a
Tree-sitter tree of a .js, .jsx, .ts or .tsx file is translated into the same node
types, so the same walkers draw JavaScript and TypeScript:

* ``if``/``else`` and ``switch`` become ``ast.If``; ``for...of``/``for...in`` become
  ``ast.For``; ``for(;;)``, ``while`` and ``do`` become ``ast.While``;
* ``try``/``catch``/``finally`` becomes ``ast.Try``; ``throw`` becomes ``ast.Raise``;
* a JSDoc comment (``/** ... */``) right above a function becomes its docstring.

Arrow functions and function expressions inside a body are left closed, as Python
lambdas are: calls inside callbacks are not steps of the function that passes them.
"""

from __future__ import annotations

import ast
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)

# File extension -> Tree-sitter grammar.
GRAMMARS = {
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".mts": "typescript", ".cts": "typescript", ".tsx": "tsx",
}
LANGUAGES = frozenset({"javascript", "typescript", "tsx"})

_FUNCTION_VALUES = ("arrow_function", "function_expression", "function",
                    "generator_function")
_COMPARE = {
    "==": ast.Eq, "===": ast.Eq, "!=": ast.NotEq, "!==": ast.NotEq, "<": ast.Lt,
    "<=": ast.LtE, ">": ast.Gt, ">=": ast.GtE, "in": ast.In, "instanceof": ast.Is,
}
_ARITH = {
    "+": ast.Add, "-": ast.Sub, "*": ast.Mult, "/": ast.Div, "%": ast.Mod, "**": ast.Pow,
    "&": ast.BitAnd, "|": ast.BitOr, "^": ast.BitXor, "<<": ast.LShift, ">>": ast.RShift,
    ">>>": ast.RShift, "??": ast.BitOr,
}
# Wrappers that only add types or grouping: read through to what they hold.
_THROUGH = ("parenthesized_expression", "as_expression", "satisfies_expression",
            "non_null_expression", "type_assertion", "spread_element")
_JSDOC_TAG = re.compile(r"^\s*@")
_parsers: dict[str, Any] = {}


def _parser(grammar: str) -> Any:
    if grammar not in _parsers:
        try:
            from tree_sitter_language_pack import get_parser
            _parsers[grammar] = get_parser(grammar)  # type: ignore[arg-type]
        except (ImportError, LookupError, ValueError) as exc:
            logger.warning("No %s grammar for diagrams: %s", grammar, exc)
            _parsers[grammar] = None
    return _parsers[grammar]


def _text(node: Any) -> str:
    return node.text.decode("utf-8", "replace") if node is not None else ""


def _named(node: Any) -> list:
    return [c for c in node.named_children if c.type != "comment"]


def _loc(tree: ast.AST, ts: Any) -> Any:
    """Give *tree* the line and column of the Tree-sitter node it came from."""
    tree.lineno, tree.col_offset = ts.start_point[0] + 1, ts.start_point[1]  # type: ignore[attr-defined]
    tree.end_lineno, tree.end_col_offset = ts.end_point[0] + 1, ts.end_point[1]  # type: ignore[attr-defined]
    return tree


def _jsdoc(node: Any) -> str:
    """The JSDoc comment right above *node* (or above the export or declaration holding it)."""
    seen = node
    while seen is not None:
        prev = seen.prev_named_sibling
        if prev is not None and prev.type == "comment":
            raw = _text(prev)
            if raw.startswith("/**"):
                lines = []
                for line in raw[3:-2].splitlines():
                    line = line.strip().lstrip("*").strip()
                    if _JSDOC_TAG.match(line):
                        break
                    lines.append(line)
                return "\n".join(lines).strip()
            return ""
        parent = seen.parent
        if parent is None or parent.type not in (
            "export_statement", "lexical_declaration", "variable_declaration",
            "variable_declarator", "public_field_definition", "field_definition",
            "pair", "assignment_expression", "expression_statement",
        ):
            return ""
        seen = parent
    return ""


class _Reader:
    """One file's Tree-sitter nodes translated into Python ``ast`` nodes."""

    # -- expressions ---------------------------------------------------------

    def expr(self, n: Any) -> ast.expr:
        if n is None:
            return ast.Constant(value=None)
        return _loc(self._expr(n), n)

    def _expr(self, n: Any) -> ast.expr:
        t = n.type
        if t in _THROUGH:
            inner = _named(n)
            return self.expr(inner[0]) if inner else ast.Constant(value=None)
        if t in ("identifier", "this", "super", "property_identifier",
                 "shorthand_property_identifier", "private_property_identifier",
                 "type_identifier"):
            return ast.Name(id=_text(n).lstrip("#"), ctx=ast.Load())
        if t == "undefined" or t == "null":
            return ast.Constant(value=None)
        if t in ("true", "false"):
            return ast.Constant(value=(t == "true"))
        if t == "number":
            raw = _text(n).replace("_", "")
            try:
                return ast.Constant(value=float(raw) if "." in raw else int(raw, 0))
            except ValueError:
                return ast.Constant(value=raw)
        if t == "string":
            return ast.Constant(value=_text(n)[1:-1])
        if t == "template_string":
            subs = [self.expr(_named(s)[0]) for s in n.named_children
                    if s.type == "template_substitution" and _named(s)]
            if not subs:
                return ast.Constant(value=_text(n)[1:-1])
            return ast.JoinedStr(values=[ast.FormattedValue(value=v, conversion=-1)
                                         for v in subs])
        if t == "member_expression":
            obj = self.expr(n.child_by_field_name("object"))
            prop = n.child_by_field_name("property")
            return ast.Attribute(value=obj, attr=_text(prop).lstrip("#"), ctx=ast.Load())
        if t == "subscript_expression":
            return ast.Subscript(value=self.expr(n.child_by_field_name("object")),
                                 slice=self.expr(n.child_by_field_name("index")),
                                 ctx=ast.Load())
        if t in ("call_expression", "new_expression"):
            func = n.child_by_field_name("function") or n.child_by_field_name("constructor")
            args = n.child_by_field_name("arguments")
            if func is not None and func.type == "import":
                func_ast: ast.expr = ast.Name(id="import", ctx=ast.Load())
            else:
                func_ast = self.expr(func)
            arg_list = []
            if args is not None and args.type == "arguments":
                arg_list = [self.expr(a) for a in _named(args)]
            elif args is not None:  # a tagged template
                arg_list = [self.expr(args)]
            return ast.Call(func=func_ast, args=arg_list, keywords=[])
        if t == "await_expression":
            inner = _named(n)
            return ast.Await(value=self.expr(inner[0]) if inner else ast.Constant(value=None))
        if t == "yield_expression":
            inner = _named(n)
            return ast.Yield(value=self.expr(inner[0]) if inner else None)
        if t == "unary_expression":
            op = _text(n.child_by_field_name("operator"))
            arg = self.expr(n.child_by_field_name("argument"))
            if op == "!":
                return ast.UnaryOp(op=ast.Not(), operand=arg)
            if op == "-":
                return ast.UnaryOp(op=ast.USub(), operand=arg)
            if op == "typeof":
                return ast.Call(func=ast.Name(id="typeof", ctx=ast.Load()), args=[arg],
                                keywords=[])
            return arg
        if t == "binary_expression":
            op = _text(n.child_by_field_name("operator"))
            left = self.expr(n.child_by_field_name("left"))
            right = self.expr(n.child_by_field_name("right"))
            if op in ("&&", "||"):
                return ast.BoolOp(op=ast.And() if op == "&&" else ast.Or(),
                                  values=[left, right])
            if op in _COMPARE:
                return ast.Compare(left=left, ops=[_COMPARE[op]()], comparators=[right])
            return ast.BinOp(left=left, op=_ARITH.get(op, ast.Add)(), right=right)
        if t == "ternary_expression":
            return ast.IfExp(test=self.expr(n.child_by_field_name("condition")),
                             body=self.expr(n.child_by_field_name("consequence")),
                             orelse=self.expr(n.child_by_field_name("alternative")))
        if t in _FUNCTION_VALUES:
            return ast.Lambda(args=self.params(n), body=ast.Constant(value=None))
        if t == "array":
            return ast.List(elts=[self.expr(c) for c in _named(n)], ctx=ast.Load())
        if t == "object":
            keys: list[Optional[ast.expr]] = []
            values: list[ast.expr] = []
            for c in _named(n):
                if c.type == "pair":
                    keys.append(self.expr(c.child_by_field_name("key")))
                    values.append(self.expr(c.child_by_field_name("value")))
                elif c.type == "spread_element":
                    keys.append(None)
                    values.append(self.expr(c))
                else:
                    keys.append(ast.Constant(value=_text(c)))
                    values.append(self.expr(c))
            return ast.Dict(keys=keys, values=values)
        if t in ("assignment_expression", "augmented_assignment_expression"):
            return ast.NamedExpr(target=ast.Name(id=_text(n.child_by_field_name("left")),
                                                 ctx=ast.Store()),
                                 value=self.expr(n.child_by_field_name("right")))
        if t == "sequence_expression":
            return ast.Tuple(elts=[self.expr(c) for c in _named(n)], ctx=ast.Load())
        # Anything else: keep what it holds, so the calls inside still count.
        return ast.List(elts=[self.expr(c) for c in _named(n)], ctx=ast.Load())

    # -- statements ----------------------------------------------------------

    def block(self, n: Any) -> list[ast.stmt]:
        if n is None:
            return []
        if n.type != "statement_block":
            return self.stmt(n)
        out: list[ast.stmt] = []
        for c in _named(n):
            out.extend(self.stmt(c))
        return out

    def stmt(self, n: Any) -> list[ast.stmt]:
        return [_loc(s, n) for s in self._stmt(n)]

    def _stmt(self, n: Any) -> list[ast.stmt]:
        t = n.type
        if t == "statement_block":
            return self.block(n)
        if t == "expression_statement":
            inner = _named(n)
            if not inner:
                return []
            e = inner[0]
            if e.type in ("assignment_expression", "augmented_assignment_expression"):
                left = ast.Name(id=_text(e.child_by_field_name("left")), ctx=ast.Store())
                value = self.expr(e.child_by_field_name("right"))
                if e.type == "augmented_assignment_expression":
                    return [ast.AugAssign(target=left, op=ast.Add(), value=value)]
                return [ast.Assign(targets=[left], value=value, lineno=0)]
            return [ast.Expr(value=self.expr(e))]
        if t in ("lexical_declaration", "variable_declaration"):
            out: list[ast.stmt] = []
            for d in _named(n):
                if d.type != "variable_declarator":
                    continue
                value = d.child_by_field_name("value")
                if value is None:
                    continue
                name = d.child_by_field_name("name")
                target: ast.expr = (ast.Name(id=_text(name), ctx=ast.Store())
                                    if name is not None and name.type == "identifier"
                                    else ast.Tuple(elts=[], ctx=ast.Store()))
                out.append(ast.Assign(targets=[target], value=self.expr(value), lineno=0))
            return out
        if t == "return_statement":
            inner = _named(n)
            return [ast.Return(value=self.expr(inner[0]) if inner else None)]
        if t == "throw_statement":
            inner = _named(n)
            return [ast.Raise(exc=self.expr(inner[0]) if inner else None, cause=None)]
        if t == "if_statement":
            alt = n.child_by_field_name("alternative")
            orelse: list[ast.stmt] = []
            if alt is not None:
                body = _named(alt)
                orelse = self.block(body[0]) if body else []
            return [ast.If(test=self.expr(n.child_by_field_name("condition")),
                           body=self.block(n.child_by_field_name("consequence")),
                           orelse=orelse)]
        if t == "for_in_statement":
            return [ast.For(target=self._target(n.child_by_field_name("left")),
                            iter=self.expr(n.child_by_field_name("right")),
                            body=self.block(n.child_by_field_name("body")), orelse=[],
                            lineno=0)]
        if t == "for_statement":
            init = n.child_by_field_name("initializer")
            cond = n.child_by_field_name("condition")
            step = n.child_by_field_name("increment")
            out = self.stmt(init) if init is not None and init.type != ";" else []
            test = self.expr(_named(cond)[0]) if cond is not None and _named(cond) else (
                ast.Constant(value=True))
            if cond is not None and cond.type not in ("expression_statement", ";"):
                test = self.expr(cond)
            body = self.block(n.child_by_field_name("body"))
            if step is not None:
                body.append(ast.Expr(value=self.expr(step)))
            out.append(ast.While(test=test, body=body, orelse=[]))
            return out
        if t in ("while_statement", "do_statement"):
            return [ast.While(test=self.expr(n.child_by_field_name("condition")),
                              body=self.block(n.child_by_field_name("body")), orelse=[])]
        if t == "try_statement":
            handlers = []
            catch = n.child_by_field_name("handler")
            if catch is not None:
                param = catch.child_by_field_name("parameter")
                handlers.append(ast.ExceptHandler(
                    type=None, name=_text(param) if param is not None else None,
                    body=self.block(catch.child_by_field_name("body")) or [ast.Pass()],
                    lineno=catch.start_point[0] + 1, col_offset=0))
            final = n.child_by_field_name("finalizer")
            finalbody = self.block(_named(final)[0]) if final is not None and _named(final) else []
            return [ast.Try(body=self.block(n.child_by_field_name("body")),
                            handlers=handlers, orelse=[], finalbody=finalbody)]
        if t == "switch_statement":
            return self._switch(n)
        if t == "break_statement":
            return [ast.Break()]
        if t == "continue_statement":
            return [ast.Continue()]
        if t == "labeled_statement":
            body = n.child_by_field_name("body")
            return self.stmt(body) if body is not None else []
        if t in ("function_declaration", "generator_function_declaration",
                 "class_declaration", "abstract_class_declaration", "empty_statement",
                 "import_statement", "type_alias_declaration", "interface_declaration",
                 "enum_declaration"):
            return []
        if t == "export_statement":
            decl = n.child_by_field_name("declaration")
            return self.stmt(decl) if decl is not None else []
        return [ast.Expr(value=self.expr(n))]

    def _switch(self, n: Any) -> list[ast.stmt]:
        """``switch`` as an if/else chain: one test per case, the default last."""
        subject = self.expr(n.child_by_field_name("value"))
        cases = [c for c in _named(n.child_by_field_name("body"))
                 if c.type in ("switch_case", "switch_default")]
        chain: list[ast.stmt] = []
        for case in reversed(cases):
            value = case.child_by_field_name("value")
            body: list[ast.stmt] = []
            for c in _named(case):
                if value is not None and c.id == value.id:
                    continue
                if c.type == "break_statement":
                    break
                body.extend(self.stmt(c))
            if value is None:
                chain = body
                continue
            test = ast.Compare(left=subject, ops=[ast.Eq()], comparators=[self.expr(value)])
            chain = [_loc(ast.If(test=test, body=body or [ast.Pass()], orelse=chain), case)]
        return chain

    def _target(self, n: Any) -> ast.expr:
        if n is None:
            return ast.Name(id="item", ctx=ast.Store())
        if n.type in ("lexical_declaration", "variable_declaration"):
            decl = _named(n)
            if decl:
                name = decl[0].child_by_field_name("name")
                return self._target(name if name is not None else decl[0])
        if n.type == "identifier":
            return ast.Name(id=_text(n), ctx=ast.Store())
        return ast.Name(id=_text(n), ctx=ast.Store())

    # -- functions -----------------------------------------------------------

    def params(self, fn: Any) -> ast.arguments:
        """Parameters as Python arguments; defaults only for the trailing run that has them."""
        args: list[ast.arg] = []
        defaults: list[ast.expr] = []
        params = fn.child_by_field_name("parameters") or fn.child_by_field_name("parameter")
        nodes = [] if params is None else (
            [params] if params.type == "identifier" else _named(params))
        for p in nodes:
            name_node, default = p, None
            if p.type in ("required_parameter", "optional_parameter"):
                name_node = p.child_by_field_name("pattern") or p
                default = p.child_by_field_name("value")
            elif p.type == "assignment_pattern":
                name_node = p.child_by_field_name("left") or p
                default = p.child_by_field_name("right")
            if name_node.type == "assignment_pattern":
                default = name_node.child_by_field_name("right")
                name_node = name_node.child_by_field_name("left") or name_node
            if name_node.type == "rest_pattern":
                inner = _named(name_node)
                name_node = inner[0] if inner else name_node
            name = _text(name_node) if name_node.type == "identifier" else f"arg{len(args)}"
            args.append(ast.arg(arg=name))
            if default is not None:
                defaults.append(self.expr(default))
            else:
                defaults = []
        return ast.arguments(posonlyargs=[], args=args, vararg=None, kwonlyargs=[],
                             kw_defaults=[], kwarg=None, defaults=defaults)

    def function(self, name: str, fn: Any, doc_at: Any) -> ast.FunctionDef:
        body_node = fn.child_by_field_name("body")
        if body_node is None:
            body: list[ast.stmt] = []
        elif body_node.type == "statement_block":
            body = self.block(body_node)
        else:  # an arrow function with an expression body returns it
            body = [_loc(ast.Return(value=self.expr(body_node)), body_node)]
        doc = _jsdoc(doc_at)
        if doc:
            body.insert(0, _loc(ast.Expr(value=ast.Constant(value=doc)), fn))
        if not body:
            body = [_loc(ast.Pass(), fn)]
        out = ast.FunctionDef(name=name, args=self.params(fn), body=body,
                              decorator_list=[], returns=None)
        return _loc(out, fn)


def _declared_name(n: Any) -> str:
    name = n.child_by_field_name("name")
    return _text(name).lstrip("#") if name is not None else ""


def function_defs(source: bytes, grammar: str) -> Optional[list[tuple[str, ast.FunctionDef]]]:
    """Every named function in the file, with the class that holds it ("" at module level).

    Named means what the graph names: function declarations, class methods, and arrow
    functions or function expressions given to a variable, a class field or an
    object key. None when the grammar is missing.
    """
    parser = _parser(grammar)
    if parser is None:
        return None
    try:
        tree = parser.parse(source)
    except (ValueError, TypeError) as exc:
        logger.warning("Could not parse a %s file for a diagram: %s", grammar, exc)
        return None
    reader = _Reader()
    out: list[tuple[str, ast.FunctionDef]] = []

    def visit(node: Any, owner: str) -> None:
        for child in node.named_children:
            t = child.type
            if t in ("function_declaration", "generator_function_declaration",
                     "method_definition", "function_signature"):
                name = _declared_name(child)
                if name and child.child_by_field_name("body") is not None:
                    out.append((owner, reader.function(name, child, child)))
                visit(child, owner)
            elif t in ("class_declaration", "abstract_class_declaration", "class"):
                visit(child, _declared_name(child) or owner)
            elif t == "variable_declarator" or t in ("public_field_definition",
                                                     "field_definition", "pair"):
                key = (child.child_by_field_name("name") or child.child_by_field_name("property")
                       or child.child_by_field_name("key"))
                value = child.child_by_field_name("value")
                if (key is not None and value is not None and value.type in _FUNCTION_VALUES
                        and key.type in ("identifier", "property_identifier",
                                         "private_property_identifier")):
                    out.append((owner, reader.function(_text(key).lstrip("#"), value, child)))
                    visit(value, owner)
                else:
                    visit(child, owner)
            else:
                visit(child, owner)

    visit(tree.root_node, "")
    return out

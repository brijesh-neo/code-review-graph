"""The parser passes the native engine runs (``CRG_FAST_ENGINE=1``).

``parser.py`` stays the legacy engine, kept close to upstream; a pass that has
a native version hands a tree from the ``crg_fast`` module here. Each function
returns exactly what its legacy pass returns: the tree walks run in Rust, and
anything that reads other files or the import resolver is the legacy helper,
called back at the same point of the walk.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from pathlib import Path

    from .parser import CodeParser, EdgeInfo


def is_fast_node(node) -> bool:
    """Whether *node* belongs to a tree the native engine parsed."""
    return type(node).__module__ == "crg_fast"


def is_fast_parser(parser: CodeParser) -> bool:
    """Whether *parser* parses Python with the native engine."""
    from .parser import fast_engine_enabled

    if not fast_engine_enabled():
        return False
    ts_parser = parser._get_parser("python")
    return ts_parser is not None and type(ts_parser).__module__ == "crg_fast"


def module_property_return_annotations(
    parser: CodeParser, root,
) -> dict[tuple[str, str], str]:
    """``CodeParser._read_python_property_return_annotations`` on a native tree.

    The declaration scan of the receiver pass finds the same properties: it
    skips only error-free statement and expression subtrees, which hold no
    class or function definition.
    """
    import crg_fast

    def ignore(_node) -> None:
        return None

    class_names: set[str] = set()
    ambiguous: set[str] = set()
    properties: dict[tuple[str, str], str] = {}
    crg_fast.python_scan_declarations(
        root,
        SimpleNamespace(plain_import=ignore, from_import=ignore),
        parser._MAX_AST_DEPTH,
        class_names, ambiguous, properties, {}, set(),
    )
    if ambiguous:
        properties = {
            key: annotation
            for key, annotation in properties.items()
            if key[0] not in ambiguous
        }
    return properties


def _native_static_ready(source: bytes) -> bool:
    """Whether the native static passes read *source* as ``ast`` would.

    ``ast`` positions count lines and UTF-8 bytes as tree-sitter does unless
    the file holds a NUL, a byte order mark or a lone carriage return, and
    its names equal the spelled ones only when the text is NFKC-normal.
    """
    import unicodedata

    if b"\x00" in source or source.startswith(b"\xef\xbb\xbf"):
        return False
    if b"\r" in source and source.count(b"\r") != source.count(b"\r\n"):
        return False
    if source.isascii():
        return True
    try:
        text = source.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return unicodedata.is_normalized("NFKC", text)


def _native_local_names(local_names, _parameter_names):
    return local_names


def python_static_passes(root, source: bytes):
    """The ``ast`` passes of one Python file: ``(dead calls, function scopes,
    local names callback)``.

    Computed from the native tree when it reads as ``ast`` would, else by
    the legacy passes. Either way the dead import positions are left where
    ``_python_import_context`` finds them for this same *source* object.
    """
    import crg_fast

    from . import parser as legacy

    native = legacy._PY_NATIVE_STATIC[0]
    if native is not None and native[0] is source:
        cached = _STATIC_SCOPES[0]
        if cached is not None and cached[0] is source:
            return native[1], cached[1], _native_local_names
    found = (
        crg_fast.python_static_passes(root) if _native_static_ready(source) else None
    )
    if found is None:
        legacy._PY_NATIVE_STATIC[0] = None
        _STATIC_SCOPES[0] = None
        return (
            legacy._python_unreachable_call_positions(source),
            legacy._python_function_scope_bindings(source),
            legacy._python_function_local_names,
        )
    calls, imports, scopes = found
    legacy._PY_NATIVE_STATIC[0] = (source, calls, imports)
    _STATIC_SCOPES[0] = (source, scopes)
    return calls, scopes, _native_local_names


_STATIC_SCOPES: list = [None]


def collect_python_receiver_evidence(
    parser: CodeParser, root, file_path: str, source: bytes,
) -> tuple[dict[tuple[int, str], tuple[str, str]], list[EdgeInfo]]:
    """``CodeParser._collect_python_receiver_evidence`` on a native tree."""
    import crg_fast

    from .parser import (
        _PY_EXPR_RECEIVER_KEY,
        EdgeInfo,
        _PyReceiverContext,
    )

    module_bindings: dict[str, set[str]] = {}
    imported_names: set[str] = set()
    class_names: set[str] = set()
    ambiguous_property_classes: set[str] = set()
    symbol_binding_candidates: dict[str, set[tuple[str, str]]] = {}
    local_returns: dict[str, str] = {}
    property_returns: dict[tuple[str, str], str] = {}
    ambiguous_returns: set[str] = set()

    def plain_import(node) -> None:
        parser._python_plain_import_bindings(
            node, file_path, module_bindings, imported_names,
        )

    def from_import(node) -> None:
        import_origins: dict[str, str] = {}
        import_names: dict[str, str] = {}
        parser._python_from_import_bindings(
            node, file_path, module_bindings, imported_names,
            import_origins, import_names,
        )
        for name, origin in import_origins.items():
            imported_name = import_names.get(name)
            if imported_name is not None:
                symbol_binding_candidates.setdefault(name, set()).add(
                    (origin, imported_name),
                )

    crg_fast.python_scan_declarations(
        root,
        SimpleNamespace(plain_import=plain_import, from_import=from_import),
        parser._MAX_AST_DEPTH,
        class_names, ambiguous_property_classes, property_returns,
        local_returns, ambiguous_returns,
    )
    symbol_origins = {
        name: next(iter(bindings))[0]
        for name, bindings in symbol_binding_candidates.items()
        if len(bindings) == 1
    }
    symbol_names = {
        name: next(iter(bindings))[1]
        for name, bindings in symbol_binding_candidates.items()
        if len(bindings) == 1
    }
    for name in ambiguous_returns:
        local_returns.pop(name, None)
    if ambiguous_property_classes:
        property_returns = {
            key: annotation
            for key, annotation in property_returns.items()
            if key[0] not in ambiguous_property_classes
        }

    context = _PyReceiverContext(
        file_path=file_path,
        class_names=frozenset(class_names),
        imported_names=frozenset(imported_names),
        module_bindings=module_bindings,
        symbol_origins=symbol_origins,
        symbol_names=symbol_names,
        local_returns=local_returns,
        property_returns=property_returns,
    )

    module_env: dict[str, tuple[str, str]] = {}
    for name in imported_names | class_names:
        module_env[name] = ("class", name)
    for name, files in module_bindings.items():
        module_env[name] = (
            ("module", next(iter(files))) if len(files) == 1
            else ("unknown", "")
        )

    evidence: dict[tuple[int, str], tuple[str, str]] = {}
    property_read_edges: list[EdgeInfo] = []
    unreachable_positions, function_scopes, local_names = python_static_passes(
        root, source,
    )

    def property_read(
        definition: tuple[str, str, str], property_name: str, owner,
        current_function: Optional[str], current_class: Optional[str],
        class_receiver_name: Optional[str], line: int,
    ) -> None:
        if (
            owner is not None
            and owner.type == "identifier"
            and class_receiver_name is not None
            and owner.text.decode("utf-8", errors="replace") == class_receiver_name
        ):
            return
        target_file, target_class, _ = definition
        caller = (
            parser._qualify(current_function, file_path, current_class)
            if current_function
            else file_path
        )
        property_read_edges.append(EdgeInfo(
            kind="CALLS",
            source=caller,
            target=parser._qualify(property_name, target_file, target_class),
            file_path=file_path,
            line=line,
            extra={"python_property_read": True},
        ))

    callbacks = SimpleNamespace(
        local_names=local_names,
        property_read=property_read,
        module_returns=parser._python_module_return_annotations,
        property_definition=lambda owner_type, member: (
            parser._python_property_definition(owner_type, member, context)
        ),
        class_identities=parser._python_module_class_identities,
        dotted_module_file=lambda dotted: parser._resolve_module_to_file(
            dotted, file_path, "python",
        ),
    )
    expression_evidence = crg_fast.python_receiver_walk(
        root, module_env, callbacks, context, unreachable_positions, function_scopes,
        parser._MAX_AST_DEPTH, _PY_EXPR_RECEIVER_KEY, evidence,
    )
    for key, found in expression_evidence.items():
        # Two expression receivers on one line sharing a method name are
        # indistinguishable downstream, so they must agree to count.
        evidence[key] = parser._merge_python_evidence(found)
    return evidence, property_read_edges


# The languages whose ``_collect_typed_call_targets`` walk runs natively, and
# the node types ``_typed_bindings_from_node`` reads for each; it returns no
# bindings for any other type.
TYPED_CALL_LANGUAGES = frozenset({"python", "javascript", "typescript", "tsx"})
_TYPED_BINDING_TYPES = {
    "python": frozenset({"assignment", "typed_parameter", "typed_default_parameter"}),
    "javascript": frozenset({
        "required_parameter", "optional_parameter", "variable_declarator",
        "public_field_definition",
    }),
}
_TYPED_BINDING_TYPES["typescript"] = _TYPED_BINDING_TYPES["javascript"]
_TYPED_BINDING_TYPES["tsx"] = _TYPED_BINDING_TYPES["javascript"]


def collect_typed_call_targets(
    parser: CodeParser,
    root,
    language: str,
    file_path: str,
    import_map: dict[str, str],
    defined_names: set[str],
) -> dict[tuple[int, str, str], tuple[Optional[str], str, str]]:
    """``CodeParser._collect_typed_call_targets`` on a native tree."""
    import crg_fast

    class_types = set(parser._class_types.get(language, []))
    function_types = set(parser._function_types.get(language, []))
    call_types = set(parser._call_types.get(language, []))
    block_types = set() if language == "python" else {"statement_block"}
    targets: dict[tuple[int, str, str], tuple[Optional[str], str, str]] = {}
    declared_type_parameters: list[frozenset[str]] = []
    unresolved_kept = language in parser._UNRESOLVED_TYPE_LANGUAGES

    def typed_call(
        line: int, receiver: str, method: str, type_name: str, evidence: str,
    ) -> None:
        target = parser._resolve_typed_method_target(
            type_name, method, file_path, language, import_map, defined_names,
        )
        key = (line, receiver, method)
        if target:
            targets[key] = (target, type_name, evidence)
        elif evidence == "typed_receiver" and unresolved_kept:
            base_type = parser._base_type_name(type_name)
            if not base_type or base_type == "var":
                return
            if not declared_type_parameters:
                declared_type_parameters.append(crg_fast.type_parameter_names(root))
            if base_type not in declared_type_parameters[0]:
                targets[key] = (None, base_type, "typed_receiver_unresolved")

    callbacks = SimpleNamespace(
        class_typed_fields=lambda node: parser._collect_class_typed_fields(
            node, language, function_types, class_types,
        ),
        typed_parameters=lambda node: parser._collect_function_typed_parameters(
            node, language,
        ),
        typed_bindings=lambda node: parser._typed_bindings_from_node(node, language),
        typed_call=typed_call,
    )
    if language == "python":
        # Python's typed parameters and typed bindings are read natively.
        callbacks.native_python = True
    crg_fast.typed_call_walk(
        root, callbacks, parser._MAX_AST_DEPTH, class_types, function_types,
        call_types, block_types, _TYPED_BINDING_TYPES[language], import_map,
        defined_names,
    )
    return targets


def extract_from_tree(
    parser: CodeParser,
    root,
    source: bytes,
    language: str,
    file_path: str,
    nodes: list,
    edges: list,
    enclosing_class: Optional[str],
    enclosing_func: Optional[str],
    import_map: Optional[dict[str, str]],
    defined_names: Optional[set[str]],
    depth: int,
    go_receiver_bindings,
) -> None:
    """``CodeParser._extract_from_tree`` on a native tree."""
    import crg_fast

    type_sets = parser._node_type_sets(language)
    plans = parser.__dict__.setdefault("_fast_extract_plans", {})
    cached = plans.get(language)
    if cached is None or cached[0] is not type_sets:
        cached = plans[language] = (
            type_sets,
            crg_fast.ExtractPlan(language, *type_sets, parser._VALUE_REFERENCE_TYPES),
        )
    crg_fast.extract_walk(
        parser, cached[1], root, source, language, file_path, nodes, edges,
        enclosing_class, enclosing_func, import_map, defined_names, depth,
        go_receiver_bindings, parser._MAX_AST_DEPTH,
    )


def _is_databricks_notebook(source: bytes) -> bool:
    first_newline = source.find(b"\n")
    first_line = source[:first_newline] if first_newline != -1 else source
    return first_line.rstrip(b"\r") == b"# Databricks notebook source"


def parse_python_rows(
    parser: CodeParser, path, source: bytes, file_hash: str,
) -> Optional[bytes]:
    """``CodeParser.parse_bytes`` of a ``.py`` file as one ``rows`` blob.

    Returns None when the file takes a path the native extraction does not
    cover (a Databricks notebook export, no Python grammar); the caller
    parses it the legacy way.
    """
    import json

    import crg_fast

    from .parser import (
        _is_test_function,
        normalize_file_path,
    )

    if _is_databricks_notebook(source):
        return None
    ts_parser = parser._get_parser("python")
    if not ts_parser:
        return None
    tree = parser._python_tree(ts_parser, source)
    root = tree.root_node
    file_path = normalize_file_path(path)
    test_file = parser._is_test_path(file_path)
    import_map, defined_names = parser._collect_file_scope(root, "python", source, file_path)
    crg_fast.python_ambiguous_method_scopes(root, import_map)
    parser._expand_python_star_imports(root, file_path, import_map)
    typed = parser._collect_typed_call_targets(
        root, "python", file_path, import_map, defined_names,
    )
    evidence, property_edges = parser._collect_python_receiver_evidence(
        root, file_path, source,
    )
    property_reads = [
        (edge.source, edge.target, edge.line, json.dumps(edge.extra))
        for edge in property_edges
    ]

    def imports(node) -> list[tuple[str, int, str]]:
        found: list[EdgeInfo] = []
        parser._extract_imports(node, "python", source, file_path, found)
        return [(edge.target, edge.line, json.dumps(edge.extra)) for edge in found]

    callbacks = SimpleNamespace(
        resolve=lambda name: parser._resolve_call_target(
            name, file_path, "python", import_map, defined_names,
        ),
        imports=imports,
        reexport=parser._python_reexport_origin,
        is_test=lambda name, decorators: _is_test_function(
            name, file_path, decorators, repo_root=parser._repo_root,
        ),
        docstring=lambda node: parser._get_docstring_summary(node, "python"),
    )
    return crg_fast.python_extract_rows(
        root, file_path, file_hash, source.count(b"\n") + 1, test_file,
        import_map, defined_names, typed, evidence, property_reads,
        python_static_passes(root, source)[0], callbacks, parser._MAX_AST_DEPTH,
    )


class RowsBlob:
    """A worker's ``rows`` blob of one file, handed to the native store as is.

    *path* is the path the rows were encoded under; the counts are those of
    the node and edge rows.
    """

    __slots__ = ("blob", "path", "node_count", "edge_count")

    def __init__(self, blob: bytes, path: str, node_count: int, edge_count: int) -> None:
        self.blob = blob
        self.path = path
        self.node_count = node_count
        self.edge_count = edge_count

    def __getstate__(self) -> tuple[bytes, str, int, int]:
        return (self.blob, self.path, self.node_count, self.edge_count)

    def __setstate__(self, state: tuple[bytes, str, int, int]) -> None:
        self.blob, self.path, self.node_count, self.edge_count = state

    def infos(self) -> tuple[list, list]:
        """The rows as ``NodeInfo`` and ``EdgeInfo`` lists."""
        _, _, nodes, edges = rows_to_infos(self.blob)
        return nodes, edges


_JSTS_LANGUAGES = frozenset({"javascript", "typescript", "tsx"})


def jsts_rows_blob(
    parser: CodeParser, path: Path, source: bytes, file_hash: str, nodes: list, edges: list,
) -> Optional[RowsBlob]:
    """*nodes* and *edges* of the JS/TS file *path* encoded for the native store.

    None unless the fast engine parsed the file natively, or when a value
    cannot be encoded; the caller then hands the lists over as before.
    """
    from .parser import fast_engine_enabled

    if not fast_engine_enabled() or type(nodes) is not list or type(edges) is not list:
        return None
    language = parser.detect_language(path, source)
    if language not in _JSTS_LANGUAGES:
        return None
    ts_parser = parser._get_parser(language)
    if ts_parser is None or type(ts_parser).__module__ != "crg_fast":
        return None
    import crg_fast

    from .constants import normalize_file_path

    try:
        blob = crg_fast.file_rows_blob(normalize_file_path(path), nodes, edges, file_hash)
    except (TypeError, ValueError):
        return None
    return rows_blob(blob) if blob is not None else None


def rows_blob(blob: bytes) -> RowsBlob:
    """*blob* with its path and row counts."""
    import crg_fast

    path, node_count, edge_count = crg_fast.rows_counts(blob)
    return RowsBlob(blob, path, node_count, edge_count)


def rows_to_infos(
    blob: bytes, edge_kinds: frozenset[str] | None = None,
) -> tuple[str, str, list, list]:
    """Decode a ``rows`` blob back into ``NodeInfo`` and ``EdgeInfo`` lists.

    With *edge_kinds*, only edges of those kinds are decoded.
    """
    import json

    import crg_fast

    from .parser import EdgeInfo, NodeInfo

    path, file_hash, node_rows, edge_rows = crg_fast.decode_rows(blob)
    nodes = [
        NodeInfo(
            kind=kind, name=name, file_path=file_path, line_start=line_start,
            line_end=line_end, language=language, parent_name=parent_name,
            params=params, return_type=return_type, modifiers=modifiers,
            is_test=is_test, extra=json.loads(extra), identity_name=identity_name,
        )
        for (
            kind, name, file_path, line_start, line_end, language, parent_name,
            params, return_type, modifiers, is_test, extra, identity_name,
        ) in node_rows
    ]
    edges = [
        EdgeInfo(
            kind=kind, source=source, target=target, file_path=file_path,
            line=line, extra=json.loads(extra),
        )
        for kind, source, target, file_path, line, extra in edge_rows
        if edge_kinds is None or kind in edge_kinds
    ]
    return path, file_hash, nodes, edges

//! The dispatch loop of `CodeParser._extract_from_tree` for Python,
//! JavaScript and TypeScript.
//!
//! The recursion and the node-type tests run here. Each extractor
//! (`_extract_classes`, `_extract_functions`, `_extract_calls`, ...) is the
//! legacy method, called on the same nodes, in the same order, with the same
//! arguments as the Python loop calls it.

use std::cell::OnceCell;
use std::collections::HashSet;

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFrozenSet, PyString, PyTuple};

use crate::Node;
use crate::python_receivers::Walk;

type TsNode<'a> = crate::arena::ANode<'a>;

/// The node-type tables of one language, read once per parser.
#[pyclass(frozen, module = "crg_fast")]
pub struct ExtractPlan {
    class_types: HashSet<String>,
    function_types: HashSet<String>,
    import_types: HashSet<String>,
    call_types: HashSet<String>,
    value_reference_types: HashSet<String>,
    javascript: bool,
    typescript: bool,
}

fn names(set: &Bound<'_, PyAny>) -> PyResult<HashSet<String>> {
    set.try_iter()?.map(|item| item?.extract::<String>()).collect()
}

#[pymethods]
impl ExtractPlan {
    #[new]
    fn new(
        language: &str,
        class_types: Bound<'_, PyAny>,
        function_types: Bound<'_, PyAny>,
        import_types: Bound<'_, PyAny>,
        call_types: Bound<'_, PyAny>,
        value_reference_types: Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(ExtractPlan {
            class_types: names(&class_types)?,
            function_types: names(&function_types)?,
            import_types: names(&import_types)?,
            call_types: names(&call_types)?,
            value_reference_types: names(&value_reference_types)?,
            javascript: matches!(language, "javascript" | "typescript" | "tsx"),
            typescript: matches!(language, "typescript" | "tsx"),
        })
    }
}

/// The arguments every extractor shares, as Python objects.
struct Context<'py> {
    source: Bound<'py, PyAny>,
    language: Bound<'py, PyAny>,
    file_path: Bound<'py, PyAny>,
    nodes: Bound<'py, PyAny>,
    edges: Bound<'py, PyAny>,
    enclosing_class: Bound<'py, PyAny>,
    enclosing_func: Bound<'py, PyAny>,
    import_map: Bound<'py, PyAny>,
    defined_names: Bound<'py, PyAny>,
    go_receiver_bindings: Bound<'py, PyAny>,
    /// Per-walk facts the native JS/TS call handler reads on first use.
    js: JsFacts,
}

#[derive(Default, Clone)]
struct JsFacts {
    /// `normalize_file_path(file_path)`, the path half of `_qualify`.
    qualified_path: OnceCell<String>,
    /// `parser._is_test_path(file_path)`: test files keep the Python handler.
    test_path: OnceCell<bool>,
    /// The language is a `languages.toml` one, whose call names differ.
    custom: OnceCell<bool>,
}

/// What the native JS/TS call handler did with one call node.
enum CallOutcome {
    /// `_extract_calls` would have returned True: skip the subtree.
    Skip,
    /// Handled, or nothing to emit: go on with the other extractors.
    Continue,
    /// A case only the Python handler covers.
    Delegate,
}

static EDGE_INFO: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static NODE_INFO: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static NORMALIZE_FILE_PATH: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

fn parser_attr<'py>(
    py: Python<'py>,
    cell: &PyOnceLock<Py<PyAny>>,
    module: &str,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(cell
        .get_or_try_init(py, || -> PyResult<Py<PyAny>> {
            Ok(py.import(module)?.getattr(name)?.unbind())
        })?
        .bind(py)
        .clone())
}

/// `_TEST_RUNNER_NAMES`.
const TEST_RUNNER_NAMES: [&str; 8] =
    ["describe", "it", "test", "beforeEach", "afterEach", "beforeAll", "afterAll", "suite"];
/// `CodeParser._TEST_MODIFIER_SUFFIXES`.
const TEST_MODIFIER_SUFFIXES: [&str; 6] = ["only", "skip", "each", "todo", "concurrent", "failing"];
/// `CodeParser._MAX_TEST_DESCRIPTION_LEN`.
/// `CodeParser._VALUE_REF_SKIP_NAMES`.
const VALUE_REF_SKIP_NAMES: [&str; 11] = [
    "true", "false", "null", "undefined", "None", "True", "False", "self", "this", "cls", "super",
];
const MAX_TEST_DESCRIPTION_LEN: usize = 200;

/// `str.isspace`, which `\s` and `str.strip()` follow: Unicode white space
/// plus the four ASCII separators U+001C..U+001F.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Identifier kinds `_get_call_name` takes as a member call's method name.
const CALL_NAME_LEAVES: [&str; 5] =
    ["identifier", "property_identifier", "field_identifier", "field_name", "simple_identifier"];
/// Member-access kinds `_get_call_name` reads the rightmost name of.
const CALL_NAME_MEMBERS: [&str; 7] = [
    "attribute",
    "member_expression",
    "field_expression",
    "selector_expression",
    "navigation_expression",
    "member_access_expression",
    "conditional_access_expression",
];

impl<'py, 'a> Walk<'py, 'a> {
    fn method(
        &self,
        name: &Bound<'py, PyString>,
        args: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.callbacks.call_method1(name, PyTuple::new(self.py, args)?)
    }

    fn extract_walk(
        &self,
        root: TsNode<'a>,
        depth: usize,
        plan: &ExtractPlan,
        cx: &Context<'py>,
    ) -> PyResult<()> {
        if depth > self.max_depth {
            return Ok(());
        }
        let py = self.py;
        let depth_obj = depth.into_pyobject(py)?.into_any();
        for child in Self::children(root) {
            let kind = child.kind();
            let interesting = plan.class_types.contains(kind)
                || plan.function_types.contains(kind)
                || plan.import_types.contains(kind)
                || plan.call_types.contains(kind)
                || plan.value_reference_types.contains(kind)
                || (plan.javascript
                    && matches!(
                        kind,
                        "call_expression"
                            | "lexical_declaration"
                            | "variable_declaration"
                            | "public_field_definition"
                            | "expression_statement"
                            | "jsx_opening_element"
                            | "jsx_self_closing_element"
                    ))
                || (plan.typescript && kind == "type_identifier");
            // One Python node per child, as the legacy loop's ``child``; only
            // built for the nodes an extractor is called on.
            let wrapped = if interesting { Some(self.wrap(child)?.into_any()) } else { None };
            let node = || -> PyResult<Bound<'py, PyAny>> {
                Ok(wrapped.clone().expect("built for every extractor's node type"))
            };
            // name, source, language, file_path, nodes, edges, class, func,
            // import_map, defined_names, depth
            let scoped = |node: Bound<'py, PyAny>| {
                vec![
                    node,
                    cx.source.clone(),
                    cx.language.clone(),
                    cx.file_path.clone(),
                    cx.nodes.clone(),
                    cx.edges.clone(),
                    cx.enclosing_class.clone(),
                    cx.enclosing_func.clone(),
                    cx.import_map.clone(),
                    cx.defined_names.clone(),
                    depth_obj.clone(),
                ]
            };
            if plan.javascript && kind == "call_expression" {
                self.method(
                    intern!(py, "_extract_js_module_call"),
                    vec![node()?, cx.file_path.clone(), cx.language.clone(), cx.edges.clone()],
                )?;
            }
            if plan.javascript
                && matches!(kind, "lexical_declaration" | "variable_declaration")
                && self
                    .method(intern!(py, "_extract_js_var_functions"), scoped(node()?))?
                    .is_truthy()?
            {
                continue;
            }
            if plan.javascript && plan.class_types.contains(kind) {
                match self.js_class(child, &node, cx, depth, plan)? {
                    Some(true) => continue,
                    Some(false) => {}
                    None => {
                        if self
                            .method(
                                intern!(py, "_extract_classes"),
                                vec![
                                    node()?,
                                    cx.source.clone(),
                                    cx.language.clone(),
                                    cx.file_path.clone(),
                                    cx.nodes.clone(),
                                    cx.edges.clone(),
                                    cx.enclosing_class.clone(),
                                    cx.import_map.clone(),
                                    cx.defined_names.clone(),
                                    depth_obj.clone(),
                                ],
                            )?
                            .is_truthy()?
                        {
                            continue;
                        }
                    }
                }
            } else if plan.class_types.contains(kind)
                && self
                    .method(
                        intern!(py, "_extract_classes"),
                        vec![
                            node()?,
                            cx.source.clone(),
                            cx.language.clone(),
                            cx.file_path.clone(),
                            cx.nodes.clone(),
                            cx.edges.clone(),
                            cx.enclosing_class.clone(),
                            cx.import_map.clone(),
                            cx.defined_names.clone(),
                            depth_obj.clone(),
                        ],
                    )?
                    .is_truthy()?
            {
                continue;
            }
            if plan.javascript
                && kind == "public_field_definition"
                && self
                    .method(intern!(py, "_extract_js_field_function"), scoped(node()?))?
                    .is_truthy()?
            {
                continue;
            }
            if plan.javascript
                && kind == "expression_statement"
                && self
                    .method(intern!(py, "_extract_js_member_functions"), scoped(node()?))?
                    .is_truthy()?
            {
                continue;
            }
            if plan.javascript && plan.function_types.contains(kind) {
                match self.js_function(child, &node, cx, depth, plan)? {
                    Some(true) => continue,
                    Some(false) => {}
                    None => {
                        if self
                            .method(
                                intern!(py, "_extract_functions"),
                                vec![
                                    node()?,
                                    cx.source.clone(),
                                    cx.language.clone(),
                                    cx.file_path.clone(),
                                    cx.nodes.clone(),
                                    cx.edges.clone(),
                                    cx.enclosing_class.clone(),
                                    cx.import_map.clone(),
                                    cx.defined_names.clone(),
                                    depth_obj.clone(),
                                    cx.enclosing_func.clone(),
                                ],
                            )?
                            .is_truthy()?
                        {
                            continue;
                        }
                    }
                }
            } else if plan.function_types.contains(kind)
                && self
                    .method(
                        intern!(py, "_extract_functions"),
                        vec![
                            node()?,
                            cx.source.clone(),
                            cx.language.clone(),
                            cx.file_path.clone(),
                            cx.nodes.clone(),
                            cx.edges.clone(),
                            cx.enclosing_class.clone(),
                            cx.import_map.clone(),
                            cx.defined_names.clone(),
                            depth_obj.clone(),
                            cx.enclosing_func.clone(),
                        ],
                    )?
                    .is_truthy()?
            {
                continue;
            }
            if plan.import_types.contains(kind)
                && self
                    .method(
                        intern!(py, "_extract_imports"),
                        vec![
                            node()?,
                            cx.language.clone(),
                            cx.source.clone(),
                            cx.file_path.clone(),
                            cx.edges.clone(),
                        ],
                    )?
                    .is_truthy()?
            {
                continue;
            }
            if plan.call_types.contains(kind) {
                if plan.javascript {
                    match self.js_call(child, cx, depth, plan)? {
                        CallOutcome::Skip => continue,
                        CallOutcome::Continue => {}
                        CallOutcome::Delegate => {
                            let mut args = scoped(node()?);
                            args.push(cx.go_receiver_bindings.clone());
                            if self.method(intern!(py, "_extract_calls"), args)?.is_truthy()? {
                                continue;
                            }
                        }
                    }
                } else {
                    let mut args = scoped(node()?);
                    args.push(cx.go_receiver_bindings.clone());
                    if self.method(intern!(py, "_extract_calls"), args)?.is_truthy()? {
                        continue;
                    }
                }
            }
            let referenced = |node: Bound<'py, PyAny>| {
                vec![
                    node,
                    cx.language.clone(),
                    cx.file_path.clone(),
                    cx.edges.clone(),
                    cx.enclosing_class.clone(),
                    cx.enclosing_func.clone(),
                    cx.import_map.clone(),
                    cx.defined_names.clone(),
                ]
            };
            if plan.javascript
                && matches!(kind, "jsx_opening_element" | "jsx_self_closing_element")
            {
                self.method(intern!(py, "_extract_jsx_component_call"), referenced(node()?))?;
            }
            if plan.typescript && kind == "type_identifier" {
                self.method(intern!(py, "_extract_ts_type_reference"), referenced(node()?))?;
            }
            // ``_extract_value_references`` returns at once for any other type.
            if plan.javascript && plan.value_reference_types.contains(kind) {
                self.js_value_references(child, kind, cx)?;
            } else if plan.value_reference_types.contains(kind) {
                self.method(
                    intern!(py, "_extract_value_references"),
                    vec![
                        node()?,
                        PyString::new(py, kind).into_any(),
                        cx.source.clone(),
                        cx.language.clone(),
                        cx.file_path.clone(),
                        cx.edges.clone(),
                        cx.enclosing_class.clone(),
                        cx.enclosing_func.clone(),
                        cx.import_map.clone(),
                        cx.defined_names.clone(),
                    ],
                )?;
            }
            if child.child_count() > 0 {
                self.extract_walk(child, depth + 1, plan, cx)?;
            }
        }
        Ok(())
    }
    /// `_is_in_static_dead_guard` for JS/TS: the node sits in the
    /// consequence of an `if (false)` / `if (0)`.
    fn js_dead_guard(&self, node: TsNode<'a>) -> bool {
        let mut child = node;
        while let Some(parent) = child.parent() {
            if parent.kind() == "if_statement" {
                if let (Some(cond), Some(cons)) = (parent.field("condition"), parent.field("consequence")) {
                    if cons.byte_range() == child.byte_range() && self.statically_false(cond) {
                        return true;
                    }
                }
            }
            child = parent;
        }
        false
    }

    fn statically_false(&self, cond: TsNode<'a>) -> bool {
        match cond.kind() {
            "parenthesized_expression" => {
                let mut cursor = cond.walk();
                let first = cond.named_children(&mut cursor).next();
                first.is_some_and(|inner| self.statically_false(inner))
            }
            "false" => true,
            "number" => self.raw_text(cond) == b"0",
            _ => false,
        }
    }

    /// `_get_call_name` for a JS/TS call or `new` expression (no custom
    /// language), "" read as no name.
    fn js_call_name(&self, call: TsNode<'a>) -> Option<String> {
        let first = call.child(0)?;
        let kind = first.kind();
        let name = if matches!(kind, "identifier" | "simple_identifier" | "function") {
            self.text(first)
        } else if CALL_NAME_MEMBERS.contains(&kind) {
            let children = Self::children(first);
            let mut found = None;
            for child in children.iter().rev() {
                let k = child.kind();
                if CALL_NAME_LEAVES.contains(&k) {
                    found = Some(self.text(*child));
                    break;
                }
                if k == "navigation_suffix" {
                    if let Some(sub) =
                        Self::children(*child).into_iter().find(|s| s.kind() == "simple_identifier")
                    {
                        found = Some(self.text(sub));
                        break;
                    }
                }
                if k == "member_binding_expression" {
                    if let Some(sub) =
                        Self::children(*child).into_iter().find(|s| s.kind() == "identifier")
                    {
                        found = Some(self.text(sub));
                        break;
                    }
                }
            }
            found.unwrap_or_else(|| self.text(first))
        } else if matches!(
            kind,
            "scoped_identifier" | "qualified_identifier" | "qualified_name" | "namespace_operator"
        ) {
            self.text(first)
        } else {
            return None;
        };
        (!name.is_empty()).then_some(name)
    }

    /// The callee `_get_js_member_call_name` and
    /// `_get_member_call_receiver_method` read.
    fn js_callee(call: TsNode<'a>) -> Option<TsNode<'a>> {
        call.field("function").or_else(|| call.child(0))
    }

    /// `_get_js_static_member_path`.
    fn js_static_member_path(&self, node: TsNode<'a>) -> Option<String> {
        if node.kind() != "member_expression" {
            return None;
        }
        let text = self.raw_text(node);
        if text.is_empty() || text.contains(&b'[') || text.contains(&b'\n') {
            return None;
        }
        let mut parts = Vec::new();
        let mut current = node;
        while current.kind() == "member_expression" {
            let object = current.field("object")?;
            let property = current.field("property")?;
            if !matches!(property.kind(), "identifier" | "property_identifier") {
                return None;
            }
            parts.push(self.text(property));
            current = object;
        }
        if !matches!(current.kind(), "identifier" | "this") {
            return None;
        }
        parts.push(self.text(current));
        parts.reverse();
        Some(parts.join("."))
    }

    /// The generic branch of `_get_member_call_receiver_method`.
    fn js_receiver_method(&self, call: TsNode<'a>) -> (Option<String>, Option<String>) {
        let Some(callee) = Self::js_callee(call) else { return (None, None) };
        if !matches!(callee.kind(), "attribute" | "member_expression") {
            return (None, None);
        }
        let object = callee.field("object");
        let property = callee.field("attribute").or_else(|| callee.field("property"));
        let (Some(object), Some(property)) = (object, property) else { return (None, None) };
        let method = Some(self.text(property));
        if matches!(object.kind(), "identifier" | "simple_identifier" | "self" | "this") {
            return (Some(self.text(object)), method);
        }
        if matches!(object.kind(), "attribute" | "member_expression") {
            let root = object.field("object");
            let field = object.field("attribute").or_else(|| object.field("property"));
            if let (Some(root), Some(field)) = (root, field) {
                if matches!(root.kind(), "identifier" | "self" | "this")
                    && matches!(self.raw_text(root), b"self" | b"this")
                {
                    return (Some(self.text(field)), method);
                }
            }
        }
        (None, method)
    }

    fn js_qualify(&self, cx: &Context<'py>, name: &str, class: Option<&str>) -> PyResult<String> {
        let path = match cx.js.qualified_path.get() {
            Some(path) => path,
            None => {
                let normalize = parser_attr(
                    self.py,
                    &NORMALIZE_FILE_PATH,
                    "code_review_graph.constants",
                    "normalize_file_path",
                )?;
                let path: String = normalize.call1((cx.file_path.clone(),))?.extract()?;
                cx.js.qualified_path.get_or_init(|| path)
            }
        };
        Ok(match class {
            Some(class) => format!("{path}::{class}.{name}"),
            None => format!("{path}::{name}"),
        })
    }

    /// `_get_base_call_name`: `describe` for `describe.only(...)`.
    fn js_base_call_name(&self, call: TsNode<'a>) -> Option<String> {
        let first = call.child(0)?;
        if first.kind() != "member_expression" {
            return None;
        }
        let children = Self::children(first);
        let rightmost = children
            .iter()
            .rev()
            .find(|c| matches!(c.kind(), "identifier" | "property_identifier"))
            .map(|c| self.text(*c))?;
        if !TEST_MODIFIER_SUFFIXES.contains(&rightmost.as_str()) {
            return None;
        }
        for child in &children {
            if child.kind() == "identifier" {
                return Some(self.text(*child));
            }
            if child.kind() == "member_expression" {
                if let Some(inner) = Self::children(*child).into_iter().find(|i| i.kind() == "identifier") {
                    return Some(self.text(inner));
                }
            }
        }
        None
    }

    /// `_get_test_description`: the first string argument, whitespace
    /// collapsed, at most 200 characters.
    fn js_test_description(&self, call: TsNode<'a>) -> Option<String> {
        for child in Self::children(call) {
            if child.kind() != "arguments" {
                continue;
            }
            for arg in Self::children(child) {
                if matches!(arg.kind(), "string" | "template_string") {
                    let raw = self.text(arg);
                    let stripped = raw.trim_matches(|c| matches!(c, '\'' | '"' | '`'));
                    let collapsed = stripped.split(py_isspace).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
                    return Some(collapsed.chars().take(MAX_TEST_DESCRIPTION_LEN).collect());
                }
            }
        }
        None
    }

    /// The test-runner branch of `_extract_calls`: a Test node, its CONTAINS
    /// edge, and the call's subtree walked with the test as the function.
    fn js_test_block(
        &self,
        call: TsNode<'a>,
        cx: &Context<'py>,
        effective: &str,
        class: Option<&str>,
        depth: usize,
        plan: &ExtractPlan,
    ) -> PyResult<()> {
        let py = self.py;
        let line = call.start_position().row + 1;
        let base = match self.js_test_description(call) {
            Some(desc) if !desc.is_empty() => format!("{effective}:{desc}"),
            _ => effective.to_string(),
        };
        let synthetic = format!("{base}@L{line}");
        let qualified = self.js_qualify(cx, &synthetic, class)?;
        let node_info = parser_attr(py, &NODE_INFO, "code_review_graph.parser", "NodeInfo")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item(intern!(py, "kind"), intern!(py, "Test"))?;
        kwargs.set_item(intern!(py, "name"), &synthetic)?;
        kwargs.set_item(intern!(py, "file_path"), cx.file_path.clone())?;
        kwargs.set_item(intern!(py, "line_start"), line)?;
        kwargs.set_item(intern!(py, "line_end"), call.end_position().row + 1)?;
        kwargs.set_item(intern!(py, "language"), cx.language.clone())?;
        kwargs.set_item(intern!(py, "parent_name"), cx.enclosing_class.clone())?;
        kwargs.set_item(intern!(py, "is_test"), true)?;
        let node = node_info.call((), Some(&kwargs))?;
        cx.nodes.call_method1(intern!(py, "append"), (node,))?;
        let container = if cx.enclosing_func.is_truthy()? {
            let func: String = cx.enclosing_func.extract()?;
            PyString::new(py, &self.js_qualify(cx, &func, class)?).into_any()
        } else {
            cx.file_path.clone()
        };
        let edge_info = parser_attr(py, &EDGE_INFO, "code_review_graph.parser", "EdgeInfo")?;
        let edge = edge_info.call1((intern!(py, "CONTAINS"), container, qualified, cx.file_path.clone(), line))?;
        cx.edges.call_method1(intern!(py, "append"), (edge,))?;
        let inner = Context {
            source: cx.source.clone(),
            language: cx.language.clone(),
            file_path: cx.file_path.clone(),
            nodes: cx.nodes.clone(),
            edges: cx.edges.clone(),
            enclosing_class: cx.enclosing_class.clone(),
            enclosing_func: PyString::new(py, &synthetic).into_any(),
            import_map: cx.import_map.clone(),
            defined_names: cx.defined_names.clone(),
            go_receiver_bindings: py.None().into_bound(py),
            js: cx.js.clone(),
        };
        self.extract_walk(call, depth + 1, plan, &inner)
    }

    /// `_extract_calls` for JavaScript and TypeScript: the same nodes and
    /// edges, built here instead of in the Python method.
    /// `_resolve_call_target` for a bare JS/TS name: a local definition is
    /// qualified here, an imported one goes to Python (module resolution).
    fn js_name_target(&self, cx: &Context<'py>, call_name: &str) -> PyResult<Bound<'py, PyAny>> {
        let py = self.py;
        let name = PyString::new(py, call_name);
        Ok(if !cx.defined_names.is_none() && cx.defined_names.contains(&name)? {
            PyString::new(py, &self.js_qualify(cx, call_name, None)?).into_any()
        } else if !cx.import_map.is_none() && cx.import_map.contains(&name)? {
            let defined = if cx.defined_names.is_truthy()? {
                cx.defined_names.clone()
            } else {
                PyFrozenSet::empty(py)?.into_any()
            };
            self.callbacks.call_method1(
                intern!(py, "_resolve_call_target"),
                (name, cx.file_path.clone(), cx.language.clone(), cx.import_map.clone(), defined),
            )?
        } else {
            name.into_any()
        })
    }
    /// `_extract_value_references` for JS/TS: REFERENCES edges for known
    /// names in object values, shorthand properties, member assignments,
    /// array elements and call arguments.
    fn js_value_references(&self, child: TsNode<'a>, kind: &str, cx: &Context<'py>) -> PyResult<()> {
        let mut picked: Vec<TsNode<'a>> = Vec::new();
        match kind {
            "pair" => {
                let value = Self::children(child)
                    .into_iter()
                    .rev()
                    .find(|ch| !matches!(ch.kind(), ":" | "," | "comment"));
                picked.extend(value.filter(|v| v.kind() == "identifier"));
            }
            "shorthand_property_identifier" => picked.push(child),
            "assignment_expression" | "augmented_assignment" | "assignment" => {
                let children = Self::children(child);
                if children.len() < 3
                    || !matches!(
                        children[0].kind(),
                        "member_expression" | "subscript_expression" | "attribute" | "subscript"
                    )
                {
                    return Ok(());
                }
                let rhs = children.iter().rev().find(|ch| {
                    !matches!(ch.kind(), "=" | ":" | "," | "comment" | "type_annotation")
                });
                picked.extend(rhs.copied().filter(|r| r.kind() == "identifier"));
            }
            "array" | "list" | "arguments" | "argument_list" => picked.extend(
                Self::children(child).into_iter().filter(|ch| ch.kind() == "identifier"),
            ),
            _ => {}
        }
        if picked.is_empty() {
            return Ok(());
        }
        let py = self.py;
        let mut caller: Option<Bound<'py, PyAny>> = None;
        for node in picked {
            let name = self.text(node);
            if name.is_empty()
                || VALUE_REF_SKIP_NAMES.contains(&name.as_str())
                || crate::py_extract::py_isupper(&name)
                || name.chars().count() <= 1
            {
                continue;
            }
            let key = PyString::new(py, &name);
            let defined = !cx.defined_names.is_none() && cx.defined_names.contains(&key)?;
            if !defined && !(!cx.import_map.is_none() && cx.import_map.contains(&key)?) {
                continue;
            }
            let target = self.js_name_target(cx, &name)?;
            let source = match &caller {
                Some(c) => c.clone(),
                None => {
                    let c = if cx.enclosing_func.is_truthy()? {
                        let func: String = cx.enclosing_func.extract()?;
                        let class: Option<String> = if cx.enclosing_class.is_truthy()? {
                            Some(cx.enclosing_class.extract()?)
                        } else {
                            None
                        };
                        PyString::new(py, &self.js_qualify(cx, &func, class.as_deref())?).into_any()
                    } else {
                        cx.file_path.clone()
                    };
                    caller = Some(c.clone());
                    c
                }
            };
            let edge_info = parser_attr(py, &EDGE_INFO, "code_review_graph.parser", "EdgeInfo")?;
            let edge = edge_info.call1((
                intern!(py, "REFERENCES"),
                source,
                target,
                cx.file_path.clone(),
                node.start_position().row + 1,
            ))?;
            cx.edges.call_method1(intern!(py, "append"), (edge,))?;
        }
        Ok(())
    }
    /// The language is a `languages.toml` one (its names and calls differ).
    fn js_custom(&self, cx: &Context<'py>) -> PyResult<bool> {
        if let Some(custom) = cx.js.custom.get() {
            return Ok(*custom);
        }
        let customs = self.callbacks.getattr(intern!(self.py, "_custom_languages"))?;
        let custom = customs.contains(cx.language.clone())?;
        Ok(*cx.js.custom.get_or_init(|| custom))
    }
    fn prev_sibling(node: TsNode<'a>) -> Option<TsNode<'a>> {
        let parent = node.parent()?;
        let mut prev = None;
        for i in 0..parent.child_count() {
            let ch = parent.child(i)?;
            if ch.id() == node.id() {
                return prev;
            }
            prev = Some(ch);
        }
        None
    }
    /// Whether `_preceding_doc_comment` finds any comment sibling to read.
    fn js_has_doc_comment(node: TsNode<'a>) -> bool {
        let mut anchor = node;
        while let Some(parent) = anchor.parent() {
            if !matches!(parent.kind(), "export_statement" | "template_declaration") {
                break;
            }
            anchor = parent;
        }
        let mut current_line = anchor.start_position().row as i64;
        let mut sibling = Self::prev_sibling(anchor);
        while let Some(sib) = sibling {
            if (sib.end_position().row as i64) < current_line - 1 {
                return false;
            }
            match sib.kind() {
                "attribute_item" | "decorator" => {
                    current_line = sib.start_position().row as i64;
                    sibling = Self::prev_sibling(sib);
                }
                "comment" | "block_comment" | "line_comment" | "doc_comment" => return true,
                _ => return false,
            }
        }
        false
    }
    /// `_extract_functions` for JavaScript and TypeScript. `None` hands the
    /// node back to Python (custom languages, decorators, test-runner names).
    fn js_function(
        &self,
        child: TsNode<'a>,
        node: &dyn Fn() -> PyResult<Bound<'py, PyAny>>,
        cx: &Context<'py>,
        depth: usize,
        plan: &ExtractPlan,
    ) -> PyResult<Option<bool>> {
        let py = self.py;
        if self.js_custom(cx)? {
            return Ok(None);
        }
        let children = Self::children(child);
        if children.iter().any(|c| c.kind() == "modifiers")
            || child.parent().is_some_and(|p| p.kind() == "decorated_definition")
        {
            return Ok(None);
        }
        let Some(name_node) = children.iter().find(|c| {
            matches!(
                c.kind(),
                "identifier"
                    | "name"
                    | "type_identifier"
                    | "property_identifier"
                    | "simple_identifier"
                    | "constant"
                    | "field_identifier"
            )
        }) else {
            return Ok(Some(false));
        };
        let name = self.text(*name_node);
        if name.is_empty() {
            return Ok(Some(false));
        }
        if TEST_RUNNER_NAMES.contains(&name.as_str()) {
            return Ok(None);
        }
        let is_test = name.starts_with("test_")
            || name.starts_with("Test")
            || name.ends_with("_test")
            || name.contains(".test.")
            || name.contains(".spec.")
            || name.ends_with("_spec");
        let class: Option<String> = if cx.enclosing_class.is_truthy()? {
            Some(cx.enclosing_class.extract()?)
        } else {
            None
        };
        let qualified = self.js_qualify(cx, &name, class.as_deref())?;
        let params = children
            .iter()
            .find(|c| {
                matches!(
                    c.kind(),
                    "parameters" | "formal_parameters" | "parameter_list" | "formal_parameter_list"
                )
            })
            .map(|c| self.text(*c));
        let ret_type = children
            .iter()
            .find(|c| {
                matches!(c.kind(), "type" | "return_type" | "type_annotation" | "return_type_definition")
            })
            .map(|c| self.text(*c));
        let extra = PyDict::new(py);
        if child.kind() == "abstract_method_signature" {
            extra.set_item(intern!(py, "abstract"), true)?;
        }
        if Self::js_has_doc_comment(child) {
            let doc = self.callbacks.call_method1(
                intern!(py, "_get_docstring_summary"),
                (node()?, cx.language.clone()),
            )?;
            if doc.is_truthy()? {
                extra.set_item(intern!(py, "docstring"), doc)?;
            }
        }
        let line = child.start_position().row + 1;
        let node_info = parser_attr(py, &NODE_INFO, "code_review_graph.parser", "NodeInfo")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item(intern!(py, "kind"), if is_test { "Test" } else { "Function" })?;
        kwargs.set_item(intern!(py, "name"), &name)?;
        kwargs.set_item(intern!(py, "file_path"), cx.file_path.clone())?;
        kwargs.set_item(intern!(py, "line_start"), line)?;
        kwargs.set_item(intern!(py, "line_end"), child.end_position().row + 1)?;
        kwargs.set_item(intern!(py, "language"), cx.language.clone())?;
        kwargs.set_item(intern!(py, "parent_name"), cx.enclosing_class.clone())?;
        kwargs.set_item(intern!(py, "params"), params)?;
        kwargs.set_item(intern!(py, "return_type"), ret_type)?;
        kwargs.set_item(intern!(py, "modifiers"), py.None())?;
        kwargs.set_item(intern!(py, "is_test"), is_test)?;
        kwargs.set_item(intern!(py, "extra"), extra)?;
        kwargs.set_item(intern!(py, "identity_name"), &name)?;
        let info = node_info.call((), Some(&kwargs))?;
        cx.nodes.call_method1(intern!(py, "append"), (info,))?;
        let container = match &class {
            Some(class) => PyString::new(py, &self.js_qualify(cx, class, None)?).into_any(),
            None => cx.file_path.clone(),
        };
        let edge_info = parser_attr(py, &EDGE_INFO, "code_review_graph.parser", "EdgeInfo")?;
        let edge = edge_info.call1((intern!(py, "CONTAINS"), container, qualified, cx.file_path.clone(), line))?;
        cx.edges.call_method1(intern!(py, "append"), (edge,))?;
        let inner = Context {
            source: cx.source.clone(),
            language: cx.language.clone(),
            file_path: cx.file_path.clone(),
            nodes: cx.nodes.clone(),
            edges: cx.edges.clone(),
            enclosing_class: cx.enclosing_class.clone(),
            enclosing_func: PyString::new(py, &name).into_any(),
            import_map: cx.import_map.clone(),
            defined_names: cx.defined_names.clone(),
            go_receiver_bindings: py.None().into_bound(py),
            js: cx.js.clone(),
        };
        self.extract_walk(child, depth + 1, plan, &inner)?;
        Ok(Some(true))
    }
    /// The generic `_get_name` loop: the first direct child of a name kind.
    fn js_generic_name(&self, children: &[TsNode<'a>]) -> Option<String> {
        children
            .iter()
            .find(|c| {
                matches!(
                    c.kind(),
                    "identifier"
                        | "name"
                        | "type_identifier"
                        | "property_identifier"
                        | "simple_identifier"
                        | "constant"
                        | "field_identifier"
                )
            })
            .map(|c| self.text(*c))
    }
    /// `_get_bases` for JavaScript and TypeScript.
    fn js_bases(&self, children: &[TsNode<'a>]) -> Vec<String> {
        let mut clauses = Vec::new();
        for child in children {
            if child.kind() == "class_heritage" {
                clauses.extend(Self::children(*child));
            } else {
                clauses.push(*child);
            }
        }
        let mut bases = Vec::new();
        for clause in clauses {
            if !matches!(
                clause.kind(),
                "extends_clause" | "implements_clause" | "extends_type_clause"
            ) {
                continue;
            }
            for sub in Self::children(clause) {
                match sub.kind() {
                    "identifier" | "type_identifier" | "nested_identifier" => {
                        bases.push(self.text(sub))
                    }
                    "generic_type" => {
                        if let Some(head) = Self::children(sub).into_iter().find(|i| {
                            matches!(i.kind(), "type_identifier" | "nested_type_identifier")
                        }) {
                            bases.push(self.text(head));
                        }
                    }
                    _ => {}
                }
            }
        }
        bases
    }
    /// `_extract_classes` for JavaScript and TypeScript. `None` hands the
    /// node back to Python (custom languages, annotation modifiers).
    fn js_class(
        &self,
        child: TsNode<'a>,
        node: &dyn Fn() -> PyResult<Bound<'py, PyAny>>,
        cx: &Context<'py>,
        depth: usize,
        plan: &ExtractPlan,
    ) -> PyResult<Option<bool>> {
        let py = self.py;
        if self.js_custom(cx)? {
            return Ok(None);
        }
        let children = Self::children(child);
        if children.iter().any(|c| c.kind() == "modifiers") {
            return Ok(None);
        }
        let Some(name) = self.js_generic_name(&children).filter(|n| !n.is_empty()) else {
            return Ok(Some(false));
        };
        let class: Option<String> = if cx.enclosing_class.is_truthy()? {
            Some(cx.enclosing_class.extract()?)
        } else {
            None
        };
        let extra = PyDict::new(py);
        if plan.typescript
            && matches!(child.kind(), "interface_declaration" | "type_alias_declaration")
        {
            extra.set_item(intern!(py, "typescript_kind"), child.kind())?;
        }
        if Self::js_has_doc_comment(child) {
            let doc = self.callbacks.call_method1(
                intern!(py, "_get_docstring_summary"),
                (node()?, cx.language.clone()),
            )?;
            if doc.is_truthy()? {
                extra.set_item(intern!(py, "docstring"), doc)?;
            }
        }
        let line = child.start_position().row + 1;
        let node_info = parser_attr(py, &NODE_INFO, "code_review_graph.parser", "NodeInfo")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item(intern!(py, "kind"), intern!(py, "Class"))?;
        kwargs.set_item(intern!(py, "name"), &name)?;
        kwargs.set_item(intern!(py, "file_path"), cx.file_path.clone())?;
        kwargs.set_item(intern!(py, "line_start"), line)?;
        kwargs.set_item(intern!(py, "line_end"), child.end_position().row + 1)?;
        kwargs.set_item(intern!(py, "language"), cx.language.clone())?;
        kwargs.set_item(intern!(py, "parent_name"), cx.enclosing_class.clone())?;
        kwargs.set_item(intern!(py, "modifiers"), py.None())?;
        kwargs.set_item(intern!(py, "extra"), extra)?;
        let info = node_info.call((), Some(&kwargs))?;
        cx.nodes.call_method1(intern!(py, "append"), (info,))?;
        let edge_info = parser_attr(py, &EDGE_INFO, "code_review_graph.parser", "EdgeInfo")?;
        let container = match &class {
            Some(class) => PyString::new(py, &self.js_qualify(cx, class, None)?).into_any(),
            None => cx.file_path.clone(),
        };
        let qualified = PyString::new(py, &self.js_qualify(cx, &name, class.as_deref())?);
        let edge = edge_info.call1((
            intern!(py, "CONTAINS"),
            container,
            qualified.clone(),
            cx.file_path.clone(),
            line,
        ))?;
        cx.edges.call_method1(intern!(py, "append"), (edge,))?;
        for base in self.js_bases(&children) {
            let edge = edge_info.call1((
                intern!(py, "INHERITS"),
                qualified.clone(),
                base,
                cx.file_path.clone(),
                line,
                PyDict::new(py),
            ))?;
            cx.edges.call_method1(intern!(py, "append"), (edge,))?;
        }
        let recursive = match &class {
            Some(parent) => format!("{parent}.{name}"),
            None => name.clone(),
        };
        let inner = Context {
            source: cx.source.clone(),
            language: cx.language.clone(),
            file_path: cx.file_path.clone(),
            nodes: cx.nodes.clone(),
            edges: cx.edges.clone(),
            enclosing_class: PyString::new(py, &recursive).into_any(),
            enclosing_func: py.None().into_bound(py),
            import_map: cx.import_map.clone(),
            defined_names: cx.defined_names.clone(),
            go_receiver_bindings: py.None().into_bound(py),
            js: cx.js.clone(),
        };
        self.extract_walk(child, depth + 1, plan, &inner)?;
        Ok(Some(true))
    }
    fn js_call(
        &self,
        call: TsNode<'a>,
        cx: &Context<'py>,
        depth: usize,
        plan: &ExtractPlan,
    ) -> PyResult<CallOutcome> {
        let py = self.py;
        if self.js_dead_guard(call) {
            return Ok(CallOutcome::Skip);
        }
        let Some(mut call_name) = self.js_call_name(call) else {
            let custom = match cx.js.custom.get() {
                Some(custom) => *custom,
                None => {
                    let customs = self.callbacks.getattr(intern!(py, "_custom_languages"))?;
                    let custom = customs.contains(cx.language.clone())?;
                    *cx.js.custom.get_or_init(|| custom)
                }
            };
            return Ok(if custom { CallOutcome::Delegate } else { CallOutcome::Continue });
        };
        let test_path = match cx.js.test_path.get() {
            Some(test) => *test,
            None => {
                let test = self
                    .callbacks
                    .call_method1(intern!(py, "_is_test_path"), (cx.file_path.clone(),))?
                    .is_truthy()?;
                *cx.js.test_path.get_or_init(|| test)
            }
        };
        let class: Option<String> = if cx.enclosing_class.is_truthy()? {
            Some(cx.enclosing_class.extract()?)
        } else {
            None
        };
        if test_path {
            let effective = if TEST_RUNNER_NAMES.contains(&call_name.as_str()) {
                call_name.clone()
            } else {
                self.js_base_call_name(call).filter(|b| !b.is_empty()).unwrap_or_else(|| call_name.clone())
            };
            if TEST_RUNNER_NAMES.contains(&effective.as_str()) {
                self.js_test_block(call, cx, &effective, class.as_deref(), depth, plan)?;
                return Ok(CallOutcome::Skip);
            }
        }
        let caller = if cx.enclosing_func.is_truthy()? {
            let func: String = cx.enclosing_func.extract()?;
            PyString::new(py, &self.js_qualify(cx, &func, class.as_deref())?).into_any()
        } else {
            cx.file_path.clone()
        };
        let extra = PyDict::new(py);
        if let Some(member) = Self::js_callee(call).and_then(|c| self.js_static_member_path(c)) {
            extra.set_item(intern!(py, "member_call"), member)?;
        }
        let (receiver, method) = self.js_receiver_method(call);
        if let Some(method) = method.filter(|m| !m.is_empty()) {
            call_name = method;
        }
        let receiver = receiver.filter(|r| !r.is_empty());
        if let Some(receiver) = &receiver {
            extra.set_item(intern!(py, "receiver"), receiver)?;
        }
        let target = match (&receiver, &class) {
            (Some(r), Some(class)) if matches!(r.as_str(), "self" | "cls" | "this") => {
                PyString::new(py, &self.js_qualify(cx, &call_name, Some(class))?).into_any()
            }
            (Some(_), _) => PyString::new(py, &call_name).into_any(),
            (None, _) => self.js_name_target(cx, &call_name)?,
        };
        let edge_info = parser_attr(py, &EDGE_INFO, "code_review_graph.parser", "EdgeInfo")?;
        let line = call.start_position().row + 1;
        let edge = edge_info.call1((
            intern!(py, "CALLS"),
            caller,
            target,
            cx.file_path.clone(),
            line,
            extra,
        ))?;
        cx.edges.call_method1(intern!(py, "append"), (edge,))?;
        Ok(CallOutcome::Continue)
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn extract_walk<'py>(
    py: Python<'py>,
    parser: Bound<'py, PyAny>,
    plan: &Bound<'py, ExtractPlan>,
    root: &Bound<'py, Node>,
    source: Bound<'py, PyAny>,
    language: Bound<'py, PyAny>,
    file_path: Bound<'py, PyAny>,
    nodes: Bound<'py, PyAny>,
    edges: Bound<'py, PyAny>,
    enclosing_class: Bound<'py, PyAny>,
    enclosing_func: Bound<'py, PyAny>,
    import_map: Bound<'py, PyAny>,
    defined_names: Bound<'py, PyAny>,
    depth: usize,
    go_receiver_bindings: Bound<'py, PyAny>,
    max_depth: usize,
) -> PyResult<()> {
    let node = root.get();
    let tree = &node.tree;
    let bytes = tree.source.bind(py).as_bytes();
    let walk = Walk { py, tree, source: bytes, callbacks: parser, max_depth };
    let cx = Context {
        source,
        language,
        file_path,
        nodes,
        edges,
        enclosing_class,
        enclosing_func,
        import_map,
        defined_names,
        go_receiver_bindings,
        js: JsFacts::default(),
    };
    let ts_root = node.tree.arena().node(node.raw.0);
    walk.extract_walk(ts_root, depth, plan.get(), &cx)
}

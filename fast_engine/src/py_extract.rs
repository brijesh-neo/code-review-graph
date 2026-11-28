//! `CodeParser._extract_bytes` for one Python file, from the tree to rows.
//!
//! The walk of `_extract_from_tree` and every Python extractor it reaches
//! (`_extract_classes`, `_extract_functions`, `_extract_calls`,
//! `_extract_value_references`) run here, followed by the passes that only
//! rewrite those edges: `_apply_typed_call_targets`,
//! `_apply_python_receiver_evidence`, `_resolve_call_targets` and the
//! `TESTED_BY` mirror. What reads other files (import resolution, the
//! module a re-export comes from, the test-name rules) is the Python code,
//! called back at the same point. The file comes back as the bytes of
//! `rows::encode`, with no `NodeInfo` or `EdgeInfo` built.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use pyo3::IntoPyObjectExt;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};

use crate::rows;
use crate::{Node, TreeData};

type TsNode<'a> = tree_sitter::Node<'a>;

const NAME_TYPES: &[&str] = &[
    "identifier", "name", "type_identifier", "property_identifier",
    "simple_identifier", "constant", "field_identifier",
];
const PARAM_TYPES: &[&str] =
    &["parameters", "formal_parameters", "parameter_list", "formal_parameter_list"];
const RETURN_TYPES: &[&str] =
    &["type", "return_type", "type_annotation", "return_type_definition"];
const MEMBER_TYPES: &[&str] = &[
    "attribute", "member_expression", "field_expression", "selector_expression",
    "navigation_expression", "member_access_expression", "conditional_access_expression",
];
const MEMBER_NAME_TYPES: &[&str] = &[
    "identifier", "property_identifier", "field_identifier", "field_name",
    "simple_identifier",
];
const VALUE_REF_SKIP: &[&str] = &[
    "true", "false", "null", "undefined", "None", "True", "False", "self", "this", "cls",
    "super",
];
const EXPR_RECEIVER_KEY: &str = "\x00expr:";
const CLASS_IDENTITY_PREFIX: &str = "\x00python-class\x00";
const METHOD_SCOPE_KEY: &str = "__crg_method_scope__:";
const MAX_DOCSTRING_CHARS: usize = 400;

enum Val {
    Str(String),
    List(Vec<String>),
}

/// A dict in insertion order; `set` keeps an existing key where it is.
#[derive(Default)]
struct Extra(Vec<(&'static str, Val)>);

impl Extra {
    fn set(&mut self, key: &'static str, value: Val) {
        match self.0.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => self.0.push((key, value)),
        }
    }
    fn str(&self, key: &str) -> Option<&str> {
        self.0.iter().find(|(k, _)| *k == key).and_then(|(_, v)| match v {
            Val::Str(s) => Some(s.as_str()),
            Val::List(_) => None,
        })
    }
    fn json(&self) -> String {
        let mut out = String::from("{");
        for (i, (key, value)) in self.0.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            crate::json::push_str(&mut out, key);
            out.push_str(": ");
            match value {
                Val::Str(s) => crate::json::push_str(&mut out, s),
                Val::List(items) => {
                    out.push('[');
                    for (j, item) in items.iter().enumerate() {
                        if j > 0 {
                            out.push_str(", ");
                        }
                        crate::json::push_str(&mut out, item);
                    }
                    out.push(']');
                }
            }
        }
        out.push('}');
        out
    }
}

enum EdgeExtra {
    Map(Extra),
    /// Already `json.dumps` text, from a Python callback; no receiver keys.
    Raw(Arc<str>),
}

impl EdgeExtra {
    fn str(&self, key: &str) -> Option<&str> {
        match self {
            EdgeExtra::Map(m) => m.str(key),
            EdgeExtra::Raw(_) => None,
        }
    }
    fn json(&self) -> String {
        match self {
            EdgeExtra::Map(m) => m.json(),
            EdgeExtra::Raw(text) => text.to_string(),
        }
    }
}

struct E {
    kind: &'static str,
    source: String,
    target: String,
    line: i64,
    extra: EdgeExtra,
}

struct N {
    kind: &'static str,
    name: String,
    line_start: i64,
    line_end: i64,
    parent_name: Option<String>,
    params: Option<String>,
    return_type: Option<String>,
    modifiers: Option<String>,
    is_test: bool,
    extra: Extra,
    identity_name: Option<String>,
}

fn truthy(value: &Option<String>) -> Option<&str> {
    value.as_deref().filter(|s| !s.is_empty())
}

/// Python's `str.isspace()` for one character.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn py_strip(text: &str) -> &str {
    text.trim_matches(py_space)
}

/// Python's `str.isupper()`.
fn py_isupper(text: &str) -> bool {
    let mut cased = false;
    for c in text.chars() {
        if c.is_lowercase() {
            return false;
        }
        if c.is_uppercase() {
            cased = true;
        }
    }
    cased
}

/// `_clean_docstring_summary(raw, "python")`.
fn clean_docstring(raw: &str) -> String {
    let text = raw.replace("\r\n", "\n").replace('\r', "\n");
    let is_break = |c: char| {
        matches!(c, '\n' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}'
            | '\u{2028}' | '\u{2029}')
    };
    let mut paragraph: Vec<&str> = Vec::new();
    let mut started = false;
    for line in text.split(is_break) {
        let line = py_strip(line);
        if !started {
            if line.is_empty() {
                continue;
            }
            started = true;
        }
        if line.is_empty() {
            break;
        }
        if !paragraph.is_empty()
            && ["@param", "@return", "\\param", "\\return"].iter().any(|p| line.starts_with(p))
        {
            break;
        }
        paragraph.push(line);
    }
    let joined = paragraph.join(" ");
    let words: Vec<&str> = joined.split(py_space).filter(|w| !w.is_empty()).collect();
    words.join(" ").chars().take(MAX_DOCSTRING_CHARS).collect()
}

enum Literal {
    /// Not a `str` docstring.
    No,
    Value(String),
    /// A literal this evaluator does not handle; ask Python.
    Ask,
}

/// `ast.literal_eval` of one plain string literal.
fn eval_string(text: &[u8]) -> Literal {
    let Ok(text) = std::str::from_utf8(text) else { return Literal::No };
    if text.contains('\0') {
        return Literal::Ask;
    }
    let prefix_len = text.find(['\'', '"']).unwrap_or(text.len());
    let prefix = text[..prefix_len].to_ascii_lowercase();
    if prefix.contains('b') {
        return Literal::No;
    }
    let raw = match prefix.as_str() {
        "" | "u" => false,
        "r" => true,
        _ => return Literal::Ask,
    };
    let rest = &text[prefix_len..];
    let quote = &rest[..rest.len().min(1)];
    let triple = quote.repeat(3);
    let delimiter = if rest.len() >= 6 && rest.starts_with(&triple) { triple.as_str() } else { quote };
    if quote.is_empty()
        || rest.len() < 2 * delimiter.len()
        || !rest.ends_with(delimiter)
    {
        return Literal::Ask;
    }
    let body = &rest[delimiter.len()..rest.len() - delimiter.len()];
    if delimiter.len() == 1 && body.contains(['\n', '\r']) {
        return Literal::Ask;
    }
    if raw {
        return Literal::Value(body.to_string());
    }
    let mut out = String::with_capacity(body.len());
    let mut chars = body.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let Some(next) = chars.next() else { return Literal::Ask };
        match next {
            '\n' => {}
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
            }
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'a' => out.push('\x07'),
            'b' => out.push('\x08'),
            'f' => out.push('\x0c'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'v' => out.push('\x0b'),
            '0'..='7' => {
                let mut code = next.to_digit(8).unwrap();
                for _ in 0..2 {
                    match chars.peek().and_then(|d| d.to_digit(8)) {
                        Some(d) => {
                            code = code * 8 + d;
                            chars.next();
                        }
                        None => break,
                    }
                }
                match char::from_u32(code) {
                    Some(ch) => out.push(ch),
                    None => return Literal::Ask,
                }
            }
            'x' | 'u' | 'U' => {
                let width = match next { 'x' => 2, 'u' => 4, _ => 8 };
                let mut code: u32 = 0;
                for _ in 0..width {
                    match chars.next().and_then(|d| d.to_digit(16)) {
                        Some(d) => code = code * 16 + d,
                        None => return Literal::Ask,
                    }
                }
                match char::from_u32(code) {
                    Some(ch) => out.push(ch),
                    None => return Literal::Ask,
                }
            }
            'N' => return Literal::Ask,
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    Literal::Value(out)
}

struct Extractor<'py, 'a> {
    py: Python<'py>,
    tree: &'a Arc<TreeData>,
    source: &'a [u8],
    file: String,
    defined: HashSet<String>,
    imported: HashSet<String>,
    method_scopes: HashMap<usize, String>,
    unreachable: HashSet<(i64, i64)>,
    callbacks: Bound<'py, PyAny>,
    resolved: HashMap<String, String>,
    max_depth: usize,
    nodes: Vec<N>,
    edges: Vec<E>,
}

fn children<'t>(node: TsNode<'t>) -> Vec<TsNode<'t>> {
    let mut cursor = node.walk();
    node.children(&mut cursor).collect()
}

fn line(node: TsNode<'_>) -> i64 {
    node.start_position().row as i64 + 1
}

impl<'py, 'a> Extractor<'py, 'a> {
    fn text(&self, node: TsNode<'_>) -> String {
        let end = node.end_byte().min(self.source.len());
        let start = node.start_byte().min(end);
        String::from_utf8_lossy(&self.source[start..end]).into_owned()
    }

    fn wrap(&self, node: TsNode<'_>) -> PyResult<Bound<'py, Node>> {
        Bound::new(
            self.py,
            Node { raw: crate::RawNode(node.into_raw()), tree: Arc::clone(self.tree) },
        )
    }

    fn qualify(&self, name: &str, scope: Option<&str>) -> String {
        match scope.filter(|s| !s.is_empty()) {
            Some(scope) => format!("{}::{scope}.{name}", self.file),
            None => format!("{}::{name}", self.file),
        }
    }

    fn caller(&self, enclosing_class: &Option<String>, enclosing_func: &Option<String>) -> String {
        match truthy(enclosing_func) {
            Some(func) => self.qualify(func, enclosing_class.as_deref()),
            None => self.file.clone(),
        }
    }

    fn edge(&mut self, kind: &'static str, source: String, target: String, line: i64, extra: Extra) {
        self.edges.push(E { kind, source, target, line, extra: EdgeExtra::Map(extra) });
    }

    /// `_resolve_call_target` for Python.
    fn resolve(&mut self, name: &str) -> PyResult<String> {
        if self.defined.contains(name) {
            return Ok(format!("{}::{name}", self.file));
        }
        if !self.imported.contains(name) {
            return Ok(name.to_string());
        }
        if let Some(found) = self.resolved.get(name) {
            return Ok(found.clone());
        }
        let found: String =
            self.callbacks.call_method1(intern!(self.py, "resolve"), (name,))?.extract()?;
        self.resolved.insert(name.to_string(), found.clone());
        Ok(found)
    }

    fn decorators(&self, node: TsNode<'_>) -> Vec<String> {
        let mut names = Vec::new();
        if let Some(parent) = node.parent() {
            if parent.kind() == "decorated_definition" {
                for sibling in children(parent) {
                    if sibling.kind() == "decorator" {
                        let text = self.text(sibling);
                        names.push(py_strip(text.trim_start_matches('@')).to_string());
                    }
                }
            }
        }
        names
    }

    fn name(&self, node: TsNode<'_>) -> Option<String> {
        children(node)
            .into_iter()
            .find(|c| NAME_TYPES.contains(&c.kind()))
            .map(|c| self.text(c))
    }

    fn docstring(&self, node: TsNode<'_>) -> PyResult<Option<String>> {
        let Some(body) = node.child_by_field_name("body") else { return Ok(None) };
        let mut cursor = body.walk();
        let statement = body.named_children(&mut cursor).find(|c| c.kind() != "comment");
        let Some(mut expression) = statement else { return Ok(None) };
        if expression.kind() == "expression_statement" {
            let mut cursor = expression.walk();
            let named: Vec<_> = expression.named_children(&mut cursor).collect();
            if named.len() != 1 {
                return Ok(None);
            }
            expression = named[0];
        }
        let raw = match expression.kind() {
            "string" => {
                let end = expression.end_byte().min(self.source.len());
                let start = expression.start_byte().min(end);
                eval_string(&self.source[start..end])
            }
            "concatenated_string" | "parenthesized_expression" => Literal::Ask,
            _ => return Ok(None),
        };
        match raw {
            Literal::No => Ok(None),
            Literal::Value(raw) => {
                let summary = clean_docstring(&raw);
                Ok(if summary.is_empty() { None } else { Some(summary) })
            }
            Literal::Ask => self
                .callbacks
                .call_method1(intern!(self.py, "docstring"), (self.wrap(node)?,))?
                .extract(),
        }
    }

    fn walk(
        &mut self,
        root: TsNode<'a>,
        depth: usize,
        enclosing_class: &Option<String>,
        enclosing_func: &Option<String>,
    ) -> PyResult<()> {
        if depth > self.max_depth {
            return Ok(());
        }
        for child in children(root) {
            let kind = child.kind();
            match kind {
                "class_definition" => {
                    if self.class(child, enclosing_class, depth)? {
                        continue;
                    }
                }
                "function_definition" => {
                    if self.function(child, enclosing_class, depth)? {
                        continue;
                    }
                }
                "import_statement" | "import_from_statement" => {
                    if self.imports(child)? {
                        continue;
                    }
                }
                "call" => {
                    if self.call(child, enclosing_class, enclosing_func)? {
                        continue;
                    }
                }
                _ => {}
            }
            if matches!(
                kind,
                "pair" | "array" | "list" | "arguments" | "argument_list"
                    | "assignment_expression" | "augmented_assignment" | "assignment"
            ) {
                self.value_references(child, kind, enclosing_class, enclosing_func)?;
            }
            if child.child_count() > 0 {
                self.walk(child, depth + 1, enclosing_class, enclosing_func)?;
            }
        }
        Ok(())
    }

    fn class(
        &mut self,
        child: TsNode<'a>,
        enclosing_class: &Option<String>,
        depth: usize,
    ) -> PyResult<bool> {
        let Some(name) = self.name(child) else { return Ok(false) };
        let class_parent = enclosing_class.clone();
        let decorators = self.decorators(child);
        let mut extra = Extra::default();
        let modifiers = if decorators.is_empty() { None } else { Some(decorators.join(",")) };
        if !decorators.is_empty() {
            extra.set("decorators", Val::List(decorators));
        }
        if let Some(doc) = self.docstring(child)? {
            extra.set("docstring", Val::Str(doc));
        }
        let at = line(child);
        self.nodes.push(N {
            kind: "Class",
            name: name.clone(),
            line_start: at,
            line_end: child.end_position().row as i64 + 1,
            parent_name: class_parent.clone(),
            params: None,
            return_type: None,
            modifiers,
            is_test: false,
            extra,
            identity_name: None,
        });
        let qualified = self.qualify(&name, class_parent.as_deref());
        self.edge("CONTAINS", self.file.clone(), qualified.clone(), at, Extra::default());
        for part in children(child) {
            if part.kind() == "argument_list" {
                for arg in children(part) {
                    if matches!(arg.kind(), "identifier" | "attribute") {
                        let base = self.text(arg);
                        self.edge("INHERITS", qualified.clone(), base, at, Extra::default());
                    }
                }
            }
        }
        self.walk(child, depth + 1, &Some(name), &None)?;
        Ok(true)
    }

    fn function(
        &mut self,
        child: TsNode<'a>,
        enclosing_class: &Option<String>,
        depth: usize,
    ) -> PyResult<bool> {
        let Some(name) = self.name(child) else { return Ok(false) };
        let decorators = self.decorators(child);
        let is_test: bool = self
            .callbacks
            .call_method1(
                intern!(self.py, "is_test"),
                (name.as_str(), PyTuple::new(self.py, &decorators)?),
            )?
            .is_truthy()?;
        let parent_name = match self.method_scopes.get(&child.id()) {
            Some(scope) => Some(scope.clone()),
            None => enclosing_class.clone(),
        };
        let container_scope = match truthy(&parent_name) {
            Some(parent) => {
                let parts: Vec<&str> = parent.split('.').collect();
                Some(parts[parts.len().saturating_sub(2)..].join("."))
            }
            None => None,
        };
        let parts = children(child);
        let params = parts.iter().find(|c| PARAM_TYPES.contains(&c.kind())).map(|c| self.text(*c));
        let mut return_type =
            parts.iter().find(|c| RETURN_TYPES.contains(&c.kind())).map(|c| self.text(*c));
        if return_type.is_none() {
            if let Some(i) = parts.iter().position(|c| c.kind() == "->") {
                return_type = parts.get(i + 1).map(|c| self.text(*c));
            }
        }
        let qualified = self.qualify(&name, parent_name.as_deref());
        let mut extra = Extra::default();
        let modifiers = if decorators.is_empty() { None } else { Some(decorators.join(",")) };
        if !decorators.is_empty() {
            extra.set("decorators", Val::List(decorators));
        }
        if let Some(doc) = self.docstring(child)? {
            extra.set("docstring", Val::Str(doc));
        }
        let at = line(child);
        self.nodes.push(N {
            kind: if is_test { "Test" } else { "Function" },
            name: name.clone(),
            line_start: at,
            line_end: child.end_position().row as i64 + 1,
            parent_name: parent_name.clone(),
            params,
            return_type,
            modifiers,
            is_test,
            extra,
            identity_name: Some(name.clone()),
        });
        let container = match truthy(&container_scope) {
            Some(scope) => format!("{}::{scope}", self.file),
            None => self.file.clone(),
        };
        self.edge("CONTAINS", container, qualified, at, Extra::default());
        self.walk(child, depth + 1, &parent_name, &Some(name))?;
        Ok(true)
    }

    fn imports(&mut self, child: TsNode<'a>) -> PyResult<bool> {
        let found = self.callbacks.call_method1(intern!(self.py, "imports"), (self.wrap(child)?,))?;
        let found = found.cast::<PyList>()?;
        for item in found.iter() {
            let (target, at, extra): (String, i64, String) = item.extract()?;
            self.edges.push(E {
                kind: "IMPORTS_FROM",
                source: self.file.clone(),
                target,
                line: at,
                extra: EdgeExtra::Raw(Arc::from(extra)),
            });
        }
        Ok(!found.is_empty())
    }

    fn call_name(&self, node: TsNode<'_>) -> Option<String> {
        let first = node.child(0)?;
        match first.kind() {
            "identifier" | "simple_identifier" | "function" => Some(self.text(first)),
            kind if MEMBER_TYPES.contains(&kind) => {
                let parts = children(first);
                match parts.iter().rev().find(|c| MEMBER_NAME_TYPES.contains(&c.kind())) {
                    Some(c) => Some(self.text(*c)),
                    None => Some(self.text(first)),
                }
            }
            "scoped_identifier" | "qualified_identifier" | "qualified_name"
            | "namespace_operator" => Some(self.text(first)),
            _ => None,
        }
    }

    /// `_get_member_call_receiver_method` for Python.
    fn receiver_method(&self, node: TsNode<'_>) -> (Option<String>, Option<String>) {
        let callee = node.child_by_field_name("function").or_else(|| node.child(0));
        let Some(callee) = callee else { return (None, None) };
        if !matches!(callee.kind(), "attribute" | "member_expression") {
            return (None, None);
        }
        let object = callee.child_by_field_name("object");
        let property = callee
            .child_by_field_name("attribute")
            .or_else(|| callee.child_by_field_name("property"));
        let (Some(object), Some(property)) = (object, property) else { return (None, None) };
        let method = self.text(property);
        if matches!(object.kind(), "identifier" | "simple_identifier" | "self" | "this") {
            return (Some(self.text(object)), Some(method));
        }
        if matches!(object.kind(), "attribute" | "member_expression") {
            let root = object.child_by_field_name("object");
            let field = object
                .child_by_field_name("attribute")
                .or_else(|| object.child_by_field_name("property"));
            if let (Some(root), Some(field)) = (root, field) {
                if matches!(root.kind(), "identifier" | "self" | "this") {
                    let text = &self.source[root.start_byte()..root.end_byte()];
                    if text == b"self" || text == b"this" {
                        return (Some(self.text(field)), Some(method));
                    }
                }
            }
        }
        (None, Some(method))
    }

    fn call(
        &mut self,
        child: TsNode<'a>,
        enclosing_class: &Option<String>,
        enclosing_func: &Option<String>,
    ) -> PyResult<bool> {
        let position = (line(child), child.start_position().column as i64);
        if self.unreachable.contains(&position) {
            return Ok(true);
        }
        let Some(mut call_name) = self.call_name(child) else { return Ok(false) };
        if call_name.is_empty() {
            return Ok(false);
        }
        let caller = self.caller(enclosing_class, enclosing_func);
        let mut extra = Extra::default();
        let (receiver, method) = self.receiver_method(child);
        if let Some(method) = truthy(&method) {
            call_name = method.to_string();
        }
        let receiver = truthy(&receiver).map(str::to_string);
        let mut expression = false;
        if let Some(receiver) = &receiver {
            extra.set("receiver", Val::Str(receiver.clone()));
        } else if truthy(&method).is_some() {
            extra.set("receiver_form", Val::Str("expression".into()));
            expression = true;
        }
        let target = if matches!(receiver.as_deref(), Some("self" | "cls" | "this"))
            && truthy(enclosing_class).is_some()
        {
            self.qualify(&call_name, enclosing_class.as_deref())
        } else if receiver.is_some() || expression {
            call_name
        } else {
            self.resolve(&call_name)?
        };
        self.edge("CALLS", caller, target, position.0, extra);
        Ok(false)
    }

    fn reference(&mut self, name: String, caller: &str, at: i64) -> PyResult<()> {
        if name.is_empty() || VALUE_REF_SKIP.contains(&name.as_str()) {
            return Ok(());
        }
        if py_isupper(&name) || name.chars().count() <= 1 {
            return Ok(());
        }
        if !self.defined.contains(&name) && !self.imported.contains(&name) {
            return Ok(());
        }
        let target = self.resolve(&name)?;
        self.edge("REFERENCES", caller.to_string(), target, at, Extra::default());
        Ok(())
    }

    fn value_references(
        &mut self,
        child: TsNode<'a>,
        kind: &str,
        enclosing_class: &Option<String>,
        enclosing_func: &Option<String>,
    ) -> PyResult<()> {
        let caller = self.caller(enclosing_class, enclosing_func);
        let parts = children(child);
        match kind {
            "pair" => {
                let value = parts.iter().rev().find(|c| !matches!(c.kind(), ":" | "," | "comment"));
                if let Some(value) = value.filter(|v| v.kind() == "identifier") {
                    self.reference(self.text(*value), &caller, line(*value))?;
                }
            }
            "assignment_expression" | "augmented_assignment" | "assignment" => {
                if parts.len() < 3
                    || !matches!(
                        parts[0].kind(),
                        "member_expression" | "subscript_expression" | "attribute" | "subscript"
                    )
                {
                    return Ok(());
                }
                let rhs = parts
                    .iter()
                    .rev()
                    .find(|c| !matches!(c.kind(), "=" | ":" | "," | "comment" | "type_annotation"));
                if let Some(rhs) = rhs.filter(|r| r.kind() == "identifier") {
                    self.reference(self.text(*rhs), &caller, line(*rhs))?;
                }
            }
            "array" | "list" => {
                for part in parts.iter().filter(|c| c.kind() == "identifier") {
                    self.reference(self.text(*part), &caller, line(*part))?;
                }
            }
            _ => {
                for part in parts {
                    let node = if part.kind() == "keyword_argument" {
                        part.child_by_field_name("value")
                    } else {
                        Some(part)
                    };
                    if let Some(node) = node.filter(|n| n.kind() == "identifier") {
                        self.reference(self.text(node), &caller, line(node))?;
                    }
                }
            }
        }
        Ok(())
    }
}

type TypedTargets = HashMap<(i64, String, String), (Option<String>, String, String)>;
type Evidence = HashMap<(i64, String), (String, String)>;

/// `_apply_typed_call_targets` for Python.
fn apply_typed(edges: &mut [E], targets: &TypedTargets) {
    if targets.is_empty() {
        return;
    }
    for edge in edges.iter_mut() {
        if edge.kind != "CALLS" {
            continue;
        }
        let Some(receiver) = edge.extra.str("receiver").filter(|r| !r.is_empty()) else {
            continue;
        };
        let method = edge.target.rsplit('.').next().unwrap_or("");
        let method = method.rsplit("::").next().unwrap_or("");
        let key = (edge.line, receiver.to_string(), method.to_string());
        let Some((target, type_name, kind)) = targets.get(&key) else { continue };
        let EdgeExtra::Map(extra) = &mut edge.extra else { continue };
        extra.set("receiver_type", Val::Str(type_name.clone()));
        extra.set("receiver_resolution", Val::Str(kind.clone()));
        if let Some(target) = target {
            if kind == "constructed_receiver" {
                if let Some((scope, _)) = target.rsplit_once("::") {
                    if !scope.is_empty() {
                        extra.set("receiver_scope", Val::Str(scope.to_string()));
                    }
                }
            } else {
                edge.target = target.clone();
            }
        }
    }
}

/// `_apply_python_receiver_evidence`.
fn apply_evidence(cx: &mut Extractor<'_, '_>, evidence: &Evidence) -> PyResult<()> {
    let py = cx.py;
    let mut reexports: HashMap<(String, String), String> = HashMap::new();
    for edge in cx.edges.iter_mut() {
        if edge.kind != "CALLS" || edge.target.contains("::") {
            continue;
        }
        let receiver = edge.extra.str("receiver").filter(|r| !r.is_empty()).map(str::to_string);
        let form = edge.extra.str("receiver_form").filter(|r| !r.is_empty()).is_some();
        if receiver.is_none() && !form {
            continue;
        }
        let key = match receiver {
            Some(receiver) => (edge.line, receiver),
            None => (edge.line, format!("{EXPR_RECEIVER_KEY}{}", edge.target)),
        };
        let unknown = ("unknown".to_string(), String::new());
        let (kind, detail) = evidence.get(&key).unwrap_or(&unknown);
        let EdgeExtra::Map(extra) = &mut edge.extra else { continue };
        extra.set("receiver_binding", Val::Str(kind.clone()));
        if kind == "module" {
            let module = if detail.is_empty() {
                String::new()
            } else {
                let cache_key = (detail.clone(), edge.target.clone());
                match reexports.get(&cache_key) {
                    Some(found) => found.clone(),
                    None => {
                        let found: String = cx
                            .callbacks
                            .call_method1(intern!(py, "reexport"), (detail, &edge.target))?
                            .extract()?;
                        reexports.insert(cache_key, found.clone());
                        found
                    }
                }
            };
            extra.set("receiver_module", Val::Str(module));
        } else if kind == "class" {
            let identity = detail.strip_prefix(CLASS_IDENTITY_PREFIX).and_then(|rest| {
                let (file, class) = rest.split_once('\x00')?;
                (!file.is_empty() && !class.is_empty()).then_some((file, class))
            });
            match identity {
                Some((file, class)) => {
                    extra.set("receiver_class_file", Val::Str(file.to_string()));
                    extra.set("receiver_class", Val::Str(class.to_string()));
                }
                None => extra.set("receiver_class", Val::Str(detail.clone())),
            }
        }
    }
    Ok(())
}

/// `_resolve_call_targets` for a Python file.
fn resolve_targets(cx: &mut Extractor<'_, '_>) {
    let mut symbols: HashMap<String, Vec<(String, Option<String>)>> = HashMap::new();
    let mut source_scopes: HashMap<String, Option<String>> = HashMap::new();
    let mut leaves: HashSet<String> = HashSet::new();
    for node in &cx.nodes {
        if !matches!(node.kind, "Function" | "Class" | "Test") {
            continue;
        }
        let identity = node.identity_name.as_deref().unwrap_or(&node.name);
        let qualified = cx.qualify(identity, node.parent_name.as_deref());
        let entry = (qualified.clone(), node.parent_name.clone());
        let entries = symbols.entry(node.name.clone()).or_default();
        if !entries.contains(&entry) {
            entries.push(entry);
        }
        source_scopes.insert(qualified, node.parent_name.clone());
        if let Some(parent) = truthy(&node.parent_name) {
            if parent.contains('.') && node.kind != "Class" {
                leaves.insert(parent.rsplit('.').next().unwrap_or(parent).to_string());
            }
        }
    }
    let scopes: HashSet<String> = cx
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, "Function" | "Test"))
        .filter_map(|n| truthy(&n.parent_name))
        .filter(|p| leaves.contains(p.rsplit('.').next().unwrap_or(p)))
        .map(str::to_string)
        .collect();
    for edge in cx.edges.iter_mut() {
        if !matches!(edge.kind, "CALLS" | "REFERENCES") || edge.target.contains("::") {
            continue;
        }
        let receiver = edge.extra.str("receiver").map(str::to_string);
        let has_receiver = receiver.as_deref().is_some_and(|r| !r.is_empty())
            || edge.extra.str("receiver_form") == Some("expression");
        let scope = source_scopes.get(&edge.source).and_then(|s| s.as_deref());
        if let Some(scope) = scope.filter(|s| scopes.contains(*s)) {
            if !has_receiver || matches!(receiver.as_deref(), Some("self" | "this")) {
                let entries = symbols.get(&edge.target).map(Vec::as_slice).unwrap_or(&[]);
                let local: Vec<&String> = entries
                    .iter()
                    .filter(|(_, parent)| parent.as_deref() == Some(scope))
                    .map(|(q, _)| q)
                    .collect();
                if local.len() == 1 {
                    edge.target = local[0].clone();
                    continue;
                }
                if !entries.is_empty() && entries.iter().all(|(_, parent)| parent.is_some()) {
                    if let EdgeExtra::Map(extra) = &mut edge.extra {
                        extra.set("receiver_binding", Val::Str("class".into()));
                        extra.set("receiver_class", Val::Str(scope.to_string()));
                    }
                    continue;
                }
            }
        }
        if !has_receiver {
            if let Some(first) = symbols.get(&edge.target).and_then(|e| e.first()) {
                edge.target = first.0.clone();
            }
        }
    }
}

fn copy_extra(extra: &EdgeExtra) -> EdgeExtra {
    match extra {
        EdgeExtra::Raw(text) => EdgeExtra::Raw(Arc::clone(text)),
        EdgeExtra::Map(m) => EdgeExtra::Map(Extra(
            m.0.iter()
                .map(|(k, v)| {
                    (*k, match v {
                        Val::Str(s) => Val::Str(s.clone()),
                        Val::List(l) => Val::List(l.clone()),
                    })
                })
                .collect(),
        )),
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn python_extract_rows<'py>(
    py: Python<'py>,
    root: &Bound<'py, Node>,
    file_path: String,
    file_hash: String,
    line_end: i64,
    test_file: bool,
    import_map: &Bound<'py, PyDict>,
    defined_names: &Bound<'py, PyAny>,
    typed_targets: &Bound<'py, PyDict>,
    evidence: &Bound<'py, PyDict>,
    property_reads: &Bound<'py, PyList>,
    unreachable: &Bound<'py, PyAny>,
    callbacks: Bound<'py, PyAny>,
    max_depth: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let node = root.get();
    let tree = &node.tree;
    let source = tree.source.bind(py).as_bytes();
    let mut imported = HashSet::new();
    let mut method_scopes = HashMap::new();
    for (key, value) in import_map.iter() {
        let key: String = key.extract()?;
        if let Some(id) = key.strip_prefix(METHOD_SCOPE_KEY) {
            if let (Ok(id), Ok(scope)) = (id.parse::<usize>(), value.extract::<String>()) {
                method_scopes.insert(id, scope);
            }
        }
        imported.insert(key);
    }
    let defined: HashSet<String> =
        defined_names.try_iter()?.map(|n| n?.extract::<String>()).collect::<PyResult<_>>()?;
    let unreachable: HashSet<(i64, i64)> =
        unreachable.try_iter()?.map(|p| p?.extract()).collect::<PyResult<_>>()?;
    let mut typed: TypedTargets = HashMap::new();
    for (key, value) in typed_targets.iter() {
        typed.insert(key.extract()?, value.extract()?);
    }
    let mut found: Evidence = HashMap::new();
    for (key, value) in evidence.iter() {
        found.insert(key.extract()?, value.extract()?);
    }
    let mut cx = Extractor {
        py,
        tree,
        source,
        file: file_path,
        defined,
        imported,
        method_scopes,
        unreachable,
        callbacks,
        resolved: HashMap::new(),
        max_depth,
        nodes: Vec::new(),
        edges: Vec::new(),
    };
    let ts_root = unsafe { tree_sitter::Node::from_raw(node.raw.0) };
    cx.walk(ts_root, 0, &None, &None)?;
    apply_typed(&mut cx.edges, &typed);
    apply_evidence(&mut cx, &found)?;
    for item in property_reads.iter() {
        let (source, target, at, extra): (String, String, i64, String) = item.extract()?;
        let extra = EdgeExtra::Raw(Arc::from(extra));
        cx.edges.push(E { kind: "CALLS", source, target, line: at, extra });
    }
    resolve_targets(&mut cx);
    let mut test_names: HashSet<String> = HashSet::new();
    if test_file {
        test_names.insert(cx.qualify(&cx.file, None));
    }
    for n in cx.nodes.iter().filter(|n| n.is_test) {
        let identity = n.identity_name.as_deref().unwrap_or(&n.name);
        test_names.insert(cx.qualify(identity, n.parent_name.as_deref()));
    }
    if !test_names.is_empty() {
        let count = cx.edges.len();
        for i in 0..count {
            let edge = &cx.edges[i];
            if edge.kind == "CALLS" && test_names.contains(&edge.source) {
                let mirrored = E {
                    kind: "TESTED_BY",
                    source: edge.target.clone(),
                    target: edge.source.clone(),
                    line: edge.line,
                    extra: copy_extra(&edge.extra),
                };
                cx.edges.push(mirrored);
            }
        }
    }
    let file = cx.file.clone();
    let mut out = rows::FileRows { path: file.clone(), hash: file_hash, ..Default::default() };
    out.nodes.push(rows::Node {
        kind: "File".into(),
        name: file.clone(),
        file_path: file.clone(),
        line_start: 1,
        line_end,
        language: "python".into(),
        is_test: test_file,
        extra: "{}".into(),
        ..Default::default()
    });
    for n in cx.nodes.drain(..) {
        out.nodes.push(rows::Node {
            kind: n.kind.into(),
            name: n.name,
            file_path: file.clone(),
            line_start: n.line_start,
            line_end: n.line_end,
            language: "python".into(),
            parent_name: n.parent_name,
            params: n.params,
            return_type: n.return_type,
            modifiers: n.modifiers,
            is_test: n.is_test || test_file,
            extra: n.extra.json(),
            identity_name: n.identity_name,
        });
    }
    for e in cx.edges.drain(..) {
        out.edges.push(rows::Edge {
            kind: e.kind.into(),
            source: e.source,
            target: e.target,
            file_path: file.clone(),
            line: e.line,
            extra: e.extra.json(),
        });
    }
    Ok(PyBytes::new(py, &rows::encode(&out)))
}

/// The rows of one encoded file as tuples: `(path, hash, nodes, edges)`.
#[pyfunction]
pub fn decode_rows<'py>(py: Python<'py>, blob: &[u8]) -> PyResult<Bound<'py, PyTuple>> {
    let decoded = rows::decode(blob).map_err(pyo3::exceptions::PyValueError::new_err)?;
    let nodes = PyList::empty(py);
    for n in decoded.nodes {
        let fields = [
            n.kind.into_bound_py_any(py)?, n.name.into_bound_py_any(py)?,
            n.file_path.into_bound_py_any(py)?, n.line_start.into_bound_py_any(py)?,
            n.line_end.into_bound_py_any(py)?, n.language.into_bound_py_any(py)?,
            n.parent_name.into_bound_py_any(py)?, n.params.into_bound_py_any(py)?,
            n.return_type.into_bound_py_any(py)?, n.modifiers.into_bound_py_any(py)?,
            n.is_test.into_bound_py_any(py)?, n.extra.into_bound_py_any(py)?,
            n.identity_name.into_bound_py_any(py)?,
        ];
        nodes.append(PyTuple::new(py, fields)?)?;
    }
    let edges = PyList::empty(py);
    for e in decoded.edges {
        edges.append((e.kind, e.source, e.target, e.file_path, e.line, e.extra))?;
    }
    PyTuple::new(py, [
        decoded.path.into_bound_py_any(py)?, decoded.hash.into_bound_py_any(py)?,
        nodes.into_any(), edges.into_any(),
    ])
}

const SCOPE_FREE_TYPES: &[&str] = &[
    "expression_statement", "return_statement", "raise_statement", "assert_statement",
    "delete_statement", "decorator", "parameters", "argument_list", "comment",
];

/// `CodeParser._index_ambiguous_method_scopes` for Python: the full scope of
/// every method whose leaf class name belongs to more than one class,
/// inserted into `import_map` in the same order.
#[pyfunction]
pub fn python_ambiguous_method_scopes<'py>(
    py: Python<'py>,
    root: &Bound<'py, Node>,
    import_map: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let node = root.get();
    let source = node.tree.source.bind(py).as_bytes();
    let ts = unsafe { TsNode::from_raw(node.raw.0) };
    let mut scopes: HashMap<String, HashSet<String>> = HashMap::new();
    let mut methods: Vec<(usize, String)> = Vec::new();
    let mut pending: Vec<(TsNode<'_>, String)> = vec![(ts, String::new())];
    while let Some((node, mut scope)) = pending.pop() {
        let kind = node.kind();
        if kind == "class_definition" {
            let name = children(node).into_iter().find(|c| NAME_TYPES.contains(&c.kind())).map(
                |c| {
                    let end = c.end_byte().min(source.len());
                    let start = c.start_byte().min(end);
                    String::from_utf8_lossy(&source[start..end]).into_owned()
                },
            );
            if let Some(name) = name.filter(|n| !n.is_empty()) {
                scope = if scope.is_empty() { name.clone() } else { format!("{scope}.{name}") };
                scopes.entry(name).or_default().insert(scope.clone());
            }
        }
        if kind == "function_definition" && !scope.is_empty() {
            methods.push((node.id(), scope.clone()));
        } else if SCOPE_FREE_TYPES.contains(&kind) && !node.has_error() {
            continue;
        }
        let mut cursor = node.walk();
        let named: Vec<_> = node.named_children(&mut cursor).collect();
        for child in named.into_iter().rev() {
            if child.child_count() > 0 {
                pending.push((child, scope.clone()));
            }
        }
    }
    for (id, scope) in methods {
        let leaf = scope.rsplit('.').next().unwrap_or("");
        if scopes.get(leaf).is_some_and(|s| s.len() > 1) {
            import_map.set_item(format!("{METHOD_SCOPE_KEY}{id}"), scope)?;
        }
    }
    Ok(())
}

/// `(path, node count, edge count)` of an encoded file, without building rows.
#[pyfunction]
pub fn rows_counts(blob: &[u8]) -> PyResult<(String, usize, usize)> {
    let decoded = rows::decode(blob).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((decoded.path, decoded.nodes.len(), decoded.edges.len()))
}

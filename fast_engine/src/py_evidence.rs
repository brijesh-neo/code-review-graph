//! What a Python binding or expression says a name holds: the native form of
//! `CodeParser._python_binding_targets`, `_python_binding_evidence`,
//! `_python_call_evidence`, `_python_constructor_class`,
//! `_python_expression_class_evidence`, `_python_expression_receiver_evidence`
//! and `_collect_python_class_fields`.
//!
//! Whatever another file decides (return annotations, property definitions,
//! class identities, the module a dotted path names) is asked of the Python
//! side through one callback per question, cached for the file being parsed.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::ops::Deref;

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};

use crate::python_receivers::{base_type_name, py_strip, Walk};

type TsNode<'a> = tree_sitter::Node<'a>;

const TARGET_PATTERN_TYPES: &[&str] =
    &["list", "list_pattern", "pattern_list", "tuple", "tuple_pattern"];
const SPLAT_PATTERN_TYPES: &[&str] = &["list_splat", "list_splat_pattern"];
const LITERAL_VALUE_TYPES: &[&str] = &[
    "concatenated_string",
    "dictionary",
    "dictionary_comprehension",
    "false",
    "float",
    "generator_expression",
    "integer",
    "list",
    "list_comprehension",
    "set",
    "set_comprehension",
    "string",
    "true",
    "tuple",
];
const TUPLE_ANNOTATION_NAMES: &[&str] = &["Tuple", "tuple"];
const CLASS_IDENTITY_PREFIX: &str = "\x00python-class\x00";

/// One piece of receiver evidence, the `(kind, detail)` pair of the Python
/// side.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Ev {
    Class(String),
    Module(String),
    Builtin,
    Unknown,
}

impl Ev {
    pub(crate) fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let (kind, detail) = match self {
            Ev::Class(name) => (intern!(py, "class"), PyString::new(py, name)),
            Ev::Module(file) => (intern!(py, "module"), PyString::new(py, file)),
            Ev::Builtin => (intern!(py, "builtin"), intern!(py, "").clone()),
            Ev::Unknown => (intern!(py, "unknown"), intern!(py, "").clone()),
        };
        PyTuple::new(py, [kind.clone(), detail])
    }

    pub(crate) fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Ev> {
        let kind: String = value.get_item(0)?.extract()?;
        let detail: String = value.get_item(1)?.extract()?;
        Ok(match kind.as_str() {
            "class" => Ev::Class(detail),
            "module" => Ev::Module(detail),
            "builtin" => Ev::Builtin,
            _ => Ev::Unknown,
        })
    }
}

/// `CodeParser._merge_python_evidence`.
pub(crate) fn merge_evidence(found: &[Ev]) -> Ev {
    let mut classes: Vec<&str> = Vec::new();
    let mut modules: Vec<&str> = Vec::new();
    let mut builtin = false;
    for item in found {
        match item {
            Ev::Class(name) if !classes.contains(&name.as_str()) => classes.push(name),
            Ev::Module(file) if !modules.contains(&file.as_str()) => modules.push(file),
            Ev::Builtin => builtin = true,
            _ => {}
        }
    }
    let kinds = usize::from(!classes.is_empty())
        + usize::from(!modules.is_empty())
        + usize::from(builtin);
    if kinds != 1 {
        return Ev::Unknown;
    }
    if classes.len() == 1 {
        return Ev::Class(classes[0].to_string());
    }
    if modules.len() == 1 {
        return Ev::Module(modules[0].to_string());
    }
    if builtin {
        return Ev::Builtin;
    }
    Ev::Unknown
}

/// `_python_qualified_class_identity`.
fn qualified_class_identity(file_path: &str, class_name: &str) -> String {
    format!("{CLASS_IDENTITY_PREFIX}{file_path}\x00{class_name}")
}

/// The fields of `_PyReceiverContext` the evidence rules read.
pub(crate) struct Ctx {
    file_path: String,
    class_names: HashSet<String>,
    imported_names: HashSet<String>,
    module_bindings: HashMap<String, Vec<String>>,
    symbol_origins: HashMap<String, String>,
    symbol_names: HashMap<String, String>,
    local_returns: HashMap<String, String>,
}

impl Ctx {
    pub(crate) fn from_py(context: &Bound<'_, PyAny>) -> PyResult<Ctx> {
        let py = context.py();
        let names = |attr: &Bound<'_, PyString>| -> PyResult<HashSet<String>> {
            context.getattr(attr)?.extract()
        };
        let mapping = |attr: &Bound<'_, PyString>| -> PyResult<HashMap<String, String>> {
            context.getattr(attr)?.extract()
        };
        let mut module_bindings = HashMap::new();
        let bindings = context.getattr(intern!(py, "module_bindings"))?;
        for item in bindings.cast::<PyDict>()?.iter() {
            let (name, files) = item;
            let mut list: Vec<String> = Vec::new();
            for file in files.try_iter()? {
                list.push(file?.extract()?);
            }
            module_bindings.insert(name.extract::<String>()?, list);
        }
        Ok(Ctx {
            file_path: context.getattr(intern!(py, "file_path"))?.extract()?,
            class_names: names(intern!(py, "class_names"))?,
            imported_names: names(intern!(py, "imported_names"))?,
            module_bindings,
            symbol_origins: mapping(intern!(py, "symbol_origins"))?,
            symbol_names: mapping(intern!(py, "symbol_names"))?,
            local_returns: mapping(intern!(py, "local_returns"))?,
        })
    }
}

/// A property's defining file, class and return annotation.
pub(crate) type PropertyDefinition = Option<(String, String, String)>;

/// The receiver walk's view of one file: the tree walk plus its context and
/// the per-file answers to the cross-file questions.
pub(crate) struct Receivers<'py, 'a> {
    pub(crate) walk: Walk<'py, 'a>,
    pub(crate) ctx: Ctx,
    module_returns: RefCell<HashMap<String, Bound<'py, PyAny>>>,
    properties: RefCell<HashMap<(String, String), PropertyDefinition>>,
    identities: RefCell<HashMap<String, Bound<'py, PyAny>>>,
    dotted_modules: RefCell<HashMap<String, Option<String>>>,
}

impl<'py, 'a> Deref for Receivers<'py, 'a> {
    type Target = Walk<'py, 'a>;

    fn deref(&self) -> &Walk<'py, 'a> {
        &self.walk
    }
}

/// The scope a binding is read in: absent for a class-field binding, which
/// reads no scope at all.
pub(crate) struct ScopeView<'s, 'py> {
    pub(crate) env: Option<&'s Bound<'py, PyDict>>,
    pub(crate) class_fields: Option<&'s Bound<'py, PyDict>>,
    pub(crate) current_class: Option<&'s str>,
    pub(crate) instance_receiver: Option<&'s str>,
    pub(crate) class_receiver: Option<&'s str>,
}

const NO_SCOPE: ScopeView<'static, 'static> = ScopeView {
    env: None,
    class_fields: None,
    current_class: None,
    instance_receiver: None,
    class_receiver: None,
};

fn named_children(node: TsNode<'_>) -> Vec<TsNode<'_>> {
    let mut cursor = node.walk();
    node.named_children(&mut cursor).collect()
}

/// `_python_tuple_annotation_elements`.
fn tuple_annotation_elements(annotation: &str) -> Option<Vec<&str>> {
    let opening = annotation.find('[')?;
    let trimmed = annotation.trim_end_matches(|c: char| {
        c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
    });
    if !trimmed.ends_with(']') {
        return None;
    }
    let head = py_strip(&annotation[..opening]);
    let head = head.rsplit('.').next().unwrap_or(head);
    if !TUPLE_ANNOTATION_NAMES.contains(&head) {
        return None;
    }
    // ``annotation.rstrip()[opening + 1:-1]``: empty when the ``[`` is the
    // closing ``]`` itself.
    let end = trimmed.len() - 1;
    let inner = if opening < end { &trimmed[opening + 1..end] } else { "" };
    let mut elements = Vec::new();
    let mut depth: i64 = 0;
    let mut start = 0;
    let mut quote: Option<char> = None;
    for (position, character) in inner.char_indices() {
        if let Some(open) = quote {
            if character == open {
                quote = None;
            }
            continue;
        }
        match character {
            '"' | '\'' => quote = Some(character),
            '[' | '(' | '{' => depth += 1,
            ']' | ')' | '}' => depth -= 1,
            ',' if depth == 0 => {
                elements.push(py_strip(&inner[start..position]));
                start = position + 1;
            }
            _ => {}
        }
    }
    elements.push(py_strip(&inner[start..]));
    Some(elements.into_iter().filter(|element| !element.is_empty()).collect())
}

/// `_python_annotation_at_path`.
fn annotation_at_path<'s>(annotation: &'s str, path: &[usize]) -> Option<&'s str> {
    let mut current = py_strip(annotation);
    let mut chars = current.chars();
    if let (Some(first), Some(last)) = (chars.next(), chars.next_back()) {
        if (first == '"' || first == '\'') && last == first {
            current = py_strip(&current[1..current.len() - 1]);
        }
    }
    for &index in path {
        let elements = tuple_annotation_elements(current)?;
        if elements.len() == 2 && elements[1] == "..." {
            current = elements[0];
            continue;
        }
        current = elements.get(index)?;
    }
    Some(current)
}

fn annotation_evidence(annotation: &str) -> Ev {
    match base_type_name(annotation) {
        Some(name) => Ev::Class(name.to_string()),
        None => Ev::Builtin,
    }
}

impl<'py, 'a> Receivers<'py, 'a> {
    pub(crate) fn new(walk: Walk<'py, 'a>, ctx: Ctx) -> Self {
        Receivers {
            walk,
            ctx,
            module_returns: RefCell::new(HashMap::new()),
            properties: RefCell::new(HashMap::new()),
            identities: RefCell::new(HashMap::new()),
            dotted_modules: RefCell::new(HashMap::new()),
        }
    }

    /// `_python_binding_target_name`.
    fn binding_target_name(&self, left: TsNode<'_>) -> Option<String> {
        match left.kind() {
            "identifier" => Some(self.text(left)),
            "attribute" => {
                let object = left.child_by_field_name("object")?;
                let attribute = left.child_by_field_name("attribute")?;
                if matches!(self.raw_text(object), b"self" | b"cls") {
                    Some(self.text(attribute))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// `_python_binding_targets`.
    pub(crate) fn binding_targets(&self, left: Option<TsNode<'_>>) -> Vec<(String, Vec<usize>)> {
        let mut found = Vec::new();
        let mut path = Vec::new();
        self.visit_targets(left, &mut path, 0, &mut found);
        found
    }

    fn visit_targets(
        &self,
        node: Option<TsNode<'_>>,
        path: &mut Vec<usize>,
        depth: usize,
        found: &mut Vec<(String, Vec<usize>)>,
    ) {
        let Some(node) = node else { return };
        if depth > 8 {
            return;
        }
        let kind = node.kind();
        if kind == "parenthesized_expression" {
            let inner = named_children(node);
            if inner.len() == 1 {
                self.visit_targets(Some(inner[0]), path, depth + 1, found);
            }
            return;
        }
        if TARGET_PATTERN_TYPES.contains(&kind) {
            for (index, child) in named_children(node).into_iter().enumerate() {
                if SPLAT_PATTERN_TYPES.contains(&child.kind()) {
                    return;
                }
                path.push(index);
                self.visit_targets(Some(child), path, depth + 1, found);
                path.pop();
            }
            return;
        }
        if let Some(name) = self.binding_target_name(node) {
            found.push((name, path.clone()));
        }
    }

    /// `_python_target_is_attribute`.
    fn target_is_attribute(&self, left: Option<TsNode<'_>>, name: &str) -> bool {
        let Some(left) = left else { return false };
        if left.kind() == "attribute" {
            return true;
        }
        named_children(left).into_iter().any(|node| {
            node.kind() == "attribute"
                && node
                    .child_by_field_name("attribute")
                    .is_some_and(|attribute| self.text(attribute) == name)
        })
    }

    /// `_python_binding_evidence`.
    pub(crate) fn binding_evidence(
        &self,
        value: Option<TsNode<'_>>,
        type_node: Option<TsNode<'_>>,
        path: &[usize],
        scope: &ScopeView<'_, 'py>,
    ) -> PyResult<Option<Ev>> {
        if let Some(type_node) = type_node {
            let text = self.text(type_node);
            return Ok(annotation_at_path(&text, path).map(annotation_evidence));
        }
        let Some(value) = value else { return Ok(None) };
        let kind = value.kind();
        if kind == "none" {
            return Ok(None);
        }
        if (kind == "tuple" || kind == "list") && !path.is_empty() {
            let elements = named_children(value);
            let Some(element) = elements.get(path[0]) else {
                return Ok(Some(Ev::Unknown));
            };
            return self.binding_evidence(Some(*element), None, &path[1..], scope);
        }
        if LITERAL_VALUE_TYPES.contains(&kind) {
            return Ok(Some(Ev::Builtin));
        }
        if kind == "call" {
            return Ok(Some(self.call_evidence(value, path)?));
        }
        if kind == "attribute" {
            return Ok(Some(
                self.expression_class_evidence(Some(value), scope)?.unwrap_or(Ev::Unknown),
            ));
        }
        Ok(Some(Ev::Unknown))
    }

    /// `_python_call_evidence`.
    fn call_evidence(&self, call: TsNode<'_>, path: &[usize]) -> PyResult<Ev> {
        let Some(callee) = call.child_by_field_name("function") else {
            return Ok(Ev::Unknown);
        };
        if let Some(annotation) = self.callee_return_annotation(callee)? {
            return Ok(match annotation_at_path(&annotation, path) {
                Some(element) => annotation_evidence(element),
                None => Ev::Unknown,
            });
        }
        if !path.is_empty() {
            return Ok(Ev::Unknown);
        }
        Ok(match self.constructor_class(Some(callee)) {
            Some(name) => Ev::Class(name),
            None => Ev::Unknown,
        })
    }

    /// `_python_unwrap_callee`.
    fn unwrap_callee<'t>(node: Option<TsNode<'t>>) -> Option<TsNode<'t>> {
        let mut node = node;
        for _ in 0..4 {
            let current = node?;
            let kind = current.kind();
            if SPLAT_PATTERN_TYPES.contains(&kind) || kind == "parenthesized_expression" {
                let named = named_children(current);
                node = if named.len() == 1 { Some(named[0]) } else { None };
                continue;
            }
            return Some(current);
        }
        None
    }

    /// `_python_dotted_root`.
    fn dotted_root(&self, node: Option<TsNode<'_>>) -> Option<String> {
        let mut node = node;
        for _ in 0..8 {
            let current = node?;
            match current.kind() {
                "identifier" => return Some(self.text(current)),
                "attribute" => node = current.child_by_field_name("object"),
                _ => return None,
            }
        }
        None
    }

    /// `_python_constructor_class`.
    fn constructor_class(&self, callee: Option<TsNode<'_>>) -> Option<String> {
        let callee = Self::unwrap_callee(callee)?;
        let ctx = &self.ctx;
        if callee.kind() == "identifier" {
            let name = self.text(callee);
            if ctx.class_names.contains(&name) || ctx.imported_names.contains(&name) {
                return Some(name);
            }
            return None;
        }
        if callee.kind() != "attribute" {
            return None;
        }
        let attribute = callee.child_by_field_name("attribute")?;
        let name = self.text(attribute);
        let root = self.dotted_root(callee.child_by_field_name("object"))?;
        if !ctx.module_bindings.contains_key(&root) && !ctx.imported_names.contains(&root) {
            return None;
        }
        if ctx.class_names.contains(&name) {
            return Some(name);
        }
        if name.chars().next().is_some_and(char::is_uppercase) {
            Some(name)
        } else {
            None
        }
    }

    /// `_python_module_return_annotations(module_file).get(name)`.
    fn module_return(&self, module_file: &str, name: &str) -> PyResult<Option<String>> {
        let annotations = {
            let mut cache = self.module_returns.borrow_mut();
            match cache.get(module_file) {
                Some(found) => found.clone(),
                None => {
                    let found = self
                        .call(intern!(self.py, "module_returns"), (module_file,))?;
                    cache.insert(module_file.to_string(), found.clone());
                    found
                }
            }
        };
        let found = annotations.call_method1(intern!(self.py, "get"), (name,))?;
        if found.is_none() {
            return Ok(None);
        }
        Ok(Some(found.extract()?))
    }

    /// `_python_callee_return_annotation`.
    fn callee_return_annotation(&self, callee: TsNode<'_>) -> PyResult<Option<String>> {
        let ctx = &self.ctx;
        if callee.kind() == "identifier" {
            let name = self.text(callee);
            if let Some(local) = ctx.local_returns.get(&name) {
                return Ok(Some(local.clone()));
            }
            return match ctx.symbol_origins.get(&name) {
                Some(origin) if !origin.is_empty() => self.module_return(origin, &name),
                _ => Ok(None),
            };
        }
        if callee.kind() != "attribute" {
            return Ok(None);
        }
        let attribute = callee.child_by_field_name("attribute");
        let object = callee.child_by_field_name("object");
        let (Some(attribute), Some(object)) = (attribute, object) else {
            return Ok(None);
        };
        if object.kind() != "identifier" {
            return Ok(None);
        }
        match ctx.module_bindings.get(&self.text(object)) {
            Some(files) if files.len() == 1 => {
                self.module_return(&files[0], &self.text(attribute))
            }
            _ => Ok(None),
        }
    }

    /// `_python_property_definition`, asked once per owner and member.
    pub(crate) fn property_definition(
        &self,
        owner_type: &str,
        member: &str,
    ) -> PyResult<PropertyDefinition> {
        let key = (owner_type.to_string(), member.to_string());
        if let Some(found) = self.properties.borrow().get(&key) {
            return Ok(found.clone());
        }
        let found = self.call(
            intern!(self.py, "property_definition"),
            (owner_type, member),
        )?;
        let definition: PropertyDefinition =
            if found.is_none() { None } else { Some(found.extract()?) };
        self.properties.borrow_mut().insert(key, definition.clone());
        Ok(definition)
    }

    /// `_python_module_class_identities(module_file).get(name)`.
    fn class_identity(&self, module_file: &str, name: &str) -> PyResult<Option<(String, String)>> {
        let identities = {
            let mut cache = self.identities.borrow_mut();
            match cache.get(module_file) {
                Some(found) => found.clone(),
                None => {
                    let found = self
                        .call(intern!(self.py, "class_identities"), (module_file,))?;
                    cache.insert(module_file.to_string(), found.clone());
                    found
                }
            }
        };
        let found = identities.call_method1(intern!(self.py, "get"), (name,))?;
        if found.is_none() {
            return Ok(None);
        }
        Ok(Some(found.extract()?))
    }

    /// `_python_expression_class_evidence`.
    pub(crate) fn expression_class_evidence(
        &self,
        expression: Option<TsNode<'_>>,
        scope: &ScopeView<'_, 'py>,
    ) -> PyResult<Option<Ev>> {
        let Some(expression) = expression else { return Ok(None) };
        let ctx = &self.ctx;
        let current_class = scope.current_class.filter(|name| !name.is_empty());
        if expression.kind() == "identifier" {
            let name = self.text(expression);
            if Some(name.as_str()) == scope.class_receiver
                || Some(name.as_str()) == scope.instance_receiver
            {
                return Ok(current_class.map(|class| Ev::Class(class.to_string())));
            }
            if ctx.class_names.contains(&name) || ctx.imported_names.contains(&name) {
                return Ok(None);
            }
            return match scope.env {
                Some(env) => match env.get_item(name.as_str())? {
                    Some(found) => Ok(Some(Ev::from_py(&found)?)),
                    None => Ok(None),
                },
                None => Ok(None),
            };
        }
        if expression.kind() != "attribute" {
            return Ok(None);
        }
        let owner = expression.child_by_field_name("object");
        let Some(attribute) = expression.child_by_field_name("attribute") else {
            return Ok(None);
        };
        let Some(Ev::Class(owner_class)) = self.expression_class_evidence(owner, scope)? else {
            return Ok(None);
        };
        let member = self.text(attribute);
        let is_class_receiver = match (owner, scope.class_receiver) {
            (Some(owner), Some(receiver)) => {
                owner.kind() == "identifier" && self.text(owner) == receiver
            }
            _ => false,
        };
        if is_class_receiver && self.property_definition(&owner_class, &member)?.is_some() {
            // A classmethod receives a class object. Reading a property through
            // that object returns the descriptor; it does not invoke the getter.
            return Ok(Some(Ev::Unknown));
        }
        if scope.current_class == Some(owner_class.as_str()) {
            if let Some(fields) = scope.class_fields {
                if let Some(found) = fields.get_item(member.as_str())? {
                    let found = Ev::from_py(&found)?;
                    if matches!(found, Ev::Class(_)) {
                        return Ok(Some(found));
                    }
                }
            }
        }
        let Some((defining_file, _, annotation)) =
            self.property_definition(&owner_class, &member)?
        else {
            return Ok(None);
        };
        if annotation.is_empty() {
            return Ok(Some(Ev::Unknown));
        }
        let Some(type_name) = base_type_name(&annotation) else {
            return Ok(Some(Ev::Builtin));
        };
        if defining_file == ctx.file_path {
            return Ok(Some(match ctx.symbol_origins.get(type_name) {
                Some(origin) if !origin.is_empty() => {
                    if ctx.class_names.contains(type_name) || ctx.imported_names.contains(type_name)
                    {
                        Ev::Unknown
                    } else {
                        let actual = ctx
                            .symbol_names
                            .get(type_name)
                            .map(String::as_str)
                            .unwrap_or(type_name);
                        Ev::Class(qualified_class_identity(origin, actual))
                    }
                }
                _ => Ev::Class(type_name.to_string()),
            }));
        }
        Ok(Some(match self.class_identity(&defining_file, type_name)? {
            Some((file, class)) => Ev::Class(qualified_class_identity(&file, &class)),
            None => Ev::Unknown,
        }))
    }

    /// `_python_expression_receiver_evidence`.
    pub(crate) fn expression_receiver_evidence(&self, call: TsNode<'_>) -> PyResult<Option<Ev>> {
        let Some(callee) = call.child_by_field_name("function") else { return Ok(None) };
        if callee.kind() != "attribute" {
            return Ok(None);
        }
        let Some(object) = callee.child_by_field_name("object") else { return Ok(None) };
        if object.kind() == "call" {
            let Some(inner) = object.child_by_field_name("function") else {
                return Ok(None);
            };
            return Ok(self.constructor_class(Some(inner)).map(Ev::Class));
        }
        Ok(self.dotted_module_file(object)?.map(Ev::Module))
    }

    /// `_python_dotted_module_file`.
    fn dotted_module_file(&self, prefix: TsNode<'_>) -> PyResult<Option<String>> {
        if prefix.kind() != "attribute" {
            return Ok(None);
        }
        match self.dotted_root(Some(prefix)) {
            Some(root) if self.ctx.module_bindings.contains_key(&root) => {}
            _ => return Ok(None),
        }
        let text = self.text(prefix);
        if let Some(found) = self.dotted_modules.borrow().get(&text) {
            return Ok(found.clone());
        }
        let found = self.call(intern!(self.py, "dotted_module_file"), (text.as_str(),))?;
        let file: Option<String> = if found.is_none() { None } else { found.extract()? };
        let file = file.filter(|file| !file.is_empty());
        self.dotted_modules.borrow_mut().insert(text, file.clone());
        Ok(file)
    }

    /// `_collect_python_class_fields`, merged per name in first-binding order.
    pub(crate) fn class_fields(&self, class_node: TsNode<'_>) -> PyResult<Vec<(String, Ev)>> {
        let mut gathered: Vec<(String, Vec<Ev>)> = Vec::new();
        self.visit_fields(class_node, class_node, false, 0, &mut gathered)?;
        Ok(gathered
            .into_iter()
            .map(|(name, found)| {
                let merged = merge_evidence(&found);
                (name, merged)
            })
            .collect())
    }

    fn record_field(
        &self,
        left: Option<TsNode<'_>>,
        value: Option<TsNode<'_>>,
        type_node: Option<TsNode<'_>>,
        nested: bool,
        gathered: &mut Vec<(String, Vec<Ev>)>,
    ) -> PyResult<()> {
        for (name, path) in self.binding_targets(left) {
            // Inside a method only ``self.x``/``cls.x`` is a field; a bare
            // name there is a local and says nothing about the class.
            if nested && !self.target_is_attribute(left, &name) {
                continue;
            }
            if let Some(bound) = self.binding_evidence(value, type_node, &path, &NO_SCOPE)? {
                match gathered.iter_mut().find(|(seen, _)| *seen == name) {
                    Some(slot) => slot.1.push(bound),
                    None => gathered.push((name, vec![bound])),
                }
            }
        }
        Ok(())
    }

    fn visit_fields(
        &self,
        class_node: TsNode<'_>,
        node: TsNode<'_>,
        in_function: bool,
        depth: usize,
        gathered: &mut Vec<(String, Vec<Ev>)>,
    ) -> PyResult<()> {
        if depth > self.max_depth {
            return Ok(());
        }
        let kind = node.kind();
        if node != class_node && kind == "class_definition" {
            return Ok(());
        }
        let nested = in_function || (node != class_node && kind == "function_definition");
        if kind == "as_pattern" {
            let alias = node.child_by_field_name("alias");
            let value = node.child(0);
            if let (Some(alias), Some(value)) = (alias, value) {
                let target = if alias.kind() == "as_pattern_target" && alias.child_count() > 0 {
                    alias.child(0)
                } else {
                    Some(alias)
                };
                self.record_field(target, Some(value), None, nested, gathered)?;
            }
        }
        if kind == "assignment" {
            if let Some(left) = node.child_by_field_name("left") {
                self.record_field(
                    Some(left),
                    node.child_by_field_name("right"),
                    node.child_by_field_name("type"),
                    nested,
                    gathered,
                )?;
            }
        }
        let mut cursor = node.walk();
        let children: Vec<TsNode<'_>> = node.children(&mut cursor).collect();
        for child in children {
            if child.child_count() > 0 {
                self.visit_fields(class_node, child, nested, depth + 1, gathered)?;
            }
        }
        Ok(())
    }
}

//! The Python passes the legacy parser runs over the stdlib `ast` tree,
//! computed from the tree-sitter tree instead.
//!
//! * dead calls: the `(line, column)` of each call and attribute load in a
//!   statically unreachable branch (`_python_unreachable_call_positions`);
//! * dead imports: the same for import statements, with a bare
//!   `TYPE_CHECKING` counted false (`_python_unreachable_import_positions`);
//! * function scopes: per `def` position, its parameter names and, for a
//!   function nested in another, every name its body binds
//!   (`_python_function_scope_bindings` and `_python_function_local_names`).
//!
//! The rules mirror `_PythonUnreachableCallVisitor`, `_python_static_truth`,
//! `_python_type_checking_aliases` and `_PythonScopeBindingVisitor` node for
//! node. tree-sitter accepts some text `ast.parse` rejects (Python 2 syntax);
//! there the legacy passes find nothing, so a tree that carries an error or a
//! Python 2 construct returns `None` and the caller runs the legacy passes.

use std::collections::HashSet;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFrozenSet, PyTuple};
use tree_sitter::Node as TsNode;

use crate::Node;

type Position = (usize, usize);

fn position(node: TsNode<'_>) -> Position {
    let start = node.start_position();
    (start.row + 1, start.column)
}

fn named_children<'t>(node: TsNode<'t>) -> Vec<TsNode<'t>> {
    let mut cursor = node.walk();
    node.named_children(&mut cursor).filter(|c| c.kind() != "comment").collect()
}

fn children<'t>(node: TsNode<'t>) -> Vec<TsNode<'t>> {
    let mut cursor = node.walk();
    node.children(&mut cursor).collect()
}

struct Source<'a> {
    bytes: &'a [u8],
}

impl<'a> Source<'a> {
    fn text(&self, node: TsNode<'_>) -> &'a str {
        std::str::from_utf8(&self.bytes[node.byte_range()]).unwrap_or("")
    }

    /// `ast`'s spelling of a dotted name: its identifiers joined by dots.
    fn dotted(&self, node: TsNode<'_>) -> String {
        if node.kind() != "dotted_name" {
            return self.text(node).to_string();
        }
        named_children(node).iter().map(|c| self.text(*c)).collect::<Vec<_>>().join(".")
    }

    fn spells_any(&self, node: TsNode<'_>, names: &[String]) -> bool {
        let span = &self.bytes[node.byte_range()];
        names.iter().any(|name| memchr::memmem::find(span, name.as_bytes()).is_some())
    }
}

/// Whether the tree holds text `ast.parse` would reject that tree-sitter
/// accepts: an error node or a Python 2 construct.
fn needs_legacy(source: &Source<'_>, root: TsNode<'_>) -> bool {
    if root.has_error() {
        return true;
    }
    if !maybe_python2(source.bytes) {
        return false;
    }
    let mut cursor = root.walk();
    loop {
        let node = cursor.node();
        match node.kind() {
            "print_statement" | "exec_statement" => return true,
            "except_clause" | "except_group_clause" => {
                if children(node).iter().any(|c| c.kind() == ",") {
                    return true;
                }
            }
            "raise_statement" => {
                if named_children(node).iter().any(|c| c.kind() == "expression_list") {
                    return true;
                }
            }
            "comparison_operator" => {
                if children(node).iter().any(|c| c.kind() == "<>") {
                    return true;
                }
            }
            "string_start" => {
                let text = source.text(node).to_ascii_lowercase();
                if text.starts_with('`') || (text.contains('u') && text.contains('r')) {
                    return true;
                }
            }
            "integer" => {
                let text = source.text(node).as_bytes();
                if matches!(text.last(), Some(b'l' | b'L')) {
                    return true;
                }
                if text.len() > 1
                    && text[0] == b'0'
                    && text[1].is_ascii_digit()
                    && text.iter().any(|b| (b'1'..=b'9').contains(b))
                {
                    return true;
                }
            }
            "parameters" | "lambda_parameters" => {
                if named_children(node).iter().any(|c| c.kind() == "tuple_pattern") {
                    return true;
                }
            }
            _ => {}
        }
        if cursor.goto_first_child() {
            continue;
        }
        loop {
            if cursor.goto_next_sibling() {
                break;
            }
            if !cursor.goto_parent() {
                return false;
            }
        }
    }
}

/// False when *bytes* cannot hold an expression-level Python 2 construct
/// (`<>`, a backtick, a `ur` string, an old octal or long integer, a tuple
/// lambda parameter); the statement-level ones are left to the scope scan.
fn maybe_python2(bytes: &[u8]) -> bool {
    if memchr::memchr(b'`', bytes).is_some() || memchr::memmem::find(bytes, b"<>").is_some() {
        return true;
    }
    for start in memchr::memmem::find_iter(bytes, b"lambda") {
        let rest = &bytes[start + 6..];
        let skipped = rest.iter().position(|b| *b != b' ' && *b != b'\t');
        if let Some(offset) = skipped {
            if rest[offset] == b'(' {
                return true;
            }
        }
    }
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        let starts_token = index == 0 || !(word(bytes[index - 1]) || bytes[index - 1] == b'.');
        if !starts_token || !word(byte) {
            index += 1;
            continue;
        }
        let end = bytes[index..].iter().position(|b| !word(*b)).map_or(bytes.len(), |n| index + n);
        let token = &bytes[index..end];
        if byte.is_ascii_digit() {
            if token.len() > 1 && matches!(token[token.len() - 1], b'l' | b'L') {
                return true;
            }
            if token.len() > 1
                && token[0] == b'0'
                && token[1].is_ascii_digit()
                && token.iter().any(|b| (b'1'..=b'9').contains(b))
            {
                return true;
            }
        } else if token.len() == 2
            && token[0] | 0x20 == b'u'
            && token[1] | 0x20 == b'r'
            && matches!(bytes.get(end), Some(b'"' | b'\''))
        {
            return true;
        }
        index = end;
    }
    false
}

// ---------------------------------------------------------------------------
// Scope bindings (`_PythonScopeBindingVisitor`).

struct Bindings<'a, 's> {
    source: &'s Source<'a>,
    names: HashSet<String>,
}

impl<'a, 's> Bindings<'a, 's> {
    fn add(&mut self, node: TsNode<'_>) {
        self.names.insert(self.source.text(node).to_string());
    }

    /// A store or delete target: names count, attribute and subscript
    /// targets only for what their parts bind.
    fn target(&mut self, node: TsNode<'_>) {
        match node.kind() {
            "identifier" => self.add(node),
            "pattern_list" | "tuple_pattern" | "list_pattern" | "tuple" | "list"
            | "expression_list" | "parenthesized_expression" | "list_splat_pattern"
            | "list_splat" => {
                for child in named_children(node) {
                    self.target(child);
                }
            }
            _ => self.visit(node),
        }
    }

    fn visit(&mut self, node: TsNode<'_>) {
        match node.kind() {
            "function_definition" | "class_definition" => {
                if let Some(name) = node.child_by_field_name("name") {
                    self.add(name);
                }
            }
            "decorated_definition" => {
                if let Some(definition) = node.child_by_field_name("definition") {
                    self.visit(definition);
                }
            }
            "lambda" | "nonlocal_statement" | "comment" => {}
            "import_statement" => {
                let mut cursor = node.walk();
                for name in node.children_by_field_name("name", &mut cursor) {
                    if name.kind() == "aliased_import" {
                        if let Some(alias) = name.child_by_field_name("alias") {
                            self.add(alias);
                        }
                    } else if let Some(first) = named_children(name).first() {
                        self.add(*first);
                    }
                }
            }
            "import_from_statement" | "future_import_statement" => {
                let mut cursor = node.walk();
                for name in node.children_by_field_name("name", &mut cursor) {
                    if name.kind() == "aliased_import" {
                        if let Some(alias) = name.child_by_field_name("alias") {
                            self.add(alias);
                        }
                    } else {
                        let dotted = self.source.dotted(name);
                        self.names.insert(dotted);
                    }
                }
            }
            "global_statement" => {
                for child in named_children(node) {
                    if child.kind() == "identifier" {
                        self.add(child);
                    }
                }
            }
            "assignment" | "augmented_assignment" => {
                if let Some(left) = node.child_by_field_name("left") {
                    self.target(left);
                }
                for field in ["type", "right"] {
                    if let Some(part) = node.child_by_field_name(field) {
                        self.visit(part);
                    }
                }
            }
            "for_statement" | "for_in_clause" => {
                let left = node.child_by_field_name("left");
                if let Some(left) = left {
                    self.target(left);
                }
                for child in named_children(node) {
                    if Some(child) != left {
                        self.visit(child);
                    }
                }
            }
            "named_expression" => {
                if let Some(name) = node.child_by_field_name("name") {
                    self.add(name);
                }
                if let Some(value) = node.child_by_field_name("value") {
                    self.visit(value);
                }
            }
            "delete_statement" => {
                for child in named_children(node) {
                    self.target(child);
                }
            }
            "with_item" => {
                let Some(value) = node.child_by_field_name("value") else { return };
                if value.kind() == "as_pattern" {
                    for child in named_children(value) {
                        if child.kind() == "as_pattern_target" {
                            for target in named_children(child) {
                                self.target(target);
                            }
                        } else {
                            self.visit(child);
                        }
                    }
                } else {
                    self.visit(value);
                }
            }
            // An ``except ... as name`` or a pattern's capture is not a Name.
            "as_pattern_target" => {}
            "type_alias_statement" => {
                if let Some(left) = node.child_by_field_name("left") {
                    if let Some(name) = first_identifier(left) {
                        self.add(name);
                    }
                    self.visit(left);
                }
                if let Some(right) = node.child_by_field_name("right") {
                    self.visit(right);
                }
            }
            _ => {
                for child in named_children(node) {
                    self.visit(child);
                }
            }
        }
    }
}

fn first_identifier(node: TsNode<'_>) -> Option<TsNode<'_>> {
    if node.kind() == "identifier" {
        return Some(node);
    }
    named_children(node).into_iter().find_map(first_identifier)
}

fn body_bindings(source: &Source<'_>, body: Option<TsNode<'_>>) -> HashSet<String> {
    let mut bindings = Bindings { source, names: HashSet::new() };
    if let Some(body) = body {
        for statement in named_children(body) {
            bindings.visit(statement);
        }
    }
    bindings.names
}

fn parameter_names(source: &Source<'_>, function: TsNode<'_>) -> Vec<String> {
    let mut names = Vec::new();
    let Some(parameters) = function.child_by_field_name("parameters") else { return names };
    for parameter in named_children(parameters) {
        let name = match parameter.kind() {
            "identifier" => Some(parameter),
            "default_parameter" | "typed_default_parameter" => {
                parameter.child_by_field_name("name")
            }
            "typed_parameter" | "list_splat_pattern" | "dictionary_splat_pattern" => {
                first_identifier(parameter)
            }
            _ => None,
        };
        if let Some(name) = name {
            let text = source.text(name).to_string();
            if !names.contains(&text) {
                names.push(text);
            }
        }
    }
    names
}

// ---------------------------------------------------------------------------
// Static truth and the unreachable-branch walk.

fn unwrap_parens(mut node: TsNode<'_>) -> Option<TsNode<'_>> {
    while node.kind() == "parenthesized_expression" {
        let inner = named_children(node);
        if inner.len() != 1 {
            return None;
        }
        node = inner[0];
    }
    Some(node)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Record {
    Calls,
    Imports,
}

struct Walk<'a, 's> {
    source: &'s Source<'a>,
    record: Record,
    names: Vec<String>,
    modules: Vec<String>,
    dead: bool,
    found: HashSet<Position>,
}

impl<'a, 's> Walk<'a, 's> {
    fn truth(&self, node: TsNode<'_>) -> Option<bool> {
        let node = unwrap_parens(node)?;
        match node.kind() {
            "true" => Some(true),
            "false" => Some(false),
            "integer" => {
                let text = self.source.text(node);
                if text.ends_with(['j', 'J']) {
                    return None;
                }
                let lower = text.to_ascii_lowercase();
                let digits = ["0x", "0o", "0b"]
                    .iter()
                    .find_map(|prefix| lower.strip_prefix(prefix))
                    .unwrap_or(&lower);
                Some(digits.bytes().any(|b| b != b'0' && b != b'_'))
            }
            "identifier" => {
                let text = self.source.text(node);
                self.names.iter().any(|n| n == text).then_some(false)
            }
            "attribute" => {
                let attribute = node.child_by_field_name("attribute")?;
                if self.source.text(attribute) != "TYPE_CHECKING" {
                    return None;
                }
                let object = unwrap_parens(node.child_by_field_name("object")?)?;
                if object.kind() != "identifier" {
                    return None;
                }
                let text = self.source.text(object);
                self.modules.iter().any(|m| m == text).then_some(false)
            }
            "not_operator" => self.truth(node.child_by_field_name("argument")?).map(|v| !v),
            "boolean_operator" => {
                let left = self.truth(node.child_by_field_name("left")?);
                let right = self.truth(node.child_by_field_name("right")?);
                let operator = node.child_by_field_name("operator")?;
                match operator.kind() {
                    "and" => {
                        if left == Some(false) || right == Some(false) {
                            Some(false)
                        } else if left == Some(true) && right == Some(true) {
                            Some(true)
                        } else {
                            None
                        }
                    }
                    "or" => {
                        if left == Some(true) || right == Some(true) {
                            Some(true)
                        } else if left == Some(false) && right == Some(false) {
                            Some(false)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Everything under *node* is unreachable: record each call and
    /// attribute (or import), except a `def`'s or `class`'s type parameters.
    fn dead_subtree(&mut self, node: TsNode<'_>) {
        let mut stack = vec![node];
        while let Some(current) = stack.pop() {
            let kind = current.kind();
            match self.record {
                Record::Calls => match kind {
                    "call" | "attribute" => {
                        self.found.insert(position(current));
                    }
                    // A dotted name in a match pattern is an ``Attribute``;
                    // an import's dotted names are plain strings.
                    "dotted_name" => {
                        if named_children(current).len() > 1 {
                            self.found.insert(position(current));
                        }
                        continue;
                    }
                    "import_statement" | "import_from_statement" | "future_import_statement" => {
                        continue;
                    }
                    _ => {}
                },
                Record::Imports => {
                    if matches!(
                        kind,
                        "import_statement" | "import_from_statement" | "future_import_statement"
                    ) {
                        self.found.insert(position(current));
                        continue;
                    }
                }
            }
            let skip = if matches!(kind, "function_definition" | "class_definition") {
                current.child_by_field_name("type_parameters")
            } else {
                None
            };
            let mut cursor = current.walk();
            for child in current.named_children(&mut cursor) {
                if Some(child) != skip {
                    stack.push(child);
                }
            }
        }
    }

    fn statements(&mut self, body: Option<TsNode<'_>>, dead: bool) {
        let Some(body) = body else { return };
        if self.dead || dead {
            let outer = self.dead;
            self.dead = true;
            for statement in named_children(body) {
                self.dead_subtree(statement);
            }
            self.dead = outer;
            return;
        }
        for statement in named_children(body) {
            self.live_statement(statement);
        }
    }

    fn live_statement(&mut self, statement: TsNode<'_>) {
        match statement.kind() {
            "decorated_definition" => {
                if let Some(definition) = statement.child_by_field_name("definition") {
                    self.live_statement(definition);
                }
            }
            "if_statement" => {
                let alternatives: Vec<TsNode<'_>> = {
                    let mut cursor = statement.walk();
                    statement.children_by_field_name("alternative", &mut cursor).collect()
                };
                self.live_if(
                    statement.child_by_field_name("condition"),
                    statement.child_by_field_name("consequence"),
                    &alternatives,
                );
            }
            "function_definition" => {
                let parameters = parameter_names(self.source, statement);
                self.scope(statement, Some(parameters));
            }
            "class_definition" => self.scope(statement, None),
            "for_statement" | "while_statement" => {
                self.statements(statement.child_by_field_name("body"), false);
                if let Some(alternative) = statement.child_by_field_name("alternative") {
                    self.statements(alternative.child_by_field_name("body"), false);
                }
            }
            "with_statement" => self.statements(statement.child_by_field_name("body"), false),
            "try_statement" => {
                for part in named_children(statement) {
                    match part.kind() {
                        "block" => self.statements(Some(part), false),
                        "except_clause" | "except_group_clause" | "finally_clause" => {
                            let block =
                                named_children(part).into_iter().find(|c| c.kind() == "block");
                            self.statements(block, false);
                        }
                        "else_clause" => {
                            self.statements(part.child_by_field_name("body"), false);
                        }
                        _ => {}
                    }
                }
            }
            "match_statement" => {
                if let Some(body) = statement.child_by_field_name("body") {
                    for case in named_children(body) {
                        if case.kind() == "case_clause" {
                            self.statements(case.child_by_field_name("consequence"), false);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// A live `if` (or `elif`) whose remaining clauses are *rest*.
    fn live_if(
        &mut self,
        condition: Option<TsNode<'_>>,
        consequence: Option<TsNode<'_>>,
        rest: &[TsNode<'_>],
    ) {
        let truth = condition.and_then(|c| self.truth(c));
        self.statements(consequence, truth == Some(false));
        let Some((first, others)) = rest.split_first() else { return };
        if truth == Some(true) {
            let outer = self.dead;
            self.dead = true;
            for clause in rest {
                self.dead_subtree(*clause);
            }
            self.dead = outer;
            return;
        }
        if first.kind() == "elif_clause" {
            self.live_if(
                first.child_by_field_name("condition"),
                first.child_by_field_name("consequence"),
                others,
            );
        } else {
            self.statements(first.child_by_field_name("body"), false);
        }
    }

    /// A live `def` or `class`: its body sees the outer aliases minus the
    /// names the scope binds.
    fn scope(&mut self, node: TsNode<'_>, parameters: Option<Vec<String>>) {
        let body = node.child_by_field_name("body");
        let outer_names = self.names.clone();
        let outer_modules = self.modules.clone();
        let asked: Vec<String> = outer_names.iter().chain(&outer_modules).cloned().collect();
        if !asked.is_empty() && self.source.spells_any(node, &asked) {
            let mut bound = body_bindings(self.source, body);
            bound.extend(parameters.unwrap_or_default());
            self.names.retain(|n| !bound.contains(n));
            self.modules.retain(|n| !bound.contains(n));
        }
        self.statements(body, false);
        self.names = outer_names;
        self.modules = outer_modules;
    }
}

/// The unshadowed module-level aliases of `typing.TYPE_CHECKING`: bare
/// names, and names of the `typing` module itself.
fn type_checking_aliases(source: &Source<'_>, root: TsNode<'_>) -> (Vec<String>, Vec<String>) {
    let statements = named_children(root);
    let from_typing = |statement: TsNode<'_>| -> bool {
        let Some(module) = statement.child_by_field_name("module_name") else { return false };
        let dotted = if module.kind() == "relative_import" {
            match named_children(module).into_iter().find(|c| c.kind() == "dotted_name") {
                Some(name) => source.dotted(name),
                None => return false,
            }
        } else {
            source.dotted(module)
        };
        dotted == "typing"
    };
    let import_names = |statement: TsNode<'_>| -> Vec<(String, Option<String>)> {
        let mut cursor = statement.walk();
        statement
            .children_by_field_name("name", &mut cursor)
            .map(|name| {
                if name.kind() == "aliased_import" {
                    let dotted = name
                        .child_by_field_name("name")
                        .map(|n| source.dotted(n))
                        .unwrap_or_default();
                    let alias = name.child_by_field_name("alias").map(|a| source.text(a).into());
                    (dotted, alias)
                } else {
                    (source.dotted(name), None)
                }
            })
            .collect()
    };
    let has_typing_import = statements.iter().any(|statement| match statement.kind() {
        "import_statement" => import_names(*statement).iter().any(|(name, _)| name == "typing"),
        "import_from_statement" => {
            from_typing(*statement)
                && import_names(*statement).iter().any(|(name, _)| name == "TYPE_CHECKING")
        }
        _ => false,
    });
    if !has_typing_import {
        return (Vec::new(), Vec::new());
    }
    let mut names: Vec<String> = Vec::new();
    let mut modules: Vec<String> = Vec::new();
    let mut shadowed: HashSet<String> = HashSet::new();
    let mut others = Vec::new();
    for statement in &statements {
        match statement.kind() {
            "import_statement" => {
                for (name, alias) in import_names(*statement) {
                    if name == "typing" {
                        modules.push(alias.unwrap_or(name));
                    } else {
                        shadowed.insert(alias.unwrap_or_else(|| {
                            name.split('.').next().unwrap_or("").to_string()
                        }));
                    }
                }
            }
            "import_from_statement" if from_typing(*statement) => {
                for (name, alias) in import_names(*statement) {
                    if name == "TYPE_CHECKING" {
                        names.push(alias.unwrap_or(name));
                    } else {
                        shadowed.insert(alias.unwrap_or(name));
                    }
                }
            }
            _ => others.push(*statement),
        }
    }
    let asked: Vec<String> = names.iter().chain(&modules).cloned().collect();
    for statement in others {
        if !source.spells_any(statement, &asked) {
            continue;
        }
        let mut bindings = Bindings { source, names: HashSet::new() };
        bindings.visit(statement);
        shadowed.extend(bindings.names);
    }
    let keep = |list: Vec<String>| -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for name in list {
            if !shadowed.contains(&name) && !out.contains(&name) {
                out.push(name);
            }
        }
        out
    };
    (keep(names), keep(modules))
}

fn dead_positions(
    source: &Source<'_>,
    root: TsNode<'_>,
    record: Record,
    names: Vec<String>,
    modules: Vec<String>,
) -> HashSet<Position> {
    let mut walk = Walk { source, record, names, modules, dead: false, found: HashSet::new() };
    for statement in named_children(root) {
        walk.live_statement(statement);
    }
    walk.found
}

type Scope = (Position, Vec<String>, Option<HashSet<String>>);

/// Every `def` in the file: its position, parameter names, and for one
/// nested in another `def`, the names it binds (parameters included).
/// None if a statement is Python 2 only (`print x`, `exec x`, `raise E, v`,
/// `except E, e`, a tuple parameter). Only statements can hold a `def`, so
/// the walk skips every expression.
fn function_scopes(source: &Source<'_>, root: TsNode<'_>) -> Option<Vec<Scope>> {
    let mut scopes = Vec::new();
    let mut stack: Vec<(TsNode<'_>, bool)> = vec![(root, false)];
    while let Some((node, in_function)) = stack.pop() {
        let kind = node.kind();
        match kind {
            "print_statement" | "exec_statement" => return None,
            "raise_statement" => {
                if named_children(node).iter().any(|c| c.kind() == "expression_list") {
                    return None;
                }
                continue;
            }
            "except_clause" | "except_group_clause" => {
                if children(node).iter().any(|c| c.kind() == ",") {
                    return None;
                }
            }
            _ => {}
        }
        let is_function = kind == "function_definition";
        if is_function {
            if let Some(parameters) = node.child_by_field_name("parameters") {
                if named_children(parameters).iter().any(|c| c.kind() == "tuple_pattern") {
                    return None;
                }
            }
            let parameters = parameter_names(source, node);
            let locals = in_function.then(|| {
                let mut names = body_bindings(source, node.child_by_field_name("body"));
                names.extend(parameters.iter().cloned());
                names
            });
            scopes.push((position(node), parameters, locals));
        }
        let mut cursor = node.walk();
        for child in node.named_children(&mut cursor) {
            if matches!(
                child.kind(),
                "block"
                    | "decorated_definition"
                    | "function_definition"
                    | "class_definition"
                    | "if_statement"
                    | "elif_clause"
                    | "else_clause"
                    | "for_statement"
                    | "while_statement"
                    | "try_statement"
                    | "except_clause"
                    | "except_group_clause"
                    | "finally_clause"
                    | "with_statement"
                    | "match_statement"
                    | "case_clause"
                    | "print_statement"
                    | "exec_statement"
                    | "raise_statement"
            ) {
                stack.push((child, in_function || is_function));
            }
        }
    }
    Some(scopes)
}

/// `(dead call positions, dead import positions, function scopes)`, or None
/// when the file needs the legacy `ast` passes.
///
/// Function scopes map `(line, column)` to `(parameter names, local names)`;
/// local names is None for a `def` not nested in another.
#[pyfunction]
pub fn python_static_passes<'py>(
    py: Python<'py>,
    root: &Bound<'py, Node>,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    let node = root.get();
    let tree = &node.tree;
    let source = Source { bytes: tree.source.bind(py).as_bytes() };
    let ts_root = unsafe { TsNode::from_raw(node.raw.0) };
    if needs_legacy(&source, ts_root) {
        return Ok(None);
    }
    let Some(function_scopes) = function_scopes(&source, ts_root) else { return Ok(None) };
    let (names, modules) = type_checking_aliases(&source, ts_root);
    let calls = dead_positions(&source, ts_root, Record::Calls, names.clone(), modules.clone());
    let mut import_names = names;
    if !import_names.iter().any(|n| n == "TYPE_CHECKING") {
        import_names.push("TYPE_CHECKING".to_string());
    }
    let imports = dead_positions(&source, ts_root, Record::Imports, import_names, modules);
    let scopes = PyDict::new(py);
    for (key, parameters, locals) in function_scopes {
        let parameters = PyFrozenSet::new(py, &parameters)?;
        let locals: Bound<'py, PyAny> = match locals {
            Some(names) => PyFrozenSet::new(py, &names)?.into_any(),
            None => py.None().into_bound(py),
        };
        scopes.set_item(key, (parameters, locals))?;
    }
    let calls = PyFrozenSet::new(py, &calls)?;
    let imports = PyFrozenSet::new(py, &imports)?;
    Ok(Some(PyTuple::new(py, [calls.into_any(), imports.into_any(), scopes.into_any()])?))
}

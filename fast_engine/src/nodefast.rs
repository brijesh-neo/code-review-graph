//! Node kinds without the per-call string work.
//!
//! `Node::kind` measures and UTF-8 checks the kind's C string on every call.
//! This keeps, per thread, the kind names of each language walked, so the
//! arena reads each node's kind as a table lookup. The answers are the ones
//! `Node::kind` gives.

use std::cell::RefCell;
use std::ffi::CStr;

use tree_sitter::ffi;
use tree_sitter::Node;

struct Table {
    language: usize,
    kinds: Vec<&'static str>,
}

thread_local! {
    /// One table per language this thread has walked; built once each, so the
    /// leaked kind names stay bounded by the number of languages.
    static TABLES: RefCell<Vec<Table>> = const { RefCell::new(Vec::new()) };
}

fn language_of(node: &Node<'_>) -> *const ffi::TSLanguage {
    unsafe { ffi::ts_node_language(node.into_raw()) }
}

fn build(language: *const ffi::TSLanguage) -> Table {
    let count = unsafe { ffi::ts_language_symbol_count(language) };
    let kinds = (0..count)
        .map(|id| {
            let ptr = unsafe { ffi::ts_language_symbol_name(language, id as u16) };
            if ptr.is_null() {
                return "";
            }
            let name = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("");
            // One copy per language and thread, for the life of the process.
            &*Box::leak(name.to_owned().into_boxed_str())
        })
        .collect();
    Table { language: language as usize, kinds }
}

fn with_table<R>(node: &Node<'_>, f: impl FnOnce(&mut Table) -> R) -> R {
    let language = language_of(node);
    TABLES.with(|cell| {
        let mut tables = cell.borrow_mut();
        // The last-used language sits at the end, so the common case is one compare.
        let at = match tables.iter().rposition(|t| t.language == language as usize) {
            Some(at) => at,
            None => {
                tables.push(build(language));
                tables.len() - 1
            }
        };
        let last = tables.len() - 1;
        tables.swap(at, last);
        f(&mut tables[last])
    })
}

/// The kind name `Node::kind` gives, from the per-thread table.
pub(crate) fn kind_static(node: &Node<'_>) -> &'static str {
    let id = node.kind_id() as usize;
    let cached = with_table(node, |table| table.kinds.get(id).copied());
    match cached {
        Some(kind) if !kind.is_empty() => kind,
        // ERROR and other built-in symbols outside the table; the grammar's
        // static strings, like `Node::kind`.
        _ => {
            let ptr = unsafe { ffi::ts_node_type(node.into_raw()) };
            if ptr.is_null() {
                ""
            } else {
                unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("")
            }
        }
    }
}

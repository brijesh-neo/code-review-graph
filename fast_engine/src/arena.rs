//! A parsed tree flattened once into an array, for the Python-file walks.
//!
//! The Python passes walk the same tree several times, and on tree-sitter's
//! own nodes every child list costs a cursor, every `parent()` a descent from
//! the root, and every field lookup a scan of the production's field map.
//! `Arena` records each visible node once, in preorder, with the answers
//! those calls give: kind, field id, byte and point range, error flag, parent,
//! next sibling and child count. `ANode` and `ACursor` mirror the subset of
//! `tree_sitter::Node` and `TreeCursor` the walks use, with the same results,
//! so a walk reads the same tree whichever type it is handed.

use std::collections::HashMap;
use std::sync::OnceLock;

use tree_sitter::{ffi, Point};

use crate::nodefast;

const NONE: u32 = u32::MAX;

struct Entry {
    raw: ffi::TSNode,
    kind: &'static str,
    field: u16,
    named: bool,
    has_error: bool,
    start_byte: u32,
    end_byte: u32,
    start: (u32, u32),
    end: (u32, u32),
    parent: u32,
    next: u32,
    child_count: u32,
}

pub(crate) struct Arena {
    entries: Vec<Entry>,
    /// Field name of each field id, as the language spells it.
    field_names: Vec<&'static str>,
    by_id: OnceLock<HashMap<usize, u32>>,
}

// The raw nodes point into a tree that the owning `TreeData` keeps alive and
// nothing mutates.
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    pub(crate) fn build(tree: &tree_sitter::Tree) -> Arena {
        let root = tree.root_node();
        let language = root.language();
        let raw_language = unsafe { ffi::ts_node_language(root.into_raw()) };
        // The grammar's own static strings, which outlive every tree.
        let field_names = (0..=language.field_count() as u16)
            .map(|id| {
                let ptr = unsafe { ffi::ts_language_field_name_for_id(raw_language, id) };
                if ptr.is_null() {
                    ""
                } else {
                    unsafe { std::ffi::CStr::from_ptr(ptr) }.to_str().unwrap_or("")
                }
            })
            .collect();
        let mut arena = Arena { entries: Vec::new(), field_names, by_id: OnceLock::new() };
        let mut cursor = root.walk();
        arena.push(root, 0, NONE);
        let mut current = 0u32;
        'outer: loop {
            if cursor.goto_first_child() {
                let index = arena.push(cursor.node(), cursor.field_id().map_or(0, |f| f.get()), current);
                arena.entries[current as usize].child_count += 1;
                current = index;
                continue;
            }
            loop {
                if cursor.goto_next_sibling() {
                    let parent = arena.entries[current as usize].parent;
                    let index =
                        arena.push(cursor.node(), cursor.field_id().map_or(0, |f| f.get()), parent);
                    arena.entries[current as usize].next = index;
                    arena.entries[parent as usize].child_count += 1;
                    current = index;
                    break;
                }
                if !cursor.goto_parent() {
                    break 'outer;
                }
                current = arena.entries[current as usize].parent;
            }
        }
        arena
    }

    fn push(&mut self, node: tree_sitter::Node<'_>, field: u16, parent: u32) -> u32 {
        let start = node.start_position();
        let end = node.end_position();
        self.entries.push(Entry {
            raw: node.into_raw(),
            kind: nodefast::kind_static(&node),
            field,
            named: node.is_named(),
            has_error: node.has_error(),
            start_byte: node.start_byte() as u32,
            end_byte: node.end_byte() as u32,
            start: (start.row as u32, start.column as u32),
            end: (end.row as u32, end.column as u32),
            parent,
            next: NONE,
            child_count: 0,
        });
        (self.entries.len() - 1) as u32
    }

    /// The arena node for a node of the same tree.
    pub(crate) fn node(&self, raw: ffi::TSNode) -> ANode<'_> {
        let id = raw.id as usize;
        let index = if self.entries[0].raw.id as usize == id {
            0
        } else {
            let by_id = self.by_id.get_or_init(|| {
                self.entries.iter().enumerate().map(|(i, e)| (e.raw.id as usize, i as u32)).collect()
            });
            by_id[&id]
        };
        ANode { arena: self, index }
    }

    fn field_id(&self, name: &'static str) -> u16 {
        // Field ids are tiny; 0 is "no field".
        self.field_names.iter().skip(1).position(|f| *f == name).map_or(0, |i| i as u16 + 1)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ANode<'a> {
    arena: &'a Arena,
    index: u32,
}

impl PartialEq for ANode<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && std::ptr::eq(self.arena, other.arena)
    }
}
impl Eq for ANode<'_> {}

impl std::fmt::Debug for ANode<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{{Node {} {}..{}}}", self.k(), self.start_byte(), self.end_byte())
    }
}

impl<'a> ANode<'a> {
    #[inline]
    fn entry(&self) -> &'a Entry {
        &self.arena.entries[self.index as usize]
    }
    #[inline]
    fn at(&self, index: u32) -> Option<ANode<'a>> {
        (index != NONE).then_some(ANode { arena: self.arena, index })
    }

    #[inline]
    pub(crate) fn k(&self) -> &'a str {
        self.entry().kind
    }
    #[inline]
    pub(crate) fn kind(&self) -> &'a str {
        self.entry().kind
    }
    /// `Node::child_by_field_name`: the first child under that field.
    pub(crate) fn field(&self, name: &'static str) -> Option<ANode<'a>> {
        let id = self.arena.field_id(name);
        if id == 0 {
            return None;
        }
        self.child_nodes().find(|c| c.entry().field == id)
    }
    #[inline]
    pub(crate) fn id(&self) -> usize {
        self.entry().raw.id as usize
    }
    #[inline]
    pub(crate) fn into_raw(self) -> ffi::TSNode {
        self.entry().raw
    }
    #[inline]
    pub(crate) fn is_named(&self) -> bool {
        self.entry().named
    }
    #[inline]
    pub(crate) fn has_error(&self) -> bool {
        self.entry().has_error
    }
    #[inline]
    pub(crate) fn start_byte(&self) -> usize {
        self.entry().start_byte as usize
    }
    #[inline]
    pub(crate) fn end_byte(&self) -> usize {
        self.entry().end_byte as usize
    }
    #[inline]
    pub(crate) fn byte_range(&self) -> std::ops::Range<usize> {
        self.start_byte()..self.end_byte()
    }
    #[inline]
    pub(crate) fn start_position(&self) -> Point {
        let (row, column) = self.entry().start;
        Point { row: row as usize, column: column as usize }
    }
    #[inline]
    pub(crate) fn end_position(&self) -> Point {
        let (row, column) = self.entry().end;
        Point { row: row as usize, column: column as usize }
    }
    #[inline]
    pub(crate) fn child_count(&self) -> usize {
        self.entry().child_count as usize
    }
    #[inline]
    pub(crate) fn parent(&self) -> Option<ANode<'a>> {
        self.at(self.entry().parent)
    }
    pub(crate) fn child(&self, i: usize) -> Option<ANode<'a>> {
        self.child_nodes().nth(i)
    }
    #[inline]
    fn first_child(&self) -> Option<ANode<'a>> {
        (self.entry().child_count > 0).then_some(ANode { arena: self.arena, index: self.index + 1 })
    }
    #[inline]
    fn child_nodes(&self) -> Siblings<'a> {
        Siblings { next: self.first_child() }
    }
    pub(crate) fn walk(&self) -> ACursor<'a> {
        ACursor { root: *self, current: *self }
    }
    pub(crate) fn children(&self, _cursor: &mut ACursor<'a>) -> Siblings<'a> {
        self.child_nodes()
    }
    pub(crate) fn named_children(
        &self,
        _cursor: &mut ACursor<'a>,
    ) -> impl Iterator<Item = ANode<'a>> + 'a {
        self.child_nodes().filter(|c| c.is_named())
    }
    pub(crate) fn children_by_field_name(
        &self,
        name: &'static str,
        _cursor: &mut ACursor<'a>,
    ) -> impl Iterator<Item = ANode<'a>> + 'a {
        let id = self.arena.field_id(name);
        self.child_nodes().filter(move |c| id != 0 && c.entry().field == id)
    }
}

pub(crate) struct Siblings<'a> {
    next: Option<ANode<'a>>,
}

impl<'a> Iterator for Siblings<'a> {
    type Item = ANode<'a>;
    #[inline]
    fn next(&mut self) -> Option<ANode<'a>> {
        let node = self.next?;
        self.next = node.at(node.entry().next);
        Some(node)
    }
}

/// `TreeCursor` over an arena: it cannot leave the node it started on.
pub(crate) struct ACursor<'a> {
    root: ANode<'a>,
    current: ANode<'a>,
}

impl<'a> ACursor<'a> {
    pub(crate) fn node(&self) -> ANode<'a> {
        self.current
    }
    pub(crate) fn goto_first_child(&mut self) -> bool {
        match self.current.first_child() {
            Some(child) => {
                self.current = child;
                true
            }
            None => false,
        }
    }
    pub(crate) fn goto_next_sibling(&mut self) -> bool {
        if self.current == self.root {
            return false;
        }
        match self.current.at(self.current.entry().next) {
            Some(next) => {
                self.current = next;
                true
            }
            None => false,
        }
    }
    pub(crate) fn goto_parent(&mut self) -> bool {
        if self.current == self.root {
            return false;
        }
        match self.current.parent() {
            Some(parent) => {
                self.current = parent;
                true
            }
            None => false,
        }
    }
}

//! The row contract between native extraction and the native store.
//!
//! A parse worker turns one file into a `FileRows`, encodes it to bytes with
//! `encode`, and returns only those bytes to the main process. The store job
//! decodes the bytes and writes the rows through Python's connection. The
//! fields mirror `NodeInfo` and `EdgeInfo` in `parser.py`; `extra` is the
//! dict already serialised as JSON text (`"{}"` when empty).
//!
//! Encoding: little-endian, `u32` lengths, `u8` flags. Strings are UTF-8
//! with a `u32` length; an absent optional string is length `u32::MAX`.

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Node {
    pub kind: String,
    pub name: String,
    pub file_path: String,
    pub line_start: i64,
    pub line_end: i64,
    pub language: String,
    pub parent_name: Option<String>,
    pub params: Option<String>,
    pub return_type: Option<String>,
    pub modifiers: Option<String>,
    pub is_test: bool,
    pub extra: String,
    pub identity_name: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Edge {
    pub kind: String,
    pub source: String,
    pub target: String,
    pub file_path: String,
    pub line: i64,
    pub extra: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct FileRows {
    pub path: String,
    pub hash: String,
    pub nodes: Vec<Node>,
    pub edges: Vec<Edge>,
}

const NONE: u32 = u32::MAX;

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_opt(out: &mut Vec<u8>, s: &Option<String>) {
    match s {
        Some(s) => put_str(out, s),
        None => out.extend_from_slice(&NONE.to_le_bytes()),
    }
}

fn put_i64(out: &mut Vec<u8>, v: i64) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn encode(rows: &FileRows) -> Vec<u8> {
    let mut out = Vec::with_capacity(256 * (rows.nodes.len() + rows.edges.len()) + 64);
    put_str(&mut out, &rows.path);
    put_str(&mut out, &rows.hash);
    out.extend_from_slice(&(rows.nodes.len() as u32).to_le_bytes());
    for n in &rows.nodes {
        put_str(&mut out, &n.kind);
        put_str(&mut out, &n.name);
        put_str(&mut out, &n.file_path);
        put_i64(&mut out, n.line_start);
        put_i64(&mut out, n.line_end);
        put_str(&mut out, &n.language);
        put_opt(&mut out, &n.parent_name);
        put_opt(&mut out, &n.params);
        put_opt(&mut out, &n.return_type);
        put_opt(&mut out, &n.modifiers);
        out.push(n.is_test as u8);
        put_str(&mut out, &n.extra);
        put_opt(&mut out, &n.identity_name);
    }
    out.extend_from_slice(&(rows.edges.len() as u32).to_le_bytes());
    for e in &rows.edges {
        put_str(&mut out, &e.kind);
        put_str(&mut out, &e.source);
        put_str(&mut out, &e.target);
        put_str(&mut out, &e.file_path);
        put_i64(&mut out, e.line);
        put_str(&mut out, &e.extra);
    }
    out
}

struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.buf.len());
        let end = end.ok_or_else(|| "rows: truncated".to_string())?;
        let out = &self.buf[self.at..end];
        self.at = end;
        Ok(out)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn text(&mut self, len: u32) -> Result<String, String> {
        let bytes = self.take(len as usize)?;
        String::from_utf8(bytes.to_vec()).map_err(|e| format!("rows: {e}"))
    }
    fn str(&mut self) -> Result<String, String> {
        let len = self.u32()?;
        if len == NONE {
            return Err("rows: unexpected None".into());
        }
        self.text(len)
    }
    fn opt(&mut self) -> Result<Option<String>, String> {
        let len = self.u32()?;
        if len == NONE { Ok(None) } else { self.text(len).map(Some) }
    }
}

pub fn decode(buf: &[u8]) -> Result<FileRows, String> {
    let mut r = Reader { buf, at: 0 };
    let path = r.str()?;
    let hash = r.str()?;
    let count = r.u32()? as usize;
    let mut nodes = Vec::with_capacity(count);
    for _ in 0..count {
        nodes.push(Node {
            kind: r.str()?,
            name: r.str()?,
            file_path: r.str()?,
            line_start: r.i64()?,
            line_end: r.i64()?,
            language: r.str()?,
            parent_name: r.opt()?,
            params: r.opt()?,
            return_type: r.opt()?,
            modifiers: r.opt()?,
            is_test: r.u8()? != 0,
            extra: r.str()?,
            identity_name: r.opt()?,
        });
    }
    let count = r.u32()? as usize;
    let mut edges = Vec::with_capacity(count);
    for _ in 0..count {
        edges.push(Edge {
            kind: r.str()?,
            source: r.str()?,
            target: r.str()?,
            file_path: r.str()?,
            line: r.i64()?,
            extra: r.str()?,
        });
    }
    if r.at != buf.len() {
        return Err("rows: trailing bytes".into());
    }
    Ok(FileRows { path, hash, nodes, edges })
}

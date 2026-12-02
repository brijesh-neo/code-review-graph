//! A full build's `GraphStore.store_file_batch` as one native job per batch
//! (`CRG_FAST_ENGINE=1`).
//!
//! Python turns each parsed file into a `rows` blob (`file_rows_blob`) and
//! stages the batch on a `FreshStore`; the job then does what
//! `_replace_file_data` does for a file the graph holds no rows of: plan the
//! identities, write the node rows, align the edges with the file's own
//! collisions and the stored ones, collapse them by call site and insert
//! them, every text value stripped as `strip_params` strips it.
//!
//! A batch job takes only files with no previous rows, so the per-file
//! DELETEs and the old-row identity matching never apply there. It stops
//! before the first file it cannot store exactly as Python would (no blob,
//! rows already filed under its path, an extra it does not read as
//! `json.loads` does) and returns how many files it stored; Python stores
//! that file and stages the rest.
//!
//! An update stores each file in its own job (`stage_store_file`, or
//! `stage_store_edges` for a file whose edges alone are re-saved): the old
//! rows are read and matched as `_plan_file_identities` matches them, then
//! the file's rows are deleted and written. All of a file's reads run before
//! any of its writes, so a file a job hands back has written nothing.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList, PyString};
use sha2::{Digest, Sha256};
use libsqlite3_sys as ffi;

use crate::node_rows::{ascii_docstring, index_tokens};
use crate::pathcodec::{Paths, py_isspace};
use crate::pyjson::{self, Dict, Value};
use crate::resolve::{CodecFields, Fail, HashMap, HashSet, R, Rows, paths_from, run_job};
use crate::rows::{self, Edge, FileRows, Node};
use crate::sqlite_ext::{Stmt, stage};

const DOCSTRING_MAX: usize = 400;
const CANDIDATE_LIMIT: usize = 20;
const AMBIGUOUS_SCORE: f64 = 0.4;
const AMBIGUOUS_TIER: &str = "AMBIGUOUS";
const AMBIGUITY_KEYS: &[&str] = &[
    "ambiguous_targets", "ambiguous_target_count", "ambiguous_targets_truncated",
    "unresolved_targets", "unresolved_target_count", "unresolved_targets_truncated",
];

const NODE_UPSERT_SQL: &str = "INSERT INTO nodes
                   (kind, name, qualified_name, file_path, line_start, line_end,
                    language, parent_name, params, return_type, modifiers, is_test,
                    file_hash, extra, symbol, docstring, name_tokens, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(qualified_name) DO UPDATE SET
                     kind=excluded.kind, name=excluded.name,
                     file_path=excluded.file_path,
                     line_start=excluded.line_start,
                     line_end=excluded.line_end,
                     language=excluded.language,
                     parent_name=excluded.parent_name, params=excluded.params,
                     return_type=excluded.return_type, modifiers=excluded.modifiers,
                     is_test=excluded.is_test, file_hash=excluded.file_hash,
                     extra=excluded.extra, symbol=excluded.symbol,
                     docstring=excluded.docstring, name_tokens=excluded.name_tokens,
                     updated_at=excluded.updated_at";
const EDGE_INSERT_SQL: &str = "INSERT INTO edges
               (kind, source_qualified, target_qualified, file_path, line, extra,
                confidence, confidence_tier, updated_at, target_resolution)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)";
const RANGE_SQL: &str = "SELECT qualified_name FROM nodes \
    WHERE qualified_name >= ? AND qualified_name < ? ORDER BY qualified_name";
const EXACT_SQL: &str = "SELECT 1 FROM nodes WHERE qualified_name = ?";

// -- Python objects to a blob ----------------------------------------------------

fn exact_str(value: &Bound<'_, PyAny>) -> Option<String> {
    let text = value.cast_exact::<PyString>().ok()?;
    text.to_str().ok().map(str::to_owned)
}

fn optional_str(value: &Bound<'_, PyAny>) -> Option<Option<String>> {
    if value.is_none() {
        Some(None)
    } else {
        exact_str(value).map(Some)
    }
}

fn exact_int(value: &Bound<'_, PyAny>) -> Option<i64> {
    if value.is_exact_instance_of::<PyInt>() {
        value.extract::<i64>().ok()
    } else {
        None
    }
}

/// The JSON text `_replace_file_data` stores for a node or edge extra.
fn extra_text(extra: &Bound<'_, PyAny>, node: bool) -> PyResult<Option<String>> {
    if node {
        let Ok(dict) = extra.cast_exact::<PyDict>() else { return Ok(None) };
        if dict.is_empty() {
            return Ok(Some("{}".into()));
        }
    } else if !extra.is_truthy()? {
        return Ok(Some("{}".into()));
    } else if !extra.is_exact_instance_of::<PyDict>() {
        return Ok(None);
    }
    crate::json::plain_dumps(extra)
}

fn node_of(py: Python<'_>, node: &Bound<'_, PyAny>) -> PyResult<Option<Node>> {
    let get = |name: &str| node.getattr(pyo3::types::PyString::intern(py, name));
    let (Some(kind), Some(name), Some(file_path), Some(language)) = (
        exact_str(&get("kind")?), exact_str(&get("name")?),
        exact_str(&get("file_path")?), exact_str(&get("language")?),
    ) else {
        return Ok(None);
    };
    let (Some(line_start), Some(line_end)) =
        (exact_int(&get("line_start")?), exact_int(&get("line_end")?))
    else {
        return Ok(None);
    };
    let (Some(parent_name), Some(params), Some(return_type), Some(modifiers), Some(identity_name)) = (
        optional_str(&get("parent_name")?), optional_str(&get("params")?),
        optional_str(&get("return_type")?), optional_str(&get("modifiers")?),
        optional_str(&get("identity_name")?),
    ) else {
        return Ok(None);
    };
    let is_test = get("is_test")?;
    let Ok(is_test) = is_test.cast_exact::<PyBool>() else { return Ok(None) };
    let Some(extra) = extra_text(&get("extra")?, true)? else { return Ok(None) };
    Ok(Some(Node {
        kind, name, file_path, line_start, line_end, language, parent_name, params,
        return_type, modifiers, is_test: is_test.is_true(), extra, identity_name,
    }))
}

fn edge_of(py: Python<'_>, edge: &Bound<'_, PyAny>) -> PyResult<Option<Edge>> {
    let get = |name: &str| edge.getattr(pyo3::types::PyString::intern(py, name));
    let (Some(kind), Some(source), Some(target), Some(file_path)) = (
        exact_str(&get("kind")?), exact_str(&get("source")?),
        exact_str(&get("target")?), exact_str(&get("file_path")?),
    ) else {
        return Ok(None);
    };
    let Some(line) = exact_int(&get("line")?) else { return Ok(None) };
    let Some(extra) = extra_text(&get("extra")?, false)? else { return Ok(None) };
    Ok(Some(Edge { kind, source, target, file_path, line, extra }))
}

/// One parsed file as a `rows` blob, or None when some value is not plain
/// (Python then stores the file itself).
#[pyfunction]
pub fn file_rows_blob<'py>(
    py: Python<'py>,
    path: &Bound<'py, PyAny>,
    nodes: &Bound<'py, PyList>,
    edges: &Bound<'py, PyList>,
    fhash: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyBytes>>> {
    let (Some(path), Some(hash)) = (exact_str(path), exact_str(fhash)) else { return Ok(None) };
    let mut file = FileRows {
        path, hash,
        nodes: Vec::with_capacity(nodes.len()),
        edges: Vec::with_capacity(edges.len()),
    };
    for node in nodes.iter() {
        match node_of(py, &node)? {
            Some(node) => file.nodes.push(node),
            None => return Ok(None),
        }
    }
    for edge in edges.iter() {
        match edge_of(py, &edge)? {
            Some(edge) => file.edges.push(edge),
            None => return Ok(None),
        }
    }
    Ok(Some(PyBytes::new(py, &rows::encode(&file))))
}

// -- the rules of _replace_file_data -------------------------------------------

/// `qualified_name_of(node)`.
fn qualified_of(node: &Node) -> String {
    if node.kind == "File" {
        return node.file_path.clone();
    }
    let identity = match &node.identity_name {
        Some(name) if !name.is_empty() => name.as_str(),
        _ => node.name.as_str(),
    };
    match &node.parent_name {
        Some(parent) if !parent.is_empty() => format!("{}::{parent}.{identity}", node.file_path),
        _ => format!("{}::{identity}", node.file_path),
    }
}

/// `_symbol_of`.
fn symbol_of(qualified: &str) -> &str {
    match qualified.split_once("::") {
        Some((_, symbol)) => symbol,
        None => qualified,
    }
}

fn push_json_opt(out: &mut String, value: &Option<String>) {
    match value {
        Some(text) => pyjson::push_str(out, text),
        None => out.push_str("null"),
    }
}

/// `GraphStore._semantic_disambiguator`.
fn disambiguator(node: &Node) -> String {
    let mut payload = String::from("[");
    pyjson::push_str(&mut payload, &node.kind);
    payload.push(',');
    pyjson::push_str(&mut payload, &node.name);
    payload.push(',');
    push_json_opt(&mut payload, &node.parent_name);
    payload.push(',');
    pyjson::push_str(&mut payload, &node.language);
    for value in [&node.params, &node.return_type, &node.modifiers] {
        payload.push(',');
        push_json_opt(&mut payload, value);
    }
    payload.push_str(if node.is_test { ",true]" } else { ",false]" });
    let digest = Sha256::digest(payload.as_bytes());
    let mut hex = String::with_capacity(12);
    for byte in &digest[..6] {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

/// `_plan_file_identities` for a file with no stored rows.
fn plan_identities(nodes: &[Node], bases: &[String]) -> Vec<String> {
    let mut order: Vec<&str> = Vec::new();
    let mut by_base: HashMap<&str, Vec<usize>> = HashMap::default();
    for (index, base) in bases.iter().enumerate() {
        by_base.entry(base.as_str()).or_insert_with(|| {
            order.push(base.as_str());
            Vec::new()
        }).push(index);
    }
    let mut planned = vec![String::new(); nodes.len()];
    let mut assigned: HashSet<String> = HashSet::default();
    for base in order {
        for &index in &by_base[base] {
            let qualified = if !assigned.contains(base) {
                base.to_string()
            } else {
                let stem = format!("{base}:S{}", disambiguator(&nodes[index]));
                let mut qualified = stem.clone();
                let mut ordinal = 2;
                while assigned.contains(&qualified) {
                    qualified = format!("{stem}:{ordinal}");
                    ordinal += 1;
                }
                qualified
            };
            assigned.insert(qualified.clone());
            planned[index] = qualified;
        }
    }
    planned
}

type Collisions = HashMap<String, Vec<(i64, i64, String)>>;

/// `_collision_map`.
fn collision_map(nodes: &[Node], bases: &[String], identities: &[String]) -> Collisions {
    let mut by_base: Collisions = HashMap::default();
    for ((node, base), qualified) in nodes.iter().zip(bases).zip(identities) {
        by_base.entry(base.clone()).or_default().push((node.line_start, node.line_end, qualified.clone()));
    }
    by_base.retain(|base, found| found.len() > 1 || found[0].2 != *base);
    by_base
}

// -- a file the graph already holds rows of ---------------------------------------

const OLD_ROWS_SQL: &str = "SELECT id, kind, name, qualified_name, file_path, line_start, \
    line_end, language, parent_name, params, return_type, modifiers, \
    is_test FROM nodes WHERE file_path = ? ORDER BY id";
const STORED_SQL: &str = "SELECT qualified_name, line_start, line_end FROM nodes \
    WHERE file_path = ?";
const ORDERED_PAIRS_MAX_STEPS: usize = 1_000_000;

/// `GraphStore._collision_base` for a name without a newline.
fn collision_base(qualified: &str) -> &str {
    // The base is greedy: the longest one whose rest is a collision suffix.
    let mut end = qualified.len();
    while let Some(at) = qualified[..end].rfind(":S") {
        if at >= 1 && is_collision_identity(&qualified[..at], qualified) {
            return &qualified[..at];
        }
        end = at;
    }
    qualified
}

/// `_ordered_pairs`.
fn ordered_pairs(new_lines: &[i64], old_lines: &[i64]) -> Vec<(usize, usize)> {
    if new_lines.len() == old_lines.len() {
        return (0..new_lines.len()).map(|i| (i, i)).collect();
    }
    let new_is_longer = new_lines.len() > old_lines.len();
    let (longer, shorter) = if new_is_longer { (new_lines, old_lines) } else { (old_lines, new_lines) };
    if shorter.is_empty() {
        return Vec::new();
    }
    let skips = longer.len() - shorter.len();
    let sign = if new_is_longer { 1 } else { -1 };
    let offset = |i: usize, j: usize| (longer[i] - shorter[j]) * sign;
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(shorter.len());
    let too_many = (skips + 1)
        .checked_mul(skips + 1)
        .and_then(|square| square.checked_mul(shorter.len()))
        .is_none_or(|steps| steps > ORDERED_PAIRS_MAX_STEPS);
    if too_many {
        pairs.extend((0..shorter.len()).map(|j| (j, j)));
    } else {
        let mut cost: Vec<i64> = (0..=skips).map(|k| offset(k, 0).abs()).collect();
        let mut back: Vec<Vec<usize>> = vec![vec![usize::MAX; skips + 1]];
        for j in 1..shorter.len() {
            let mut step = vec![0i64; skips + 1];
            let mut choice = vec![0usize; skips + 1];
            for k in 0..=skips {
                let here = offset(j + k, j);
                let (mut best_cost, mut best_k) = (-1i64, 0usize);
                for previous in 0..=k {
                    let candidate = cost[previous] + (here - offset(j - 1 + previous, j - 1)).abs();
                    if best_cost < 0 || candidate < best_cost {
                        best_cost = candidate;
                        best_k = previous;
                    }
                }
                step[k] = best_cost;
                choice[k] = best_k;
            }
            back.push(choice);
            cost = step;
        }
        let mut k = (0..=skips).min_by_key(|&item| (cost[item], item)).unwrap_or(0);
        for j in (0..shorter.len()).rev() {
            pairs.push((j + k, j));
            k = back[j][k];
        }
        pairs.reverse();
    }
    if new_is_longer {
        pairs
    } else {
        pairs.into_iter().map(|(long, short)| (short, long)).collect()
    }
}

/// One row `_plan_file_identities` reads.
struct OldRow {
    id: i64,
    qualified: String,
    line_start: i64,
    kind: Option<String>,
    name: Option<String>,
    language: String,
    parent_name: Option<String>,
    params: Option<String>,
    return_type: Option<String>,
    modifiers: Option<String>,
    is_test: bool,
}

type Signature<'a> = (
    Option<&'a str>, Option<&'a str>, Option<&'a str>, &'a str,
    Option<&'a str>, Option<&'a str>, Option<&'a str>, bool,
);

/// `_semantic_signature`.
fn node_signature(node: &Node) -> Signature<'_> {
    (
        Some(&node.kind), Some(&node.name), node.parent_name.as_deref(), &node.language,
        node.params.as_deref(), node.return_type.as_deref(), node.modifiers.as_deref(),
        node.is_test,
    )
}

/// `_row_semantic_signature`.
fn row_signature(row: &OldRow) -> Signature<'_> {
    (
        row.kind.as_deref(), row.name.as_deref(), row.parent_name.as_deref(), &row.language,
        row.params.as_deref(), row.return_type.as_deref(), row.modifiers.as_deref(),
        row.is_test,
    )
}

/// The rows stored under *normalized*. Python reads them before it deletes
/// and writes, and resolves the edges after; that is the same only when every
/// one is this file's own (its path, or under `"<path>::"`), as no endpoint
/// lookup can then see it.
fn old_rows(db: *mut ffi::sqlite3, paths: &Paths, normalized: &str) -> R<Vec<OldRow>> {
    let rows = Rows::new(db, OLD_ROWS_SQL, paths)?;
    rows.bind_text(1, &paths.strip(normalized))?;
    let local_prefix = format!("{normalized}::");
    let mut found = Vec::new();
    while rows.step()? {
        let qualified = rows.req(3)?;
        if qualified.contains('\n') || (qualified != normalized && !qualified.starts_with(&local_prefix)) {
            return Err(Fail::Back);
        }
        found.push(OldRow {
            id: rows.int(0)?,
            qualified,
            line_start: rows.int(5)?,
            kind: rows.text(1)?,
            name: rows.text(2)?,
            language: rows.text(7)?.unwrap_or_default(),
            parent_name: rows.text(8)?,
            params: rows.text(9)?,
            return_type: rows.text(10)?,
            modifiers: rows.text(11)?,
            is_test: rows.truthy(12)?,
        });
    }
    Ok(found)
}

/// `_plan_file_identities` for a file with stored rows *old* (in id order).
fn plan_with_old(nodes: &[Node], bases: &[String], old: &[OldRow]) -> Vec<String> {
    let mut order: Vec<&str> = Vec::new();
    let mut new_by_base: HashMap<&str, Vec<usize>> = HashMap::default();
    for (index, base) in bases.iter().enumerate() {
        new_by_base.entry(base.as_str()).or_insert_with(|| {
            order.push(base.as_str());
            Vec::new()
        }).push(index);
    }
    let mut old_by_base: HashMap<&str, Vec<usize>> = HashMap::default();
    for (at, row) in old.iter().enumerate() {
        old_by_base.entry(collision_base(&row.qualified)).or_default().push(at);
    }
    let reserved: HashSet<&str> = old.iter().map(|row| row.qualified.as_str()).collect();
    let mut assigned: HashSet<String> = HashSet::default();
    let mut planned: Vec<Option<String>> = vec![None; nodes.len()];
    let no_rows: Vec<usize> = Vec::new();
    for base in order {
        let indices = &new_by_base[base];
        let candidates = old_by_base.get(base).unwrap_or(&no_rows);
        let mut used: HashSet<usize> = HashSet::default();
        let mut take = |planned: &mut Vec<Option<String>>, used: &mut HashSet<usize>, index: usize, at: usize| {
            let qualified = old[at].qualified.clone();
            assigned.insert(qualified.clone());
            planned[index] = Some(qualified);
            used.insert(at);
        };
        // Signature groups, each paired in order.
        let mut signatures: Vec<Signature<'_>> = Vec::new();
        let mut new_by_signature: HashMap<Signature<'_>, Vec<usize>> = HashMap::default();
        for &index in indices {
            let signature = node_signature(&nodes[index]);
            new_by_signature.entry(signature).or_insert_with(|| {
                signatures.push(signature);
                Vec::new()
            }).push(index);
        }
        let mut old_by_signature: HashMap<Signature<'_>, Vec<usize>> = HashMap::default();
        for &at in candidates {
            old_by_signature.entry(row_signature(&old[at])).or_default().push(at);
        }
        for signature in &signatures {
            let Some(old_group) = old_by_signature.get_mut(signature) else { continue };
            let group = new_by_signature.get_mut(signature).unwrap();
            group.sort_by_key(|&index| (nodes[index].line_start, index));
            old_group.sort_by_key(|&at| (old[at].line_start, old[at].id));
            let new_lines: Vec<i64> = group.iter().map(|&index| nodes[index].line_start).collect();
            let old_lines: Vec<i64> = old_group.iter().map(|&at| old[at].line_start).collect();
            for (new_pos, old_pos) in ordered_pairs(&new_lines, &old_lines) {
                take(&mut planned, &mut used, group[new_pos], old_group[old_pos]);
            }
        }
        // As many old as new left: pair them in order.
        let mut left_new: Vec<usize> =
            indices.iter().copied().filter(|&index| planned[index].is_none()).collect();
        left_new.sort_by_key(|&index| (nodes[index].line_start, index));
        let mut left_old: Vec<usize> =
            candidates.iter().copied().filter(|at| !used.contains(at)).collect();
        left_old.sort_by_key(|&at| (old[at].line_start, old[at].id));
        if !left_new.is_empty() && left_new.len() == left_old.len() {
            for (index, at) in left_new.into_iter().zip(left_old) {
                take(&mut planned, &mut used, index, at);
            }
        }
        // A single unused row at the same line.
        for &index in indices {
            if planned[index].is_some() {
                continue;
            }
            let line = nodes[index].line_start;
            let mut exact = candidates.iter().filter(|&&at| !used.contains(&at) && old[at].line_start == line);
            if let (Some(&at), None) = (exact.next(), exact.next()) {
                take(&mut planned, &mut used, index, at);
            }
        }
        drop(take);
        for &index in indices {
            if planned[index].is_some() {
                continue;
            }
            let qualified = if !reserved.contains(base) && !assigned.contains(base) {
                base.to_string()
            } else {
                let stem = format!("{base}:S{}", disambiguator(&nodes[index]));
                let mut qualified = stem.clone();
                let mut ordinal = 2;
                while reserved.contains(qualified.as_str()) || assigned.contains(&qualified) {
                    qualified = format!("{stem}:{ordinal}");
                    ordinal += 1;
                }
                qualified
            };
            assigned.insert(qualified.clone());
            planned[index] = Some(qualified);
        }
    }
    planned.into_iter().map(Option::unwrap_or_default).collect()
}

/// `_replace_file_edges`'s collision map, from the rows stored under *normalized*.
fn stored_collisions(db: *mut ffi::sqlite3, paths: &Paths, normalized: &str) -> R<Collisions> {
    let rows = Rows::new(db, STORED_SQL, paths)?;
    rows.bind_text(1, &paths.strip(normalized))?;
    let mut by_base: Collisions = HashMap::default();
    while rows.step()? {
        let qualified = rows.req(0)?;
        if qualified.contains('\n') {
            return Err(Fail::Back);
        }
        let (line_start, line_end) = (rows.int(1)?, rows.int(2)?);
        by_base.entry(collision_base(&qualified).to_string()).or_default()
            .push((line_start, line_end, qualified));
    }
    by_base.retain(|base, found| found.len() > 1 || found[0].2 != *base);
    Ok(by_base)
}

/// `_plain_collision_name`.
fn plain_name(qualified: &str) -> &str {
    let symbol = match qualified.split_once("::") {
        Some((_, symbol)) if !symbol.is_empty() => symbol,
        _ => qualified,
    };
    let bytes = symbol.as_bytes();
    let (mut start, mut i) = (0, 0);
    while i < bytes.len() {
        if bytes[i] == b':' && bytes.get(i + 1) == Some(&b':') {
            i += 2;
            start = i;
        } else if bytes[i] == b'.' {
            i += 1;
            start = i;
        } else {
            i += 1;
        }
    }
    &symbol[start..]
}

/// An edge's extra: the blob's text, or the dict an alignment made.
#[derive(Clone)]
enum Extra {
    Text(String),
    Dict(Dict),
}

impl Extra {
    fn dict(&self) -> R<Dict> {
        match self {
            Extra::Dict(dict) => Ok(dict.clone()),
            Extra::Text(text) if text == "{}" => Ok(Dict::default()),
            Extra::Text(text) => match pyjson::parse(text) {
                Some(Value::Dict(dict)) => Ok(dict),
                _ => Err(Fail::Back),
            },
        }
    }
}

/// `_ambiguous_collision_extra`.
fn ambiguous_extra(extra: &Extra, base: &str, candidates: &[String]) -> R<Extra> {
    let mut sorted: Vec<&String> = candidates.iter().collect();
    sorted.sort_by(|a, b| ((*a != base), a.as_str()).cmp(&((*b != base), b.as_str())));
    let mut marked = extra.dict()?;
    marked.items.retain(|(key, _)| !AMBIGUITY_KEYS.contains(&key.as_str()));
    let listed = sorted.iter().take(CANDIDATE_LIMIT).map(|c| Value::Str((*c).clone())).collect();
    marked.set("ambiguous_targets", Value::List(listed));
    marked.set("ambiguous_target_count", Value::Int(sorted.len() as i64));
    marked.set("ambiguous_targets_truncated", Value::Bool(sorted.len() > CANDIDATE_LIMIT));
    marked.set("collision_endpoint", Value::Str(base.to_string()));
    marked.set("confidence", Value::Float(AMBIGUOUS_SCORE));
    marked.set("confidence_tier", Value::Str(AMBIGUOUS_TIER.to_string()));
    Ok(Extra::Dict(marked))
}

struct Draft {
    kind: String,
    source: String,
    target: String,
    file_path: String,
    line: i64,
    extra: Extra,
}

/// `_align_edge_with_collisions`; None when the edge stays as it is.
fn align(
    kind: &str, source: &str, target: &str, line: i64, extra: &Extra, collisions: &Collisions,
) -> R<Option<(String, String, Option<Extra>)>> {
    if kind == "TESTED_BY" {
        return Ok(align("CALLS", target, source, line, extra, collisions)?
            .map(|(call_source, call_target, call_extra)| (call_target, call_source, call_extra)));
    }
    let empty = Vec::new();
    let mut new_source = source;
    let source_candidates = collisions.get(source).unwrap_or(&empty);
    if source_candidates.len() == 1 {
        new_source = &source_candidates[0].2;
    }
    let mut best: Option<&(i64, i64, String)> = None;
    for candidate in source_candidates {
        if candidate.0 <= line && line <= candidate.1
            && best.is_none_or(|b| candidate.1 - candidate.0 < b.1 - b.0)
        {
            best = Some(candidate);
        }
    }
    if let Some(found) = best {
        new_source = &found.2;
    }

    let mut new_target = target;
    let target_candidates = collisions.get(target).unwrap_or(&empty);
    if target_candidates.len() == 1 {
        new_target = &target_candidates[0].2;
    } else if kind == "CONTAINS" && !target_candidates.is_empty() {
        let starting: Vec<&String> =
            target_candidates.iter().filter(|c| c.0 == line).map(|c| &c.2).collect();
        if starting.len() == 1 {
            new_target = starting[0];
        }
    } else if source == target && target_candidates.iter().any(|c| c.2 == new_source) {
        new_target = new_source;
    } else if !target_candidates.is_empty() && (kind == "CALLS" || kind == "REFERENCES") {
        let candidates: Vec<String> = target_candidates.iter().map(|c| c.2.clone()).collect();
        return Ok(Some((
            new_source.to_string(),
            plain_name(target).to_string(),
            Some(ambiguous_extra(extra, target, &candidates)?),
        )));
    }
    if new_source == source && new_target == target {
        return Ok(None);
    }
    Ok(Some((new_source.to_string(), new_target.to_string(), None)))
}

/// `_is_collision_identity`.
fn is_collision_identity(base: &str, qualified: &str) -> bool {
    let Some(rest) = qualified.strip_prefix(base).and_then(|r| r.strip_prefix(":S")) else {
        return false;
    };
    let bytes = rest.as_bytes();
    if bytes.len() < 12 || !bytes[..12].iter().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b)) {
        return false;
    }
    let tail = &bytes[12..];
    if tail.is_empty() {
        return true;
    }
    let Some(number) = tail.strip_prefix(b":") else { return false };
    match number {
        [d] => (b'2'..=b'9').contains(d),
        [first, rest @ ..] if !rest.is_empty() => {
            (b'1'..=b'9').contains(first) && rest.iter().all(u8::is_ascii_digit)
        }
        _ => false,
    }
}

struct Lookups<'p> {
    range: Rows<'p>,
    exact: Rows<'p>,
    paths: &'p Paths,
}

impl Lookups<'_> {
    /// `_stored_identity_candidates`.
    fn candidates(&self, qualified: &str) -> R<Vec<String>> {
        if !qualified.contains("::") {
            return Ok(vec![qualified.to_string()]);
        }
        self.range.reset();
        self.range.bind_text(1, &self.paths.strip(&format!("{qualified}:S")))?;
        self.range.bind_text(2, &self.paths.strip(&format!("{qualified}:T")))?;
        let mut matches = Vec::new();
        while self.range.step()? {
            if let Some(found) = self.range.text(0)?
                && is_collision_identity(qualified, &found)
            {
                matches.push(found);
            }
        }
        self.range.reset();
        if matches.is_empty() {
            return Ok(vec![qualified.to_string()]);
        }
        self.exact.reset();
        self.exact.bind_text(1, &self.paths.strip(qualified))?;
        let exists = self.exact.step()?;
        self.exact.reset();
        if exists {
            matches.insert(0, qualified.to_string());
        }
        Ok(matches)
    }
}

/// `_resolve_edge_identities` with the per-file cache.
fn resolve_endpoints(
    draft: &mut Draft, local_prefix: &str, cache: &mut HashMap<String, Vec<String>>,
    lookups: &Lookups<'_>,
) -> R<()> {
    let called = match draft.kind.as_str() {
        "CALLS" | "REFERENCES" => Some(1),
        "TESTED_BY" => Some(0),
        _ => None,
    };
    for index in 0..2 {
        let endpoint = if index == 0 { &draft.source } else { &draft.target };
        if endpoint.starts_with(local_prefix) {
            continue;
        }
        if !cache.contains_key(endpoint.as_str()) {
            let found = lookups.candidates(endpoint)?;
            cache.insert(endpoint.clone(), found);
        }
        let candidates = &cache[endpoint.as_str()];
        let replaced = if candidates.len() == 1 {
            if candidates[0] == *endpoint {
                continue;
            }
            candidates[0].clone()
        } else if called == Some(index) {
            draft.extra = ambiguous_extra(&draft.extra, endpoint, candidates)?;
            plain_name(endpoint).to_string()
        } else {
            continue;
        };
        if index == 0 {
            draft.source = replaced;
        } else {
            draft.target = replaced;
        }
    }
    Ok(())
}

/// The confidence, tier and source offset `_insert_edges` reads from an extra.
fn edge_scores(extra: &Extra) -> R<(f64, Cow<'static, str>, Option<i64>)> {
    let dict = match extra {
        Extra::Text(text)
            if text == "{}" || !(text.contains("confidence") || text.contains("source_offset")) =>
        {
            return Ok((1.0, Cow::Borrowed("EXTRACTED"), None));
        }
        _ => extra.dict()?,
    };
    let confidence = match dict.get("confidence") {
        None => 1.0,
        Some(Value::Int(i)) => *i as f64,
        Some(Value::Float(f)) => *f,
        Some(Value::Bool(b)) => f64::from(u8::from(*b)),
        Some(_) => return Err(Fail::Back),
    };
    let tier = match dict.get("confidence_tier") {
        None => Cow::Borrowed("EXTRACTED"),
        Some(Value::Str(s)) => Cow::Owned(s.clone()),
        Some(_) => return Err(Fail::Back),
    };
    let offset = match dict.get("source_offset") {
        None | Some(Value::Null) => None,
        Some(Value::Int(i)) => Some(*i),
        Some(_) => return Err(Fail::Back),
    };
    Ok((confidence, tier, offset))
}

/// `_indexed_docstring` on a node extra's JSON text.
fn docstring_of(extra: &str) -> R<Option<String>> {
    if extra == "{}" || !extra.contains("\"docstring\"") {
        return Ok(None);
    }
    let Some(Value::Dict(dict)) = pyjson::parse(extra) else { return Err(Fail::Back) };
    let Some(raw) = dict.get_str("docstring") else { return Ok(None) };
    if raw.is_ascii() {
        return Ok(ascii_docstring(raw));
    }
    let joined = raw.split(py_isspace).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
    let summary: String = joined.chars().take(DOCSTRING_MAX).collect();
    Ok((!summary.is_empty()).then_some(summary))
}

struct NodeRow {
    qualified: String,
    symbol: String,
    docstring: Option<String>,
    tokens: String,
}

/// The edge rows, one per call site, the last edge at a site winning.
struct EdgeRow {
    draft: Draft,
    extra_text: String,
    confidence: f64,
    tier: Cow<'static, str>,
    offset: Option<i64>,
}

struct Plan {
    nodes: Vec<NodeRow>,
    edges: Vec<EdgeRow>,
    foreign_edges: bool,
}

/// Everything one file writes, read before it writes anything. *old* holds
/// the rows stored under its path (`_plan_file_identities` reads them).
fn plan_file(file: &mut FileRows, stem: &str, old: &[OldRow], lookups: &Lookups<'_>) -> R<Plan> {
    let normalized = file.path.as_str();
    if normalized.contains("::") || normalized.ends_with(':')
        || file.nodes.iter().any(|node| node.file_path != normalized)
    {
        return Err(Fail::Back);
    }
    let bases: Vec<String> = file.nodes.iter().map(qualified_of).collect();
    let identities = if old.is_empty() {
        plan_identities(&file.nodes, &bases)
    } else {
        plan_with_old(&file.nodes, &bases, old)
    };
    let mut nodes = Vec::with_capacity(file.nodes.len());
    for ((node, base), qualified) in file.nodes.iter().zip(&bases).zip(identities.iter()) {
        let token_name = if node.kind == "File" { "" } else { node.name.as_str() };
        let parent = node.parent_name.as_deref().unwrap_or("");
        nodes.push(NodeRow {
            qualified: qualified.clone(),
            symbol: symbol_of(base).to_string(),
            docstring: docstring_of(&node.extra)?,
            tokens: index_tokens(&[token_name, parent, stem]),
        });
    }
    let collisions = collision_map(&file.nodes, &bases, &identities);
    // The writer reads the nodes, path and hash; the edges move into the rows.
    let (edges, foreign_edges) =
        plan_edges(std::mem::take(&mut file.edges), normalized, &collisions, lookups)?;
    Ok(Plan { nodes, edges, foreign_edges })
}

/// `_aligned_edges` and the call-site collapse of `_insert_edges`: the rows,
/// and whether one is filed under another path.
fn plan_edges(
    parsed: Vec<Edge>, normalized: &str, collisions: &Collisions, lookups: &Lookups<'_>,
) -> R<(Vec<EdgeRow>, bool)> {
    let local_prefix = format!("{normalized}::");
    let mut cache: HashMap<String, Vec<String>> = HashMap::default();
    let mut edges: Vec<EdgeRow> = Vec::with_capacity(parsed.len());
    let mut foreign_edges = false;
    for edge in parsed {
        let mut extra = Extra::Text(edge.extra);
        let aligned = if collisions.is_empty() {
            None
        } else {
            align(&edge.kind, &edge.source, &edge.target, edge.line, &extra, collisions)?
        };
        let (source, target) = match aligned {
            Some((source, target, aligned_extra)) => {
                if let Some(aligned_extra) = aligned_extra {
                    extra = aligned_extra;
                }
                (source, target)
            }
            None => (edge.source, edge.target),
        };
        let mut draft = Draft {
            kind: edge.kind, source, target, file_path: edge.file_path, line: edge.line, extra,
        };
        resolve_endpoints(&mut draft, &local_prefix, &mut cache, lookups)?;
        foreign_edges |= draft.file_path != normalized;
        let (confidence, tier, offset) = edge_scores(&draft.extra)?;
        let extra_text = match std::mem::replace(&mut draft.extra, Extra::Text(String::new())) {
            Extra::Text(text) => text,
            Extra::Dict(dict) if dict.items.is_empty() => "{}".to_string(),
            Extra::Dict(dict) => pyjson::dumps_dict(&dict, false),
        };
        edges.push(EdgeRow { draft, extra_text, confidence, tier, offset });
    }
    // One row per call site: the last edge at a site wins, in the position
    // the site was first seen.
    let mut order: Vec<usize> = Vec::with_capacity(edges.len());
    {
        let mut sites: HashMap<(&str, &str, &str, &str, i64, Option<i64>), usize> =
            HashMap::default();
        for (at, row) in edges.iter().enumerate() {
            let d = &row.draft;
            let site = (
                d.kind.as_str(), d.source.as_str(), d.target.as_str(), d.file_path.as_str(),
                d.line, row.offset,
            );
            match sites.get(&site) {
                Some(&slot) => order[slot] = at,
                None => {
                    sites.insert(site, order.len());
                    order.push(at);
                }
            }
        }
    }
    if order.len() != edges.len() {
        let mut taken: Vec<Option<EdgeRow>> = edges.into_iter().map(Some).collect();
        edges = order.iter().filter_map(|&at| taken[at].take()).collect();
    }
    Ok((edges, foreign_edges))
}

/// A fresh load's guess at what `refresh_target_resolution` will write for
/// *row*: (target_resolution, confidence_tier, confidence).
///
/// A fresh build's refresh reads every CALLS, REFERENCES and TESTED_BY row
/// and writes each column whose value differs from its answer, so the guess
/// never decides what the graph ends up holding; a right guess only saves
/// that row's UPDATE. An endpoint holding `::` is taken to name a node.
/// The tier is guessed only where the refresh's answer cannot depend on the
/// stored tier: rows stored EXTRACTED, AMBIGUOUS or UNRESOLVED, which a bound
/// edge without resolver keys turns into EXTRACTED alike.
fn guessed_certainty(row: &EdgeRow) -> (Option<&'static str>, &str, f64) {
    // `_SCORE_UNRESOLVED` and `_SCORE_AMBIGUOUS` in graph.py.
    const SCORE_UNRESOLVED: f64 = 0.2;
    const SCORE_AMBIGUOUS: f64 = 0.4;
    let d = &row.draft;
    let (resolution, unbound) = match d.kind.as_str() {
        "CALLS" | "REFERENCES" => {
            let bound = d.target.contains("::");
            (Some(if bound { "direct" } else { "unresolved" }), !bound)
        }
        "TESTED_BY" => (None, !d.source.contains("::")),
        _ => return (None, &row.tier, row.confidence),
    };
    let tier = &*row.tier;
    if !matches!(tier, "EXTRACTED" | AMBIGUOUS_TIER | "UNRESOLVED") {
        return (resolution, tier, row.confidence);
    }
    if !unbound {
        return (resolution, "EXTRACTED", row.confidence);
    }
    if row.extra_text.contains("\"ambiguous_targets\"") {
        (resolution, AMBIGUOUS_TIER, SCORE_AMBIGUOUS)
    } else {
        (resolution, "UNRESOLVED", SCORE_UNRESOLVED)
    }
}

struct Writer<'p> {
    delete_nodes: Stmt,
    upsert: Stmt,
    insert: Stmt,
    delete_edges: Stmt,
    paths: &'p Paths,
}

impl Writer<'_> {
    /// Binds the stored form of *value* without a copy. A changed value is
    /// written into this parameter's own buffer, which nothing touches again
    /// until the row is stepped.
    fn text(&self, bufs: &mut [String], stmt: &Stmt, index: i32, value: &str) -> Result<(), String> {
        let stored = self.paths.strip_to(value, &mut bufs[index as usize]);
        // SAFETY: *stored* is *value* (alive for the whole write) or its
        // parameter's buffer, and every text parameter is rebound per row.
        unsafe { stmt.bind_text_static(index, stored) }
    }

    fn opt(
        &self, bufs: &mut [String], stmt: &Stmt, index: i32, value: Option<&str>,
    ) -> Result<(), String> {
        match value {
            Some(value) => self.text(bufs, stmt, index, value),
            None => stmt.bind_null(index),
        }
    }

    fn new(db: *mut ffi::sqlite3, paths: &Paths) -> Result<Writer<'_>, String> {
        Ok(Writer {
            delete_nodes: Stmt::prepare(db, "DELETE FROM nodes WHERE file_path = ?")?,
            upsert: Stmt::prepare(db, NODE_UPSERT_SQL)?,
            insert: Stmt::prepare(db, EDGE_INSERT_SQL)?,
            delete_edges: Stmt::prepare(db, "DELETE FROM edges WHERE file_path = ?")?,
            paths,
        })
    }

    fn write(
        &self, file: &FileRows, plan: &Plan, delete_nodes: bool, delete_edges: bool, guess: bool,
    ) -> Result<(), String> {
        let mut bufs: Vec<String> = vec![String::new(); 19];
        let b = bufs.as_mut_slice();
        if delete_nodes {
            self.text(b, &self.delete_nodes, 1, &file.path)?;
            self.delete_nodes.run()?;
        }
        if delete_edges {
            self.text(b, &self.delete_edges, 1, &file.path)?;
            self.delete_edges.run()?;
        }
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let s = &self.upsert;
        for (node, row) in file.nodes.iter().zip(&plan.nodes) {
            self.text(b, s, 1, &node.kind)?;
            self.text(b, s, 2, &node.name)?;
            self.text(b, s, 3, &row.qualified)?;
            self.text(b, s, 4, &node.file_path)?;
            s.bind_i64(5, node.line_start)?;
            s.bind_i64(6, node.line_end)?;
            self.text(b, s, 7, &node.language)?;
            self.opt(b, s, 8, node.parent_name.as_deref())?;
            self.opt(b, s, 9, node.params.as_deref())?;
            self.opt(b, s, 10, node.return_type.as_deref())?;
            self.opt(b, s, 11, node.modifiers.as_deref())?;
            s.bind_i64(12, i64::from(node.is_test))?;
            self.text(b, s, 13, &file.hash)?;
            self.text(b, s, 14, &node.extra)?;
            self.text(b, s, 15, &row.symbol)?;
            self.opt(b, s, 16, row.docstring.as_deref())?;
            self.text(b, s, 17, &row.tokens)?;
            s.bind_f64(18, now)?;
            s.run()?;
        }
        let s = &self.insert;
        for row in &plan.edges {
            let d = &row.draft;
            self.text(b, s, 1, &d.kind)?;
            self.text(b, s, 2, &d.source)?;
            self.text(b, s, 3, &d.target)?;
            self.text(b, s, 4, &d.file_path)?;
            s.bind_i64(5, d.line)?;
            self.text(b, s, 6, &row.extra_text)?;
            let (resolution, tier, confidence) = if guess {
                guessed_certainty(row)
            } else {
                (None, &*row.tier, row.confidence)
            };
            s.bind_f64(7, confidence)?;
            self.text(b, s, 8, tier)?;
            s.bind_f64(9, now)?;
            match resolution {
                Some(value) => self.text(b, s, 10, value)?,
                None => s.bind_null(10)?,
            }
            s.run()?;
        }
        Ok(())
    }
}

struct State {
    /// Paths some stored row is filed under: a file there has old rows.
    known: HashSet<String>,
    /// `_bulk_edge_files is not None`.
    bulk_active: bool,
}

/// The bulk load's view of what the build has stored so far.
#[pyclass(frozen, module = "crg_fast")]
pub struct FreshStore {
    state: Arc<Mutex<State>>,
}

#[pymethods]
impl FreshStore {
    #[new]
    fn new() -> Self {
        FreshStore {
            state: Arc::new(Mutex::new(State { known: HashSet::default(), bulk_active: true })),
        }
    }

    /// Whether the bulk load still skips the per-file edge DELETE.
    #[getter]
    fn bulk_active(&self) -> bool {
        self.state.lock().unwrap().bulk_active
    }

    /// A file Python stored: the paths its rows are filed under, and the
    /// bulk load's edge state after it.
    fn note(&self, paths: Vec<String>, bulk_active: bool) {
        let mut state = self.state.lock().unwrap();
        state.known.extend(paths);
        state.bulk_active = bulk_active;
    }

    /// Stages the store of *blobs* (one per file, None for a file Python
    /// stores). The job returns how many leading files it stored.
    fn stage(&self, blobs: Vec<Option<Vec<u8>>>, stems: Vec<String>, codec: CodecFields) -> PyResult<i64> {
        let state = Arc::clone(&self.state);
        let paths = paths_from(codec);
        stage(Box::new(move |db| {
            let mut state = state.lock().unwrap();
            run_job(|| {
                let lookups = Lookups {
                    range: Rows::new(db, RANGE_SQL, &paths)?,
                    exact: Rows::new(db, EXACT_SQL, &paths)?,
                    paths: &paths,
                };
                let writer = Writer::new(db, &paths)?;
                let mut stored = 0;
                for (blob, stem) in blobs.iter().zip(&stems) {
                    let Some(blob) = blob else { break };
                    let Ok(mut file) = rows::decode(blob) else { break };
                    if state.known.contains(&file.path) {
                        break;
                    }
                    let plan = match plan_file(&mut file, stem, &[], &lookups) {
                        Ok(plan) => plan,
                        Err(Fail::Back) => break,
                        Err(error) => return Err(error),
                    };
                    writer.write(&file, &plan, false, !state.bulk_active, true)?;
                    if plan.foreign_edges {
                        state.bulk_active = false;
                    }
                    state.known.insert(file.path);
                    stored += 1;
                }
                Ok(stored)
            })
        }))
    }
}

fn lookups_of<'p>(db: *mut ffi::sqlite3, paths: &'p Paths) -> R<Lookups<'p>> {
    Ok(Lookups {
        range: Rows::new(db, RANGE_SQL, paths)?,
        exact: Rows::new(db, EXACT_SQL, paths)?,
        paths,
    })
}

/// Stages `_replace_file_data` for one file of a graph that may hold rows
/// under its path. The job returns -1 when Python must store the file (it
/// has then written nothing), else 1 when an edge row is filed under another
/// path and 0 when none is. *delete_edges*: whether to run the edge DELETE.
#[pyfunction]
pub fn stage_store_file(blob: Vec<u8>, stem: String, codec: CodecFields, delete_edges: bool) -> PyResult<i64> {
    let paths = paths_from(codec);
    stage(Box::new(move |db| {
        run_job(|| {
            let mut file = rows::decode(&blob).map_err(|_| Fail::Back)?;
            let old = old_rows(db, &paths, &file.path)?;
            let lookups = lookups_of(db, &paths)?;
            let plan = plan_file(&mut file, &stem, &old, &lookups)?;
            drop(lookups);
            Writer::new(db, &paths)?.write(&file, &plan, true, delete_edges, false)?;
            Ok(i64::from(plan.foreign_edges))
        })
    }))
}

/// Stages `_replace_file_edges` for the file of *blob* (its edges; its node
/// rows stay). Returns as [`stage_store_file`] does.
#[pyfunction]
pub fn stage_store_edges(blob: Vec<u8>, codec: CodecFields, delete_edges: bool) -> PyResult<i64> {
    let paths = paths_from(codec);
    stage(Box::new(move |db| {
        run_job(|| {
            let mut file = rows::decode(&blob).map_err(|_| Fail::Back)?;
            if !file.nodes.is_empty() {
                return Err(Fail::Back);
            }
            let collisions = stored_collisions(db, &paths, &file.path)?;
            let lookups = lookups_of(db, &paths)?;
            let (edges, foreign_edges) =
                plan_edges(std::mem::take(&mut file.edges), &file.path, &collisions, &lookups)?;
            drop(lookups);
            let plan = Plan { nodes: Vec::new(), edges, foreign_edges };
            Writer::new(db, &paths)?.write(&file, &plan, false, delete_edges, false)?;
            Ok(i64::from(foreign_edges))
        })
    }))
}

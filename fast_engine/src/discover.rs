//! The file checks of discovery that touch the disk, run on several threads.
//!
//! `_keep_candidate` keeps a path when it is a regular file that is not a
//! symbolic link (`is_file()` and not `is_symlink()`) and its first 8192 bytes
//! hold no NUL byte (`_is_binary`, which counts a file it cannot read as
//! binary). This answers both for each path, the same way, without the GIL.

use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use pyo3::prelude::*;

const BINARY_PROBE_BYTES: usize = 8192;

fn regular_text_file(path: &str) -> bool {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_file() => {}
        _ => return false,
    }
    let Ok(mut file) = File::open(path) else { return false };
    let mut buf = [0u8; BINARY_PROBE_BYTES];
    let mut filled = 0;
    while filled < BINARY_PROBE_BYTES {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return false,
        }
    }
    memchr::memchr(0, &buf[..filled]).is_none()
}

/// For each path: whether it is a regular, non-link file whose head has no NUL.
#[pyfunction]
pub fn regular_text_files(py: Python<'_>, paths: Vec<String>, threads: usize) -> Vec<bool> {
    py.detach(|| {
        let workers = threads.clamp(1, 64).min(paths.len().max(1));
        if workers == 1 {
            return paths.iter().map(|p| regular_text_file(p)).collect();
        }
        // Threads take blocks of paths in turn, so one folder of large files
        // does not leave a single thread with most of the reads.
        const BLOCK: usize = 32;
        let next = AtomicUsize::new(0);
        let found: Vec<Vec<(usize, bool)>> = thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let (next, paths) = (&next, &paths);
                    scope.spawn(move || {
                        let mut mine = Vec::new();
                        loop {
                            let start = next.fetch_add(BLOCK, Ordering::Relaxed);
                            if start >= paths.len() {
                                break;
                            }
                            let end = (start + BLOCK).min(paths.len());
                            for (i, path) in paths[start..end].iter().enumerate() {
                                mine.push((start + i, regular_text_file(path)));
                            }
                        }
                        mine
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let mut out = vec![false; paths.len()];
        for (i, keep) in found.into_iter().flatten() {
            out[i] = keep;
        }
        out
    })
}

/// One file's SHA-256 as lowercase hex and whether its head holds no NUL, or
/// `None` when it cannot be read (`Path.read_bytes` raising `OSError`).
fn hash_file(path: &str) -> Option<(String, bool)> {
    use sha2::{Digest, Sha256};
    let raw = std::fs::read(path).ok()?;
    let digest = Sha256::digest(&raw);
    let mut hex = String::with_capacity(64);
    for byte in digest.iter() {
        hex.push(char::from_digit(u32::from(byte >> 4), 16)?);
        hex.push(char::from_digit(u32::from(byte & 15), 16)?);
    }
    let head = &raw[..raw.len().min(BINARY_PROBE_BYTES)];
    Some((hex, memchr::memchr(0, head).is_none()))
}

/// For each path: `(sha256 hex, no NUL in the first 8192 bytes)`, or `None`
/// when reading it fails. Same answers as reading and hashing in Python.
#[pyfunction]
pub fn hash_files(
    py: Python<'_>,
    paths: Vec<String>,
    threads: usize,
) -> Vec<Option<(String, bool)>> {
    py.detach(|| {
        let workers = threads.clamp(1, 64).min(paths.len().max(1));
        if workers == 1 {
            return paths.iter().map(|p| hash_file(p)).collect();
        }
        const BLOCK: usize = 32;
        let next = AtomicUsize::new(0);
        let found: Vec<Vec<(usize, Option<(String, bool)>)>> = thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let (next, paths) = (&next, &paths);
                    scope.spawn(move || {
                        let mut mine = Vec::new();
                        loop {
                            let start = next.fetch_add(BLOCK, Ordering::Relaxed);
                            if start >= paths.len() {
                                break;
                            }
                            let end = (start + BLOCK).min(paths.len());
                            for (i, path) in paths[start..end].iter().enumerate() {
                                mine.push((start + i, hash_file(path)));
                            }
                        }
                        mine
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let mut out: Vec<Option<(String, bool)>> = vec![None; paths.len()];
        for (i, answer) in found.into_iter().flatten() {
            out[i] = answer;
        }
        out
    })
}

/// One directory of a walk: its subdirectories and whether it holds `package.json`.
fn list_directory(dir: &Path) -> Option<(Vec<std::ffi::OsString>, bool)> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut dirs = Vec::new();
    let mut has_manifest = false;
    for entry in entries {
        // `os.walk` drops a directory it cannot finish listing.
        let entry = entry.ok()?;
        let name = entry.file_name();
        // `DirEntry.is_dir()` follows a symbolic link; an error counts as no.
        let is_dir = match entry.file_type() {
            Ok(kind) if kind.is_symlink() => std::fs::metadata(entry.path()).is_ok_and(|m| m.is_dir()),
            Ok(kind) => kind.is_dir(),
            Err(_) => false,
        };
        if is_dir {
            dirs.push(name);
        } else if name == "package.json" {
            has_manifest = true;
        }
    }
    Some((dirs, has_manifest))
}

/// The directories holding a `package.json`, in the order this walk yields them:
///
/// ```python
/// for directory, names, files in os.walk(top):
///     names[:] = [n for n in names if n != "node_modules" and not n.startswith(".")]
///     if "package.json" in files: yield directory
/// ```
///
/// Same order (each directory as `readdir` lists it, depth first), same
/// skipped folders, no descent into a symbolic link to a folder.
#[pyfunction]
pub fn package_json_dirs(py: Python<'_>, top: PathBuf) -> Vec<PathBuf> {
    py.detach(|| {
        let mut found = Vec::new();
        let mut stack = vec![top];
        while let Some(dir) = stack.pop() {
            let Some((names, has_manifest)) = list_directory(&dir) else { continue };
            if has_manifest {
                found.push(dir.clone());
            }
            for name in names.iter().rev() {
                let bytes = name.as_encoded_bytes();
                if bytes == b"node_modules" || bytes.first() == Some(&b'.') {
                    continue;
                }
                let child = dir.join(name);
                if std::fs::symlink_metadata(&child).is_ok_and(|m| m.file_type().is_symlink()) {
                    continue;
                }
                stack.push(child);
            }
        }
        found
    })
}

//! Whole-table reads split by id range across threads.
//!
//! A job runs on the caller's connection, inside the `SELECT crg_run(?, 1)`
//! that started it, where the 1 says the caller has just begun an IMMEDIATE
//! transaction and written nothing in it. While that holds, SQLite's own
//! write lock keeps every other connection from committing, and the caller's
//! snapshot is the latest committed state (WAL refuses an IMMEDIATE
//! transaction on an older one), so a new connection to the same file reads
//! exactly what the caller reads. Each thread then opens its own read-only
//! connection, reads one id range, and the caller combines the parts in range
//! order: the result is what one scan on the caller's connection would give.
//! Once the connection has changed any row (temporary tables included), or
//! without the flag, an in-memory or temporary database, or a small table,
//! the read stays on the caller's connection.

use std::cell::Cell;

use std::ffi::{CStr, CString, c_int};

use libsqlite3_sys as ffi;

use crate::pathcodec::Paths;
use crate::resolve::{Fail, R, Rows};
use crate::sqlite_ext::Stmt;

/// Below this many ids a table is read on the caller's connection.
const MIN_SPAN: i64 = 200_000;

/// The database file and the id ranges to read *table* in, or `None` when
/// the read must stay on *db*.
pub struct Plan {
    path: CString,
    pub ranges: Vec<(i64, i64)>,
}

thread_local! {
    /// The running job's connection and its change count at the start, when
    /// it started in a fresh IMMEDIATE transaction.
    static FRESH: Cell<Option<(usize, i64)>> = const { Cell::new(None) };
}

/// Marks the job about to run on *db* as fresh (or not) until dropped.
pub struct Fresh(Option<(usize, i64)>);

impl Fresh {
    pub fn enter(db: *mut ffi::sqlite3, fresh: bool) -> Fresh {
        let mark = (fresh && unsafe { write_txn(db) })
            .then(|| (db as usize, unsafe { ffi::sqlite3_total_changes64(db) }));
        Fresh(FRESH.with(|cell| cell.replace(mark)))
    }
}

impl Drop for Fresh {
    fn drop(&mut self) {
        FRESH.with(|cell| cell.set(self.0));
    }
}

unsafe fn write_txn(db: *mut ffi::sqlite3) -> bool {
    unsafe { ffi::sqlite3_txn_state(db, c"main".as_ptr()) == ffi::SQLITE_TXN_WRITE }
}

/// Whether other connections to *db*'s file read what *db* reads now.
fn same_snapshot(db: *mut ffi::sqlite3) -> bool {
    FRESH.with(Cell::get).is_some_and(|(conn, changes)| {
        conn == db as usize
            && unsafe { write_txn(db) && ffi::sqlite3_total_changes64(db) == changes }
    })
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8)
}

/// The database file a new read-only connection reads exactly what *db*
/// reads from, or `None` when reads must stay on *db*.
pub fn snapshot_file(db: *mut ffi::sqlite3) -> Option<CString> {
    if std::env::var_os("CRG_FAST_SHARDS").is_some_and(|v| v == "0") {
        return None;
    }
    if threads() < 2 || !same_snapshot(db) {
        return None;
    }
    let name = unsafe { ffi::sqlite3_db_filename(db, c"main".as_ptr()) };
    if name.is_null() {
        return None;
    }
    let path = unsafe { CStr::from_ptr(name) }.to_owned();
    (!path.as_bytes().is_empty()).then_some(path)
}

/// Runs *job* on a new read-only connection to *path*.
pub fn on_own_conn<T>(path: &CStr, job: impl FnOnce(*mut ffi::sqlite3) -> R<T>) -> R<T> {
    let conn = open(path)?;
    job(conn.0)
}

pub fn plan(db: *mut ffi::sqlite3, table: &str) -> R<Option<Plan>> {
    let Some(path) = snapshot_file(db) else { return Ok(None) };
    let threads = threads();
    let stmt = Stmt::prepare(db, &format!("SELECT min(id), max(id) FROM {table}"))
        .map_err(Fail::Sql)?;
    let (low, high) = unsafe {
        if ffi::sqlite3_step(stmt.raw) != ffi::SQLITE_ROW
            || ffi::sqlite3_column_type(stmt.raw, 0) == ffi::SQLITE_NULL
        {
            return Ok(None);
        }
        (ffi::sqlite3_column_int64(stmt.raw, 0), ffi::sqlite3_column_int64(stmt.raw, 1))
    };
    let span = high - low + 1;
    if span < MIN_SPAN {
        return Ok(None);
    }
    let step = (span + threads as i64 - 1) / threads as i64;
    let ranges = (0..threads as i64)
        .map(|i| (low + i * step, (low + (i + 1) * step - 1).min(high)))
        .filter(|(start, end)| start <= end)
        .collect();
    Ok(Some(Plan { path, ranges }))
}

struct Conn(*mut ffi::sqlite3);

impl Drop for Conn {
    fn drop(&mut self) {
        unsafe {
            ffi::sqlite3_close(self.0);
        }
    }
}

fn open(path: &CStr) -> R<Conn> {
    let mut db = std::ptr::null_mut();
    let rc = unsafe {
        ffi::sqlite3_open_v2(
            path.as_ptr(),
            &mut db,
            ffi::SQLITE_OPEN_READONLY | ffi::SQLITE_OPEN_NOMUTEX,
            std::ptr::null(),
        )
    };
    let conn = Conn(db);
    if rc != ffi::SQLITE_OK {
        return Err(Fail::Back);
    }
    unsafe {
        ffi::sqlite3_busy_timeout(db, 30_000);
    }
    Ok(conn)
}

/// Runs *sql* once per range of *plan*, each on its own thread and
/// connection, with the range bound to `?1` and `?2` (put
/// `id BETWEEN ?1 AND ?2` in the WHERE clause), and *read* consuming the
/// rows. Returns the parts in range order.
pub fn scan<T, F>(plan: &Plan, sql: &str, paths: &Paths, read: F) -> R<Vec<T>>
where
    T: Send,
    F: Fn(&Rows) -> R<T> + Sync,
{
    let read = &read;
    std::thread::scope(|scope| {
        let handles: Vec<_> = plan
            .ranges
            .iter()
            .map(|&(start, end)| {
                let path = plan.path.as_c_str();
                scope.spawn(move || -> R<T> {
                    let conn = open(path)?;
                    let rows = Rows::new(conn.0, sql, paths)?;
                    rows.bind_int(1 as c_int, start)?;
                    rows.bind_int(2 as c_int, end)?;
                    let part = read(&rows)?;
                    drop(rows);
                    drop(conn);
                    Ok(part)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or(Err(Fail::Back)))
            .collect()
    })
}

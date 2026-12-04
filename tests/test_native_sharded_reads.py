"""Native whole-table reads split across connections give what one read gives.

A native job started by ``_native_resolver_job`` runs in a fresh IMMEDIATE
transaction, and while it has written nothing it may read a large table in id
ranges, one read-only connection per thread (``fast_engine/src/shards.rs``).
The file-based community job reads every edge that way. Its stored
communities must be the ones a single read stores, and a job whose
transaction already holds uncommitted rows must read them on its own
connection. The narrowed entry-point scan looks candidates and their callers
up by index; it must keep what the Python scan keeps.
"""

import random

import pytest

from code_review_graph import communities, flows
from code_review_graph.graph import GraphStore

crg_fast = pytest.importorskip("crg_fast")

# Edge ids are spread so the table spans more ids than shards.rs reads on
# the caller's connection (MIN_SPAN).
_ID_STEP = 40_000


def _store(path, monkeypatch):
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")
    store = GraphStore(path)
    assert store._native_sql
    return store


def _fill(store, seed=3):
    rnd = random.Random(seed)
    conn = store._conn
    names = []
    for index in range(60):
        folder = ("pkg/alpha", "pkg/beta", "other/gamma")[index % 3]
        path = f"{folder}/mod{index % 4}.py"
        kind = ("Function", "Class", "Test", "Function")[index % 4]
        qualified = f"{path}::sym{index}"
        names.append(qualified)
        conn.execute(
            "INSERT INTO nodes (kind, name, qualified_name, file_path, is_test, updated_at) "
            "VALUES (?, ?, ?, ?, ?, 0)",
            (kind, f"sym{index}", qualified, path, int(kind == "Test")),
        )
    for index in range(40):
        source, target = rnd.sample(names, 2)
        kind = rnd.choice(("CALLS", "IMPORTS_FROM", "INHERITS", "REFERENCES"))
        conn.execute(
            "INSERT INTO edges (id, kind, source_qualified, target_qualified, file_path, "
            "line, updated_at) VALUES (?, ?, ?, ?, ?, 1, 0)",
            ((index + 1) * _ID_STEP, kind, source, target, source.split("::")[0]),
        )
    conn.commit()


def _dump(store):
    conn = store._conn
    ordered = conn.execute("SELECT id FROM communities ORDER BY id")
    ids = {row[0]: i for i, row in enumerate(ordered)}
    stored = [
        (ids[row[0]], *row[1:3], ids.get(row[3]), *row[4:])
        for row in conn.execute(
            "SELECT id, name, level, parent_id, cohesion, size, dominant_language, "
            "description FROM communities ORDER BY id"
        )
    ]
    members = [
        (row[0], ids.get(row[1]))
        for row in conn.execute("SELECT qualified_name, community_id FROM nodes ORDER BY id")
    ]
    return stored, members


def _native_communities(store):
    count = store._native_resolver_job(
        "stage_file_communities", 2, words=communities._non_ascii_keywords(store),
    )
    assert count > 0
    return _dump(store)


def test_split_edge_read_stores_what_one_read_stores(tmp_path, monkeypatch):
    dumps = {}
    for mode in ("python", "single", "split"):
        (tmp_path / mode).mkdir()
        store = _store(tmp_path / mode / "graph.db", monkeypatch)
        _fill(store)
        if mode == "python":
            communities.store_communities(
                store, communities.detect_communities(store, min_size=2),
            )
            dumps[mode] = _dump(store)
        else:
            monkeypatch.setenv("CRG_FAST_SHARDS", "0" if mode == "single" else "1")
            dumps[mode] = _native_communities(store)
        store.close()
    assert dumps["split"] == dumps["single"] == dumps["python"]
    assert any(row[4] not in (0, 1) for row in dumps["split"][0])


def test_uncommitted_rows_are_read_on_the_callers_connection(tmp_path, monkeypatch):
    """A job whose transaction already wrote must see those rows."""
    dumps = {}
    for mode in ("committed", "pending"):
        (tmp_path / mode).mkdir()
        store = _store(tmp_path / mode / "graph.db", monkeypatch)
        _fill(store)
        conn = store._conn
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "INSERT INTO edges (id, kind, source_qualified, target_qualified, file_path, "
            "line, updated_at) SELECT id + 1, 'CALLS', target_qualified, source_qualified, "
            "file_path, 2, 0 FROM edges"
        )
        if mode == "committed":
            conn.commit()
            dumps[mode] = _native_communities(store)
        else:
            token = crg_fast.stage_file_communities(
                2, store._codec_fields(), words=communities._non_ascii_keywords(store),
            )
            assert conn.execute("SELECT crg_run(?, 1)", (token,)).fetchone()[0] > 0
            conn.commit()
            dumps[mode] = _dump(store)
        store.close()
    assert dumps["pending"] == dumps["committed"]


def test_job_runs_with_an_engine_that_takes_the_token_alone(tmp_path, monkeypatch):
    store = _store(tmp_path / "graph.db", monkeypatch)
    _fill(store)
    expected = _native_communities(store)
    monkeypatch.delattr(crg_fast, "RUN_FRESH")
    assert _native_communities(store) == expected
    store.close()


def _fill_calls(store):
    conn = store._conn
    rows = [
        ("Function", "a.py", "a.py::main", 0),
        ("Function", "a.py", "a.py::helper", 0),
        ("Test", "a_test.py", "a_test.py::test_main", 1),
        ("Function", "b.py", "b.py::only_tested", 0),
        ("Function", "b.py", "b.py::from_file", 0),
        ("Function", "b.py", "b.py::from_nowhere", 0),
        ("Function", "b.py", "b.py::lonely", 0),
        ("Class", "c.py", "c.py::Widget", 0),
        ("File", "b.py", "b.py", 0),
    ]
    for kind, path, qualified, is_test in rows:
        conn.execute(
            "INSERT INTO nodes (kind, name, qualified_name, file_path, is_test, updated_at) "
            "VALUES (?, ?, ?, ?, ?, 0)",
            (kind, qualified.rsplit("::", 1)[-1], qualified, path, is_test),
        )
    calls = [
        ("a.py::main", "a.py::helper"),
        ("a_test.py::test_main", "b.py::only_tested"),
        ("b.py", "b.py::from_file"),
        ("ghost.py::gone", "b.py::from_nowhere"),
        ("a.py::main", "c.py::Widget"),
    ]
    for source, target in calls:
        conn.execute(
            "INSERT INTO edges (kind, source_qualified, target_qualified, file_path, line, "
            "updated_at) VALUES ('CALLS', ?, ?, 'a.py', 1, 0)",
            (source, target),
        )
    conn.commit()


@pytest.mark.parametrize(
    "among",
    [
        (["a.py"], [], []),
        (["b.py", "missing.py"], [], []),
        ([], [1, 3, 8, 999], []),
        ([], [], ["b.py::only_tested", "c.py::Widget", "nope::x"]),
        (["a.py", "a_test.py"], [2, 4], ["b.py::lonely", "a.py::main"]),
        ([], [], []),
    ],
)
def test_narrowed_entry_points_by_index_match_python(tmp_path, monkeypatch, among):
    store = _store(tmp_path / "graph.db", monkeypatch)
    _fill_calls(store)
    native = flows._native_entry_points(store, among)
    assert native is not None
    monkeypatch.setattr(flows, "_native_entry_points", lambda *args, **kwargs: None)
    python = flows._entry_points_among(store, *among)
    assert [(n.id, n.qualified_name) for n in native] == [
        (n.id, n.qualified_name) for n in python
    ]
    store.close()

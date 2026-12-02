"""A fast-engine graph keeps fewer indexes and gives freed pages back.

SQLite never returns the pages that deleted rows leave behind, so every update
grew the graph file, and two edge indexes repeated what others serve:
``idx_edges_kind`` (``idx_edges_kind_target_resolution`` leads with kind) and
``idx_edges_composite`` (``idx_edges_source_kind`` serves the edge dedup
lookup). With ``CRG_FAST_ENGINE`` on, a new graph is made with
``auto_vacuum=INCREMENTAL``, goes without those two indexes, and a build or
update releases free pages once they are a tenth of the file. The flows read
the calls in the order the composite index listed them, so they do not change.
"""

from __future__ import annotations

import pytest

from code_review_graph import flows
from code_review_graph.graph import FREE_BYTES_MIN, LEAN_DROPPED_EDGE_INDEXES, GraphStore
from code_review_graph.parser import EdgeInfo, NodeInfo


def _indexes(store: GraphStore) -> set[str]:
    return {
        row[0] for row in store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'edges'"
        )
    }


def _auto_vacuum(store: GraphStore) -> int:
    return int(store._conn.execute("PRAGMA auto_vacuum").fetchone()[0])


def _fill(store: GraphStore, files: int = 40, calls: int = 60) -> None:
    for f in range(files):
        path = f"/repo/m{f}.py"
        for i in range(calls):
            store.upsert_node(NodeInfo("Function", f"f{i}", path, i + 1, i + 1, "python"))
        for i in range(calls):
            # Targets out of name order, so the composite order differs from ids.
            target = f"{path}::f{(i * 7) % calls}"
            store.upsert_edge(EdgeInfo("CALLS", f"{path}::f{i % 5}", target, path, i))
    store.commit()


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")


def test_a_new_fast_graph_is_lean_and_reclaims_pages(tmp_path, fast):
    with GraphStore(tmp_path / "graph.db") as store:
        assert not _indexes(store) & set(LEAN_DROPPED_EDGE_INDEXES)
        assert {"idx_edges_source_kind", "idx_edges_kind_target_resolution"} <= _indexes(store)
        assert _auto_vacuum(store) == 2


def test_the_default_engine_keeps_both_indexes(tmp_path, monkeypatch):
    monkeypatch.delenv("CRG_FAST_ENGINE", raising=False)
    with GraphStore(tmp_path / "graph.db") as store:
        assert set(LEAN_DROPPED_EDGE_INDEXES) <= _indexes(store)
        assert _auto_vacuum(store) == 0


def test_a_fast_open_drops_them_from_an_older_graph(tmp_path, monkeypatch):
    db = tmp_path / "graph.db"
    monkeypatch.delenv("CRG_FAST_ENGINE", raising=False)
    GraphStore(db).close()
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")
    with GraphStore(db) as store:
        assert not _indexes(store) & set(LEAN_DROPPED_EDGE_INDEXES)


def _churn(store: GraphStore) -> None:
    _fill(store, files=120, calls=80)
    for f in range(110):
        store.remove_file_data(f"/repo/m{f}.py")
    store.commit()


def test_freed_pages_go_back_to_the_disk(tmp_path, fast):
    db = tmp_path / "graph.db"
    with GraphStore(db) as store:
        _churn(store)
        free = int(store._conn.execute("PRAGMA freelist_count").fetchone()[0])
        page_size = int(store._conn.execute("PRAGMA page_size").fetchone()[0])
        assert free * page_size >= FREE_BYTES_MIN
        size = db.stat().st_size + (tmp_path / "graph.db-wal").stat().st_size
        assert store.trim_free_pages() == free
        assert int(store._conn.execute("PRAGMA freelist_count").fetchone()[0]) == 0
        assert store.trim_free_pages() == 0
        assert store._conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0] == 10 * 80
    assert db.stat().st_size < size


def test_an_older_graph_is_switched_over_once(tmp_path, monkeypatch):
    db = tmp_path / "graph.db"
    monkeypatch.delenv("CRG_FAST_ENGINE", raising=False)
    with GraphStore(db) as store:
        _churn(store)
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")
    with GraphStore(db) as store:
        assert _auto_vacuum(store) == 0
        assert store.trim_free_pages() > 0
        assert _auto_vacuum(store) == 2
        assert int(store._conn.execute("PRAGMA freelist_count").fetchone()[0]) == 0


def test_a_few_free_pages_are_left_alone(tmp_path, fast):
    with GraphStore(tmp_path / "graph.db") as store:
        _fill(store, files=2, calls=10)
        store.remove_file_data("/repo/m0.py")
        store.commit()
        assert store.trim_free_pages() == 0


def test_lazy_flow_calls_match_the_whole_graph_read(tmp_path, fast):
    with GraphStore(tmp_path / "graph.db") as store:
        _fill(store, files=3, calls=30)
        order = flows._plan_order(store._conn, flows._CALLS_SQL, flows._CALLS_ORDERS)
        assert order == "target_qualified, file_path, line, id"
        whole = store.load_flow_adjacency().calls_out
        lazy = flows._LazyCallsOut(store, order)
        assert whole
        for source, targets in whole.items():
            assert lazy.get(source) == targets
        # The read lists each caller's targets as the composite index did.
        for targets in whole.values():
            assert targets == sorted(targets)


def test_a_default_open_puts_the_kind_index_back(tmp_path, monkeypatch):
    db = tmp_path / "graph.db"
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")
    GraphStore(db).close()
    monkeypatch.delenv("CRG_FAST_ENGINE", raising=False)
    with GraphStore(db) as store:
        assert "idx_edges_kind" in _indexes(store)
        plan = store._conn.execute(
            "EXPLAIN QUERY PLAN SELECT * FROM edges WHERE kind = 'CALLS'"
        ).fetchall()
        assert plan

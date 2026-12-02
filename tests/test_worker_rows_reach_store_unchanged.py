"""Rows a parse worker encoded natively reach the store without NodeInfo objects.

Under ``CRG_FAST_ENGINE`` a full build over an empty graph asks its workers for
``RowsBlob`` results and hands the bytes to the native store. The rows stored
must be the ones the NodeInfo path stores, and every store path that cannot take
the bytes (no fresh store, a path the blob was not encoded under) decodes them.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from code_review_graph import incremental
from code_review_graph.fast_parser import RowsBlob
from code_review_graph.graph import GraphStore

crg_fast = pytest.importorskip("crg_fast")

_SOURCE = (
    "import os\n\n\n"
    "class Engine:\n"
    "    def start(self):\n"
    "        return os.path.join('a', helper())\n\n\n"
    "def helper():\n    return 'x'\n"
)


def _rows(db: Path) -> tuple[list, list]:
    conn = sqlite3.connect(db)
    try:
        nodes = conn.execute(
            "SELECT kind, name, qualified_name, file_path, line_start, line_end, "
            "parent_name, is_test, extra FROM nodes ORDER BY id"
        ).fetchall()
        edges = conn.execute(
            "SELECT kind, source_qualified, target_qualified, file_path, line, extra "
            "FROM edges ORDER BY id"
        ).fetchall()
    finally:
        conn.close()
    return nodes, edges


def _parse(repo: Path, blobs: bool) -> tuple:
    incremental._PARSE_WORKER_STATE.__dict__.clear()
    return incremental._parse_single_file(("mod.py", str(repo)), blobs=blobs)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "mod.py").write_text(_SOURCE)
    return root


def _store(db: Path, batch: list, bulk: bool) -> None:
    store = GraphStore(db)
    try:
        if bulk:
            with store.bulk_edge_load():
                assert store.takes_rows_blobs() == hasattr(crg_fast, "FreshStore")
                store.store_file_batch(batch)
        else:
            store.store_file_batch(batch)
    finally:
        store.close()


@pytest.mark.parametrize("bulk", [True, False])
def test_blob_rows_are_the_rows_nodeinfo_stores(repo: Path, tmp_path: Path, bulk: bool) -> None:
    rel, nodes, edges, error, fhash = _parse(repo, blobs=False)
    assert error is None and isinstance(nodes, list)
    _store(tmp_path / "infos.db", [(str(repo / rel), nodes, edges, fhash)], bulk)

    rel, rows, none, error, blob_hash = _parse(repo, blobs=True)
    assert error is None and none is None and blob_hash == fhash
    assert isinstance(rows, RowsBlob)
    assert (rows.node_count, rows.edge_count) == (len(nodes), len(edges))
    _store(tmp_path / "blob.db", [(str(repo / rel), rows, [], fhash)], bulk)

    assert _rows(tmp_path / "blob.db") == _rows(tmp_path / "infos.db")


def test_blob_under_another_path_is_decoded(repo: Path, tmp_path: Path) -> None:
    """A blob encoded under a different spelling of the path is not stored as is."""
    rel, nodes, edges, _, fhash = _parse(repo, blobs=False)
    _store(tmp_path / "infos.db", [(str(repo / rel), nodes, edges, fhash)], True)

    _, rows, _, _, _ = _parse(repo, blobs=True)
    moved = RowsBlob(rows.blob, rows.path + ".elsewhere", rows.node_count, rows.edge_count)
    _store(tmp_path / "blob.db", [(str(repo / rel), moved, [], fhash)], True)

    assert _rows(tmp_path / "blob.db") == _rows(tmp_path / "infos.db")

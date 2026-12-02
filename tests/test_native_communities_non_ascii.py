"""Non-ASCII symbol names keep file-based communities native (CRG_FAST_ENGINE).

The native community job splits and lowercases ASCII names itself. It used to
hand the whole job back to Python on the first non-ASCII name, and test titles
such as ``describe:indexHtml middleware — file watching`` are common, so on
most repositories Python ran it. Python now hands over the keywords for those
names, made by its own ``_split_name`` and ``str.lower``. The stored
communities must be the ones Python stores.
"""

import sqlite3

import pytest

from code_review_graph import communities
from code_review_graph.graph import GraphStore

crg_fast = pytest.importorskip("crg_fast")

_NAMES = (
    "Straße", "ΟΔΟΣ", "ΟΔΟΣ_ΣΟΦΙΑ", "İstanbul", "décodeÉtat", "café_au_lait",
    "describe:middleware — file watching", "x spaced word", "日本語",
    "Ǆungla", "plain_ascii", "AsciiName",
)


def _fill(store):
    conn = store._conn
    rows = []
    for index, name in enumerate(_NAMES * 3):
        folder = ("pkg/alpha", "pkg/beta", "other")[index % 3]
        kind = ("Function", "Class", "Test")[index % 3]
        path = f"{folder}/mod{index % 2}.py"
        rows.append((kind, name, f"{path}::{name}#{index}", path, int(kind == "Test")))
    conn.executemany(
        "INSERT INTO nodes (kind, name, qualified_name, file_path, is_test, updated_at) "
        "VALUES (?, ?, ?, ?, ?, 0)",
        rows,
    )
    conn.commit()


def _dump(store):
    conn: sqlite3.Connection = store._conn
    return (
        [tuple(r) for r in conn.execute("SELECT * FROM communities ORDER BY id")],
        [tuple(r) for r in conn.execute(
            "SELECT qualified_name, community_id FROM nodes ORDER BY qualified_name"
        )],
    )


def test_native_job_stores_what_python_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")
    dumps = []
    for mode in ("python", "native"):
        (tmp_path / mode).mkdir()
        store = GraphStore(tmp_path / mode / "graph.db")
        assert store._native_sql
        _fill(store)
        if mode == "python":
            communities.store_communities(
                store, communities.detect_communities(store, min_size=2),
            )
        else:
            count = store._native_resolver_job(
                "stage_file_communities", 2,
                words=communities._non_ascii_keywords(store),
            )
            assert count > 0
        dumps.append(_dump(store))
        store.close()
    assert dumps[0] == dumps[1]
    assert any(not row[1].isascii() for row in dumps[1][0])


def test_native_job_hands_back_without_the_words(tmp_path, monkeypatch):
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")
    store = GraphStore(tmp_path / "graph.db")
    _fill(store)
    assert store._native_resolver_job("stage_file_communities", 2) == -1
    assert store._conn.execute("SELECT COUNT(*) FROM communities").fetchone()[0] == 0
    store.close()


def test_keywords_follow_python_unicode_rules(tmp_path, monkeypatch):
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")
    store = GraphStore(tmp_path / "graph.db")
    _fill(store)
    words = communities._non_ascii_keywords(store)
    store.close()
    assert "plain_ascii" not in words
    assert words["ΟΔΟΣ_ΣΟΦΙΑ"] == ["οδος", "σοφια"]
    assert words["İstanbul"] == ["i̇stanbul"]
    assert words["x spaced word"] == ["spaced", "word"]

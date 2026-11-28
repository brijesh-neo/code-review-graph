"""An update rebuilds the graph once when another extraction engine built it.

The native engine's Python rows may differ from the legacy parser's, so an
incremental update over a graph the other engine wrote would mix the two.
``full_build`` records the engine under ``extraction_engine``; an update that
finds another value rebuilds, and the next update is incremental again. A
graph without the key was built by the legacy engine.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from code_review_graph import incremental
from code_review_graph.graph import GraphStore
from code_review_graph.incremental import full_build, incremental_update


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (["init", "-q", "-b", "main"],):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    (repo / "a.py").write_text("def f():\n    return 1\n")
    git = ["git", "-c", "user.email=t@example.invalid", "-c", "user.name=T"]
    subprocess.run([*git, "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run([*git, "commit", "-qm", "i"], cwd=repo, check=True, capture_output=True)
    return repo


def test_an_engine_change_rebuilds_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _repo(tmp_path)
    store = GraphStore(tmp_path / "graph.db")
    try:
        monkeypatch.delenv("CRG_FAST_ENGINE", raising=False)
        full_build(repo, store)
        assert store.get_metadata("extraction_engine") == "legacy"
        assert not incremental_update(repo, store, changed_files=["a.py"]).get(
            "identity_rebuild"
        )

        monkeypatch.setattr(incremental, "FAST_EXTRACTION_VERSION", "test")
        monkeypatch.setenv("CRG_FAST_ENGINE", "1")
        first = incremental_update(repo, store, changed_files=["a.py"])
        assert first.get("identity_rebuild") is True
        assert store.get_metadata("extraction_engine") == "fast:test"
        assert not incremental_update(repo, store, changed_files=["a.py"]).get(
            "identity_rebuild"
        )
    finally:
        store.close()


def test_a_graph_without_the_key_counts_as_legacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _repo(tmp_path)
    store = GraphStore(tmp_path / "graph.db")
    try:
        monkeypatch.delenv("CRG_FAST_ENGINE", raising=False)
        full_build(repo, store)
        store.set_metadata("extraction_engine", "")
        assert not incremental_update(repo, store, changed_files=["a.py"]).get(
            "identity_rebuild"
        )
        # The native engine that stores the legacy graph needs no rebuild.
        monkeypatch.setenv("CRG_FAST_ENGINE", "1")
        assert not incremental_update(repo, store, changed_files=["a.py"]).get(
            "identity_rebuild"
        )
    finally:
        store.close()

"""``build`` under the fast engine returns once files are stored.

The child that keeps post-processing must leave the same finished graph a
foreground build leaves, and scripts (no terminal) must keep waiting.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from code_review_graph import background_build


def _repo(root: Path) -> Path:
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "a.py").write_text(
        "def helper():\n    return 1\n\n\ndef main():\n    return helper()\n"
    )
    (root / "b.py").write_text("from a import main\n\n\ndef run():\n    return main()\n")
    return root


def test_scripts_and_explicit_choices_wait(monkeypatch) -> None:
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    assert background_build.wanted(False, "full")
    assert not background_build.wanted(True, "full")
    assert not background_build.wanted(False, "none")
    monkeypatch.setenv(background_build.CHILD_LOG_ENV, "x.log")
    assert not background_build.wanted(False, "full")
    monkeypatch.delenv(background_build.CHILD_LOG_ENV)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False, raising=False)
    assert not background_build.wanted(False, "full")


def _state(db: Path) -> str | None:
    conn = sqlite3.connect(db)
    try:
        row = conn.execute("SELECT value FROM metadata WHERE key = 'build_state'").fetchone()
    finally:
        conn.close()
    return row[0] if row else None


@pytest.mark.skipif(sys.platform == "win32", reason="detached child uses POSIX sessions")
def test_child_finishes_the_graph_a_foreground_build_leaves(tmp_path, monkeypatch) -> None:
    repo = _repo(tmp_path / "repo")
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")
    monkeypatch.setenv("CRG_DATA_DIR", str(tmp_path / "bg"))
    log = tmp_path / "bg.log"

    stored, pid = background_build.run_child(["build", "--repo", str(repo)], log)
    assert stored["files_parsed"] == 2
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        time.sleep(0.05)
    assert _state(tmp_path / "bg" / "graph.db") == "complete"
    assert "Full build: 2 files" in log.read_text()

    env = {**os.environ, "CRG_DATA_DIR": str(tmp_path / "fg")}
    subprocess.run(
        [sys.executable, "-m", "code_review_graph", "build", "-q", "--repo", str(repo)],
        check=True, env=env, stdout=subprocess.DEVNULL,
    )
    cols = "kind, source_qualified, target_qualified, file_path, line, target_resolution"
    rows = []
    for name in ("bg", "fg"):
        conn = sqlite3.connect(tmp_path / name / "graph.db")
        try:
            rows.append(sorted(conn.execute(f"SELECT {cols} FROM edges").fetchall()))
        finally:
            conn.close()
    assert rows[0] == rows[1]

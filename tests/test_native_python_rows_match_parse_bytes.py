"""Pin native Python extraction: its rows equal what ``parse_bytes`` returns.

Under ``CRG_FAST_ENGINE`` a build worker turns a ``.py`` file into one
``rows`` blob (``fast_engine/src/rows.rs``) without building ``NodeInfo`` or
``EdgeInfo``. Decoded, the blob must hold the same nodes and edges, in the same
order, as the legacy ``parse_bytes`` of the same bytes. Skipped when the
``crg_fast`` module is not installed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

pytest.importorskip("crg_fast")

from code_review_graph.fast_parser import (  # noqa: E402
    is_fast_parser,
    parse_python_rows,
    rows_to_infos,
)
from code_review_graph.incremental import parse_single_file_rows  # noqa: E402
from code_review_graph.parser import CodeParser  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent

_SOURCES = {
    "pkg/__init__.py": "from .core import Engine as Engine\n",
    "pkg/core.py": (
        '"""Core."""\n'
        "import os\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from .other import Other\n"
        "\n"
        "LIMIT = 3\n"
        "\n"
        "@dataclass\n"
        "class Engine(Base, mod.Mixin):\n"
        "    '''Runs things.\\n\\n    More text.'''\n"
        "    def run(self, item: 'Other') -> int:\n"
        "        r'''Raw \\d docstring.'''\n"
        "        self.helper(item)\n"
        "        os.path.join('a', 'b')\n"
        "        data = {'k': helper, 'v': [helper, run_all]}\n"
        "        self.cache[0] = helper\n"
        "        return helper(item, key=run_all)\n"
        "    def helper(self, item):\n"
        "        \"\"\"Caf\\u00e9 \\x41 \\N{BULLET} doc.\"\"\"\n"
        "        return item\n"
        "\n"
        "def helper(x):\n"
        "    ('Paren' 'docstring')\n"
        "    return Engine().run(x)\n"
        "\n"
        "def run_all():\n"
        "    if False:\n"
        "        helper(1)\n"
        "    return [helper(i) for i in range(LIMIT)]\n"
    ),
    "tests/test_core.py": (
        "from pkg.core import Engine, helper\n"
        "\n"
        "def test_helper():\n"
        "    assert helper(1)\n"
        "\n"
        "class TestEngine:\n"
        "    def test_run(self):\n"
        "        Engine().run(2)\n"
    ),
}


def _assert_same(parser: CodeParser, path: Path) -> None:
    raw = path.read_bytes()
    blob = parse_python_rows(parser, path, raw, hashlib.sha256(raw).hexdigest())
    if raw.startswith(b"# Databricks notebook source"):
        assert blob is None
        return
    assert blob is not None
    _, file_hash, nodes, edges = rows_to_infos(blob)
    legacy_nodes, legacy_edges = parser.parse_bytes(path, raw)
    assert file_hash == hashlib.sha256(raw).hexdigest()
    assert nodes == legacy_nodes, path
    assert edges == legacy_edges, path


@pytest.fixture
def fast_engine(monkeypatch):
    monkeypatch.setenv("CRG_FAST_ENGINE", "1")


def test_rows_match_parse_bytes_on_a_small_repo(tmp_path, fast_engine):
    (tmp_path / ".git").mkdir()
    for rel, text in _SOURCES.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    parser = CodeParser(repo_root=tmp_path)
    assert is_fast_parser(parser)
    for rel in _SOURCES:
        _assert_same(parser, tmp_path / rel)


def test_rows_match_parse_bytes_on_this_package(fast_engine):
    parser = CodeParser(repo_root=_ROOT)
    files = sorted((_ROOT / "code_review_graph").rglob("*.py"))
    files += sorted((_ROOT / "tests" / "fixtures").rglob("*.py"))
    assert files
    for path in files:
        _assert_same(parser, path)


def test_worker_returns_the_blob(tmp_path, fast_engine):
    (tmp_path / ".git").mkdir()
    (tmp_path / "a.py").write_text("def f():\n    return g()\n", encoding="utf-8")
    rel, file_hash, blob, error = parse_single_file_rows(("a.py", str(tmp_path)))
    assert (rel, error) == ("a.py", None)
    assert blob is not None
    path, decoded_hash, nodes, edges = rows_to_infos(blob)
    assert (path, decoded_hash) == ((tmp_path / "a.py").as_posix(), file_hash)
    assert [n.kind for n in nodes] == ["File", "Function"]
    assert [(e.kind, e.target) for e in edges] == [
        ("CONTAINS", f"{path}::f"), ("CALLS", "g"),
    ]


def test_databricks_export_takes_the_legacy_path(tmp_path, fast_engine):
    (tmp_path / ".git").mkdir()
    source = b"# Databricks notebook source\nprint(1)\n"
    (tmp_path / "nb.py").write_bytes(source)
    parser = CodeParser(repo_root=tmp_path)
    assert parse_python_rows(parser, tmp_path / "nb.py", source, "h") is None

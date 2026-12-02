"""Parse workers take the main process's repository setup instead of rebuilding it.

Plan Step 11 (perf/worker-setup): the ignore patterns, the root workspace and
the local npm package index are computed once in the main process and seeded
into each worker's parser. A seeded parser must give the same rows as one that
computed everything itself, without reading the workspace again.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from code_review_graph import incremental, workspace_resolver
from code_review_graph.parser import CodeParser


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def monorepo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    _write(root / ".gitignore", "dist/\n")
    _write(root / "package.json", json.dumps({"name": "root", "workspaces": ["packages/*"]}))
    _write(root / "packages/shared/package.json", json.dumps({"name": "@acme/shared"}))
    _write(root / "packages/shared/index.ts", "export function helper() { return 1 }\n")
    _write(
        root / "packages/web/page.ts",
        "import { helper } from '@acme/shared'\nexport function page() { return helper() }\n",
    )
    return root


def _rows(parser: CodeParser, path: Path) -> list[str]:
    nodes, edges = parser.parse_file(path)
    return sorted(repr(n) for n in nodes) + sorted(repr(e) for e in edges)


def test_seeded_parser_matches_and_skips_workspace_load(monorepo, monkeypatch):
    page = monorepo / "packages/web/page.ts"
    expected = _rows(CodeParser(monorepo), page)
    setup = CodeParser(monorepo).worker_setup(["packages/web/page.ts"])
    assert setup["workspace"] is not None
    assert "packages" in setup

    def _no_load(*_args, **_kwargs):
        raise AssertionError("a seeded worker read the workspace again")

    monkeypatch.setattr(workspace_resolver, "_load_workspace", _no_load)
    seeded = CodeParser(monorepo)
    seeded.seed_worker_setup(setup)
    assert _rows(seeded, page) == expected


def test_setup_for_another_repository_is_ignored(monorepo, tmp_path):
    other = tmp_path / "other"
    (other / ".git").mkdir(parents=True)
    setup = CodeParser(monorepo).worker_setup(["packages/web/page.ts"])
    parser = CodeParser(other)
    parser.seed_worker_setup(setup)
    assert str(monorepo) not in parser._ignore_patterns_cache


def test_python_only_change_skips_package_scan(monorepo):
    setup = CodeParser(monorepo).worker_setup(["tool.py"])
    assert "workspace" not in setup and "packages" not in setup
    assert str(monorepo) in setup["ignore"]


def test_new_worker_parser_uses_shared_setup(monorepo, monkeypatch):
    setup = CodeParser(monorepo).worker_setup(["packages/web/page.ts"])
    monkeypatch.setattr(incremental, "_SHARED_WORKER_SETUP", dict(setup))
    parser = incremental._new_worker_parser(str(monorepo))
    assert parser._ignore_patterns_cache.get(str(monorepo)) == setup["ignore"][str(monorepo)]

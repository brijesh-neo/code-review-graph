"""The diagram command draws Mermaid (.mmd) diagrams from the stored graph, with no AI.

Pins what each diagram kind shows: services as folders, entry points per service,
added / changed / removed functions per service against a Git base, and one flow.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from code_review_graph import mermaid
from code_review_graph.flows import store_flows, trace_flows
from code_review_graph.graph import GraphStore
from code_review_graph.incremental import full_build, incremental_update

PAYMENTS = '''\
def charge(amount):
    return validate(amount)


def validate(amount):
    return amount > 0


def refund(amount):
    return -amount
'''

ORDERS = '''\
from src.payments.api import charge


def place_order(amount):
    return charge(amount)


def main():
    place_order(3)
'''


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.email=t@test", "-c", "user.name=t", *args],
        cwd=repo, check=True, capture_output=True,
    )


@pytest.fixture()
def built(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src" / "payments").mkdir(parents=True)
    (repo / "src" / "orders").mkdir(parents=True)
    (repo / "src" / "payments" / "api.py").write_text(PAYMENTS)
    (repo / "src" / "orders" / "service.py").write_text(ORDERS)
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "init")
    (repo / ".code-review-graph").mkdir()
    store = GraphStore(repo / ".code-review-graph" / "graph.db")
    assert not full_build(repo, store)["errors"]
    store_flows(store, trace_flows(store))
    yield repo, store
    store.close()


def _mermaid_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line and not line.startswith("%%")]


@pytest.mark.parametrize("rel, depth, expected", [
    ("src/services/payments/api.ts", 2, "payments"),
    ("code_review_graph/tools/build.py", 2, "code_review_graph/tools"),
    ("code_review_graph/tools/build.py", 1, "code_review_graph"),
    ("main.py", 2, "(root)"),
])
def test_service_is_the_folder_without_container_dirs(rel, depth, expected):
    assert mermaid.service_of(rel, depth) == expected


def test_labels_cannot_break_out_of_mermaid_quotes():
    label = mermaid._label('a"b<c>|d`e&f')
    for ch in '"<>|`':
        assert ch not in label


def test_services_diagram_links_orders_to_payments(built):
    repo, store = built
    text = mermaid.services_diagram(store, repo)
    assert text.startswith("flowchart LR")
    assert '"payments<br/>3 functions and classes"' in text
    assert any("-->" in line and "call" in line for line in text.splitlines())
    assert text.count(":::service") >= 2


def test_users_diagram_counts_entry_points_with_singular_plural(built):
    repo, store = built
    text = mermaid.users_diagram(store, repo)
    assert 'subgraph users["Entry points"]' in text
    assert "orders<br/>" in text
    assert "1 entry points" not in text and "1 flows" not in text


def test_changes_diagrams_count_new_changed_and_removed(built):
    repo, store = built
    api = repo / "src" / "payments" / "api.py"
    api.write_text(PAYMENTS.replace("return amount > 0", "return amount >= 0")
                   .replace("def refund(amount):\n    return -amount\n", "")
                   + "\n\ndef capture(amount):\n    return amount\n")
    summary = mermaid.summarize_changes(repo, ["src/payments/api.py"], "HEAD")
    assert summary == {"payments": {
        "added": ["capture"], "changed": ["validate"], "removed": ["refund"],
    }}
    diagrams = mermaid.changes_diagrams(store, repo, ["src/payments/api.py"], "HEAD")
    assert sorted(diagrams) == ["flows", "overview", "service-payments"]
    text = diagrams["service-payments"]
    assert '"payments: +1 new, ~1 changed, -1 removed, 1 without tests, 1 not in graph"' in text
    assert '["+ capture<br/>not in graph"]:::added' in text  # the graph is not updated yet
    assert "not in the graph yet" in text
    assert '["- refund"]:::removed' in text
    overview = diagrams["overview"]
    assert "payments<br/>+1 new, ~1 changed, -1 removed" in overview
    callers = [line for line in overview.splitlines() if line.strip().endswith('["orders"]')]
    assert len(callers) <= 1  # a caller service is declared once


def _node_id(text: str, label: str) -> str:
    return next(
        line.split("[", 1)[0].strip() for line in text.splitlines()
        if f'["{label}' in line
    )


def test_changes_diagrams_show_calls_flows_and_functions_without_tests(built):
    repo, store = built
    api = repo / "src" / "payments" / "api.py"
    api.write_text(PAYMENTS.replace(
        "    return validate(amount)", "    return validate(capture(amount))",
    ) + "\n\ndef capture(amount):\n    return amount\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_api.py").write_text(
        "from src.payments.api import validate\n\n\n"
        "def test_validate():\n    assert validate(1)\n"
    )
    _git(repo, "add", ".")
    incremental_update(repo, store, base="HEAD")
    store_flows(store, trace_flows(store))
    diagrams = mermaid.changes_diagrams(store, repo, ["src/payments/api.py"], "HEAD")
    text = diagrams["service-payments"]
    assert "not in graph" not in text
    capture = _node_id(text, "+ capture<br/>no tests")
    charge = _node_id(text, "~ charge")
    assert f"  {charge} --> {capture}" in text.splitlines()  # call between changed code
    assert "without tests" in text and "classDef untested" in text
    assert f"class {capture} untested" in text
    flows = diagrams["flows"]
    assert 'subgraph touched["Flows touched: ' in flows
    capture = _node_id(flows, "+ capture<br/>no tests")
    assert any(line.strip().endswith(f"-.- {capture}") for line in flows.splitlines())


def test_changes_diagrams_reject_unsafe_base(built):
    repo, store = built
    with pytest.raises(ValueError):
        mermaid.summarize_changes(repo, ["src/payments/api.py"], "--output=/tmp/x")


def test_flow_diagram_draws_the_calls_along_a_flow(built):
    repo, store = built
    text = mermaid.flow_diagram(store, repo, flow="main")
    assert text.splitlines()[1] == "flowchart TD"
    assert 'subgraph g1["orders"]' in text and '["payments"]' in text
    assert sum("-->" in line for line in _mermaid_lines(text)) >= 2
    entry = [line for line in text.splitlines() if line.rstrip().endswith(":::start")]
    assert len(entry) == 1 and '(["' in entry[0]  # the entry point is a stadium
    assert ":::fn" in text


def test_cli_writes_every_kind_as_mmd(built, tmp_path):
    repo, _ = built
    out = tmp_path / "diagrams"
    result = subprocess.run(
        [sys.executable, "-m", "code_review_graph", "diagram", "all",
         "--out", str(out), "--repo", str(repo), "--base", "HEAD"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    for kind in mermaid.KINDS:
        path = out / "changes" / "overview.mmd" if kind == "changes" else out / f"{kind}.mmd"
        assert path.read_text().startswith(("flowchart", "%%"))


def _story_flows(story: dict) -> str:
    return "\n".join(text for stem, text in story.items() if stem.startswith("flow-"))


def test_change_story_draws_each_change_once_explained_by_its_docstring(built):
    from code_review_graph.change_story import change_story

    repo, store = built
    api = repo / "src" / "payments" / "api.py"
    api.write_text(
        '"""Payments API. Charges and refunds."""\n\n'
        + PAYMENTS.replace("    return validate(amount)", "    return validate(capture(amount))")
        .replace("def refund(amount):\n    return -amount\n", "")
        + '\n\ndef capture(amount):\n    """Take the money from the card."""\n\n'
        "    def helper(x):\n        return x\n\n    return helper(amount)\n"
        "\n\nclass Ledger:\n    def add(self, x):\n        return x\n\n"
        "    def total(self):\n        return 0\n"
    )
    (repo / "README.md").write_text("notes\n")  # untracked: left out by default
    story = change_story(store, repo, ["src/payments/api.py", "README.md"], "HEAD")
    assert "overview" in story and any(stem.startswith("flow-1-") for stem in story)
    overview = story["overview"]
    assert "1 untracked file left out" in overview
    assert "README.md" not in overview
    flow = _story_flows(story)
    assert "Take the money from the card" in flow  # boxes explained by their docstrings
    assert '["+ helper' not in flow  # a nested function is folded into its parent
    assert '["+ Ledger' in flow and "Ledger.add" not in flow  # a new class is one box
    assert f"  {_node_id(flow, '~ charge')} --> {_node_id(flow, '+ capture')}" in flow.splitlines()
    assert '["- refund' in flow
    with_readme = change_story(store, repo, ["src/payments/api.py", "README.md"], "HEAD",
                               include_untracked=True)
    assert "README.md" in "".join(with_readme.values())


def test_change_story_frames_boxes_by_service_and_marks_endpoints(built):
    from code_review_graph.change_story import change_story

    repo, store = built
    (repo / "src" / "payments" / "api.py").write_text(
        PAYMENTS.replace("return amount > 0", "return amount >= 0")
        .replace("return validate(amount)", "return validate(amount) and amount")
    )
    (repo / "src" / "orders" / "service.py").write_text(
        ORDERS.replace("def place_order(amount):\n    return charge(amount)",
                       "@app.post('/orders')\ndef place_order(amount):\n"
                       "    return charge(amount) or charge(1)")
    )
    story = change_story(store, repo, ["src/payments/api.py", "src/orders/service.py"], "HEAD")
    flow = _story_flows(story)
    assert '["<b>payments</b>' in flow and '["<b>orders</b>' in flow  # one frame per service
    assert '(["<b>POST /orders</b><br/>~ place_order' in flow  # an endpoint is a stadium
    assert "class " in flow and " endpoint" in flow


def test_change_story_puts_decisions_on_diamonds(built):
    from code_review_graph.change_story import change_story

    repo, store = built
    (repo / "src" / "payments" / "api.py").write_text(
        "def charge(amount):\n"
        "    if not validate(amount):\n"
        "        return reject(amount)\n"
        "    return amount\n\n\n"
        "def validate(amount):\n"
        '    """Check the amount is positive."""\n'
        "    return amount > 0\n\n\n"
        "def reject(amount):\n"
        "    return None\n\n\n"
        "def refund(amount):\n"
        "    return -amount\n"
    )
    flow = _story_flows(change_story(store, repo, ["src/payments/api.py"], "HEAD"))
    assert '{"Check the amount is positive?"}' in flow
    diamond = next(line.split("{", 1)[0].strip() for line in flow.splitlines()
                   if "Check the amount is positive?" in line)
    assert f'  {diamond} -->|"no"| {_node_id(flow, "+ reject")}' in flow.splitlines()


def test_change_story_makes_one_flow_per_call_chain_framed_by_service(built):
    from code_review_graph.change_story import change_story

    repo, store = built
    (repo / "src" / "payments" / "api.py").write_text(
        PAYMENTS.replace("    return validate(amount)",
                         '    """Take a payment."""\n    return validate(amount)')
        .replace("return amount > 0", "return amount >= 0")
        .replace("return -amount", "return 0 - amount")
    )
    (repo / "src" / "orders" / "service.py").write_text(ORDERS.replace("place_order(3)",
                                                                       "place_order(4)"))
    story = change_story(store, repo, ["src/payments/api.py", "src/orders/service.py"], "HEAD")
    overview = story["overview"]
    assert '["<b>payments</b>' in overview and '["<b>orders</b>' in overview
    assert "<b>charge</b><br/><small>Take a payment</small>" in overview  # chain charge→validate
    assert "flow-1-main" in story or any(stem.endswith("-charge") for stem in story)
    assert any(stem.endswith("-refund") for stem in story)  # a lone edit is its own flow


def test_cli_changes_writes_overview_and_flows_and_detail_on_request(built, tmp_path):
    repo, _ = built
    api = repo / "src" / "payments" / "api.py"
    api.write_text(PAYMENTS.replace("return amount > 0", "return amount >= 0"))
    out = tmp_path / "changes"
    result = subprocess.run(
        [sys.executable, "-m", "code_review_graph", "diagram", "changes", "--detail",
         "--out", str(out), "--repo", str(repo), "--base", "HEAD"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "overview.mmd").exists() and list(out.glob("flow-1-*.mmd"))
    assert (out / "detail" / "service-payments.mmd").exists()


STEPS = '''\
def load(path):
    """Read the settings file."""
    return open(path).read()


def check(text):
    """Reject settings with no name."""
    return "name" in text


def save(text):
    """Write the settings back."""
    print(text)


def run(path, dry_run=False):
    """Update the settings."""
    text = load(path)
    if not check(text):
        raise ValueError("no name")
    for line in text.splitlines():
        save(line)
    if dry_run:
        return None
    save(text)
'''


@pytest.fixture()
def steps_repo(tmp_path):
    repo = tmp_path / "steps"
    repo.mkdir()
    (repo / "settings.py").write_text(STEPS)
    _git(repo, "init", "-q")
    store = GraphStore(repo / ".code-review-graph" / "graph.db")
    full_build(repo, store)
    yield repo, store
    store.close()


def test_step_flow_labels_steps_by_docstring_and_draws_decisions_loops_and_exits(steps_repo):
    from code_review_graph.step_flow import find_function, step_flow

    repo, store = steps_repo
    [node] = find_function(store, "run")
    text = step_flow(store, str(repo), node)
    assert text.startswith("---") and "flowchart TD" in text
    assert "Read the settings file" in text and "<small>load</small>" in text
    assert '{"Check?"}' in text and '|"no"| n4' in text and 'n4(["Fail: ValueError"])' in text
    assert "{{" in text and '-.->|"next"|' in text  # the loop and its back edge
    assert ":::stop" in text and ":::done" in text
    assert text.index("Read the settings file") < text.index("Write the settings back")


def test_step_flow_gives_each_kind_of_step_a_shape_and_class(steps_repo):
    """Viewers colour diagrams by class, so every kind of box carries one."""
    from code_review_graph.step_flow import find_function, step_flow

    repo, store = steps_repo
    [node] = find_function(store, "run")
    text = step_flow(store, str(repo), node)
    assert '{"Check?"}:::check' in text
    assert any(line.rstrip().endswith("}}:::loop") for line in text.splitlines())
    assert '[["Read the settings file<br/><small>load</small>"]]:::step' in text


def test_cli_steps_needs_one_entry(steps_repo, tmp_path):
    repo, _ = steps_repo
    cmd = [sys.executable, "-m", "code_review_graph", "diagram", "steps", "--repo", str(repo)]
    missing = subprocess.run(cmd, capture_output=True, text=True)
    assert missing.returncode == 2 and "--entry" in missing.stderr
    unknown = subprocess.run([*cmd, "--entry", "nope"], capture_output=True, text=True)
    assert unknown.returncode == 2
    assert "no Python, JavaScript or TypeScript function" in unknown.stderr
    out = tmp_path / "run.mmd"
    ok = subprocess.run([*cmd, "--entry", "run", "--out", str(out)],
                        capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert "Read the settings file" in out.read_text()


def test_sequence_flow_draws_calls_between_components_with_lifelines(tmp_path):
    from code_review_graph.sequence_flow import sequence_flow
    from code_review_graph.step_flow import find_function

    repo = tmp_path / "seq"
    (repo / "app").mkdir(parents=True)
    (repo / "store").mkdir()
    (repo / "store" / "db.py").write_text(
        'def save(row):\n    """Write one row."""\n    print(row)\n    print(row)\n'
        '    return row\n'
    )
    (repo / "app" / "api.py").write_text(
        "from store.db import save\n\n\n"
        'def _clean(x):\n    """Tidy the input."""\n    y = x.strip()\n    return save(y)\n\n\n'
        'def handle(x, many=False):\n    """Handle a request."""\n'
        "    if many:\n        for part in x:\n            save(part)\n"
        "    return _clean(x)\n"
    )
    _git(repo, "init", "-q")
    store = GraphStore(repo / ".code-review-graph" / "graph.db")
    try:
        full_build(repo, store)
        [node] = find_function(store, "handle")
        text = sequence_flow(store, str(repo), node)
    finally:
        store.close()
    assert "sequenceDiagram" in text
    assert "participant p1 as api.py" in text and "as db.py" in text
    assert "box " in text  # components grouped by service folder
    assert "caller->>p1: Handle a request (handle)" in text
    assert "opt Many? yes" in text and "loop for each part in x" in text
    assert "->>p2: Write one row (save)" in text and "p2-->>p1: row" in text
    assert "p1->>p1" not in text  # calls inside one component draw no arrow


JS_API = '''import { save, load } from "../store/db";

/**
 * Handle a request.
 * @param parts the parts
 */
export async function handle(parts: string[], many: boolean = false): Promise<string> {
  if (many) {
    for (const part of parts) {
      await save(part);
    }
  } else {
    const row = load(parts[0]);
    if (!row) {
      throw new Error("missing");
    }
  }
  return "ok";
}
'''

JS_DB = '''/** Write one row. */
export function save(row) {
  const out = write(row);
  return out;
}

/** Read one row. */
export const load = (key) => {
  return key;
};

function write(r) { return r; }
'''


@pytest.fixture()
def js_repo(tmp_path):
    repo = tmp_path / "js"
    (repo / "app").mkdir(parents=True)
    (repo / "store").mkdir()
    (repo / "app" / "api.ts").write_text(JS_API)
    (repo / "store" / "db.js").write_text(JS_DB)
    _git(repo, "init", "-q")
    store = GraphStore(repo / ".code-review-graph" / "graph.db")
    full_build(repo, store)
    yield repo, store
    store.close()


def test_step_and_sequence_flows_read_typescript_and_javascript(js_repo):
    from code_review_graph.sequence_flow import sequence_flow
    from code_review_graph.step_flow import find_function, step_flow

    repo, store = js_repo
    [node] = find_function(store, "handle")
    steps = step_flow(store, str(repo), node)
    assert "Handle a request" in steps and '{"Many?"}' in steps
    assert '{{"For each part in parts"}}' in steps and "Write one row" in steps
    assert '"Fail: Error"' in steps and "Read one row" in steps
    seq = sequence_flow(store, str(repo), node)
    assert "participant p1 as api.ts" in seq and "as db.js" in seq
    assert "caller->>p1: Handle a request (handle)" in seq
    assert "alt Many? yes" in seq and "loop for each part in parts" in seq
    assert "->>p2: Write one row (save)" in seq and "p2-->>p1: out" in seq


def test_js_ast_translates_statements_the_diagrams_walk():
    import ast

    from code_review_graph.js_ast import function_defs

    src = b'''class Shop {
  /** Pick a mode. */
  pick(kind, size = 1) {
    switch (kind) {
      case "a": go(); break;
      default: stop();
    }
    for (let i = 0; i < size; i++) { step(i); }
    try { risky(); } catch (e) { recover(e); } finally { close(); }
    do { again(); } while (more());
    items.forEach((x) => hidden(x));
  }
}
'''
    [(owner, fn)] = function_defs(src, "javascript")
    assert owner == "Shop" and fn.name == "pick"
    assert ast.get_docstring(fn) == "Pick a mode."
    assert [a.arg for a in fn.args.args] == ["kind", "size"] and len(fn.args.defaults) == 1
    kinds = [type(s).__name__ for s in fn.body[1:]]
    assert kinds == ["If", "Assign", "While", "Try", "While", "Expr"]
    calls = {n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name)}
    assert {"go", "stop", "step", "risky", "recover", "close", "again", "more"} <= calls
    assert "hidden" not in calls  # callbacks stay closed, as Python lambdas do



def test_file_description_skips_a_licence_header_of_several_lines():
    from code_review_graph.change_story import _purpose

    header = (
        b"/*\n"
        b" * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one\n"
        b" * or more contributor license agreements. Licensed under the Elastic License\n"
        b" * 2.0.\n"
        b" */\n\n"
    )
    assert _purpose("a.ts", header + b"import x from 'y';\n") == ""
    assert _purpose(
        "a.ts", header + b"// Reads the crash rates of each release.\nimport x from 'y';\n"
    ) == "Reads the crash rates of each release"
    assert _purpose("b.ts", b"/** Parses the settings file. */\nexport {};\n") == (
        "Parses the settings file"
    )
    go = b"// SPDX-License-Identifier: MIT\n\n// Package cache keeps rows.\n"
    assert _purpose("c.go", go) == "Package cache keeps rows"
    assert _purpose("d.ts", b"/**\n * Loads users.\n * @module users\n */\n") == "Loads users"

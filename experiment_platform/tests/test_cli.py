"""The ``cognitive-core`` CLI exercised the way a user would: one fresh interpreter per command.

Nothing here imports the package to build state; every record is created by a separate process, so these
tests also prove that state survives a process boundary and that exit codes and JSON are the contract.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from cognitive_core import canonical

TRUST = {"profile": "single-trusted-local-process", "version": 1, "containment": "none"}
COMPONENT_NAMES = ("spec", "oracle", "evaluator", "generator", "decision_rule")


class Cli:
    def __init__(self, root: Path) -> None:
        self.root = root

    def run(self, *args, store: bool = True, stdin: str | None = None):
        command = [sys.executable, "-m", "cognitive_core"]
        if store:
            command += ["--store", str(self.root)]
        command += [str(a) for a in args]
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        env.pop("COGNITIVE_CORE_STORE", None)
        proc = subprocess.run(command, capture_output=True, text=True, input=stdin, env=env, timeout=180, cwd=self.root.parent)
        text = proc.stdout.strip() or proc.stderr.strip()
        try:
            document = json.loads(text) if text else None
        except json.JSONDecodeError:
            document = None
        return proc.returncode, document, proc

    def ok(self, *args, **kwargs):
        code, document, proc = self.run(*args, **kwargs)
        assert code == 0, (code, proc.stdout, proc.stderr)
        assert document["ok"] is True
        return document["result"]

    def fails(self, expected_code, *args, **kwargs):
        code, document, proc = self.run(*args, **kwargs)
        assert code == expected_code, (code, proc.stdout, proc.stderr)
        return document

    def put(self, value, schema):
        return self.ok("artifact", "put", "--json", json.dumps(value), "--schema", schema)["ref"]

    def components(self, tag="v1"):
        return {name: self.put({"component": name, "tag": tag}, f"demo.{name}/1") for name in COMPONENT_NAMES}


def open_epoch(cli, tag="v1", lineage="lin"):
    components = cli.components(tag)
    result = cli.ok(
        "epoch", "open", "--lineage", lineage, "--components", json.dumps(components), "--authorized-by", "tester", "-k", f"epoch-{lineage}-{tag}"
    )
    return components, result


@pytest.fixture
def fresh(tmp_path):
    cli = Cli(tmp_path / "store")
    cli.ok("init")
    return cli


@pytest.fixture(scope="module")
def journey(tmp_path_factory):
    """Two hill-climb iterations (the first fails once and is retried), a graph evaluation, all through the CLI."""
    cli = Cli(tmp_path_factory.mktemp("journey") / "store")
    init = cli.ok("init", "--store-id", "journey-store")
    components, opened = open_epoch(cli)
    epoch_id = opened["subject"]["subject_id"]
    lever = cli.ok("lever", "ensure-null")
    cli.ok("entity", "declare", "pkg/1", "Package", "--artifact", json.dumps(cli.put({"package": 1}, "demo.package/1")), "-k", "e-pkg")
    cli.ok("entity", "declare", "evaluator/1", "Evaluator", "--artifact", json.dumps(components["evaluator"]), "-k", "e-eval")
    cli.ok("entity", "declare", "dataset/1", "Dataset", "--artifact", json.dumps(cli.put({"dataset": 1}, "demo.dataset/1")), "-k", "e-data")
    cli.ok("entity", "declare", "env/1", "Environment", "--artifact", json.dumps(cli.put({"env": 1}, "demo.environment/1")), "-k", "e-env")
    cli.ok("entity", "declare", "out/1", "Output", "-k", "e-out")
    runs = []
    for iteration in (0, 1):
        spec = cli.put({"candidate": iteration}, "demo.candidate/1")
        proposed = cli.ok(
            "run", "propose", "--spec", json.dumps(spec), "--epoch", epoch_id, "--campaign-id", "camp", "--iteration", iteration,
            "-k", f"prop-{iteration}",
        )
        run_id = proposed["run_id"]
        allocated = cli.ok("run", "allocate", run_id, "--expected-version", proposed["subject"]["version"], "--allocation", '{"slot": "local-0"}', "-k", f"alloc-{iteration}")
        started = cli.ok("run", "start-attempt", run_id, "--expected-version", allocated["subject"]["version"], "-k", f"start-{iteration}-1")
        version = started["subject"]["version"]
        if iteration == 0:
            failed = cli.ok(
                "run", "finish-attempt", run_id, "--expected-version", version, "--attempt-number", 1, "--outcome", "failed",
                "--cost", '{"wall_ms": 40, "tokens": 100}', "--failure", '{"code": "oom", "message": "out of memory"}', "-k", "fin-0-1",
            )
            retried = cli.ok(
                "run", "start-attempt", run_id, "--expected-version", failed["subject"]["version"], "--retry-reason", "oom", "-k", "start-0-2"
            )
            version, number = retried["subject"]["version"], 2
        else:
            number = 1
        result = cli.put({"score": 3 + iteration}, "demo.result/1")
        finished = cli.ok(
            "run", "finish-attempt", run_id, "--expected-version", version, "--attempt-number", number, "--outcome", "completed",
            "--cost", '{"wall_ms": 55, "tokens": 120}', "--result", json.dumps(result), "-k", f"fin-{iteration}-{number}",
        )
        cli.ok("run", "finish", run_id, "--expected-version", finished["subject"]["version"], "-k", f"close-{iteration}")
        runs.append(run_id)
    incidences = [
        ["in", "package", "pkg/1"], ["in", "evaluator", "evaluator/1"], ["in", "evaluator_epoch", epoch_id],
        ["in", "dataset", "dataset/1"], ["in", "lever_snapshot", lever["entity_id"]], ["in", "environment", "env/1"],
        ["out", "output", "out/1"],
    ]
    cli.ok("relation", "assert", "eval/1", "Evaluate", "--incidences", json.dumps(incidences), "-k", "rel-eval")
    return {"cli": cli, "epoch_id": epoch_id, "runs": runs, "init": init, "components": components}


# --- the journey survives process boundaries -------------------------------------------------------


def test_the_journey_is_readable_after_every_process_has_exited(journey):
    cli, (first, second) = journey["cli"], journey["runs"]
    campaign = cli.ok("run", "campaign", "camp")
    assert [r["iteration"] for r in campaign["runs"]] == [0, 1] and campaign["next_iteration"] == 2
    assert campaign["failed_attempts"] == 1 and campaign["attempt_outcomes"] == {"completed": 2, "failed": 1}
    assert campaign["total_cost"] == {"wall_ms": 150, "tokens": 340}
    attempts = cli.ok("run", "attempts", first)
    assert [(a["number"], a["outcome"], a["retry_reason"]) for a in attempts] == [(1, "failed", None), (2, "completed", "oom")]
    assert attempts[0]["failure"] == {"code": "oom", "message": "out of memory"}
    assert [r["run_id"] for r in cli.ok("run", "list", "--campaign", "camp")] == [first, second]
    show = cli.ok("run", "show", first)
    assert show["state"] == "completed" and show["attempts"] == 2 and show["epoch_id"] == journey["epoch_id"]


def test_every_store_and_run_records_the_supported_trust_profile_and_nothing_stronger(journey):
    cli = journey["cli"]
    assert journey["init"]["trust_profile"] == TRUST
    info = cli.ok("info")
    assert info["trust_profile"] == TRUST and info["store_id"] == "journey-store"
    assert info["counts"] == {"epochs": 1, "runs": 2, "requirements": 0}
    assert all(cli.ok("run", "show", run_id)["trust_profile"] == TRUST for run_id in journey["runs"])
    assert "sandbox" not in json.dumps(info).replace("not a sandbox", "").lower()


def test_ledger_and_store_verification_pass_and_a_pinned_head_detects_a_different_history(journey):
    cli = journey["cli"]
    head = cli.ok("ledger", "head")
    assert head["seq"] >= 20 and len(head["event_hash"]) == 64
    assert cli.ok("ledger", "verify", "--expect-head", f"{head['seq']}:{head['event_hash']}")["ok"] is True
    assert cli.ok("store", "verify")["ok"] is True
    wrong = cli.fails(4, "ledger", "verify", "--expect-head", f"{head['seq']}:{'0' * 64}")
    assert wrong["ok"] is False and "pinned_head" in {p["code"] for p in wrong["result"]["problems"]}
    log = cli.ok("ledger", "log", "--after", head["seq"] - 2)
    assert [e["seq"] for e in log] == [head["seq"] - 1, head["seq"]]
    assert cli.ok("ledger", "event", head["seq"])["event_hash"] == head["event_hash"]


def test_graph_queries_replay_as_of_and_export_through_the_cli(journey, tmp_path):
    cli = journey["cli"]
    first = cli.ok("graph", "snapshot")
    rebuilt = cli.ok("graph", "rebuild")
    assert rebuilt["lag"] == 0 and cli.ok("graph", "snapshot")["digest"] == first["digest"]
    assert cli.ok("graph", "verify")["ok"] is True
    early = cli.ok("graph", "snapshot", "--as-of", 3)
    assert early["as_of"] == 3 and len(early["entities"]) < len(first["entities"]) and early["relations"] == []
    found = cli.ok("graph", "find", "Evaluate", "--bind", "package=pkg/1", "--bind", f"evaluator_epoch={journey['epoch_id']}")
    assert [r["relation_id"] for r in found] == ["eval/1"]
    provenance = cli.ok("graph", "provenance", "out/1", "--direction", "up")
    assert {"pkg/1", "evaluator/1", "dataset/1", "env/1", journey["epoch_id"], "lever_snapshot/null"} <= set(provenance["entities"])
    assert cli.ok("graph", "entity", "pkg/1")["entity_kind"] == "Package"
    exported = tmp_path / "graph.json"
    result = cli.ok("graph", "export", "--output", exported)
    document = canonical.decode_canonical(exported.read_bytes())
    assert document["format"] == "cognitive-core-graph-export" and document["snapshot"]["digest"] == first["digest"]
    assert result["snapshot_digest"] == first["digest"] and result["sha256"] == canonical.sha256_hex(exported.read_bytes())
    assert document["store_id"] == "journey-store" and document["trust_profile"] == TRUST


def test_backup_then_restore_in_new_processes_resumes_the_campaign(journey, tmp_path):
    cli = journey["cli"]
    backup = tmp_path / "backup"
    report = cli.ok("store", "backup", backup)
    assert report["verified"] is True and report["head"] == cli.ok("ledger", "head")
    restored = Cli(tmp_path / "restored")
    restored_report = restored.ok("store", "restore", backup, tmp_path / "restored", store=False)
    assert restored_report["verified"] is True
    assert restored.ok("run", "campaign", "camp") == cli.ok("run", "campaign", "camp")
    assert restored.ok("graph", "snapshot")["digest"] == cli.ok("graph", "snapshot")["digest"]
    spec = restored.put({"candidate": 2}, "demo.candidate/1")
    resumed = restored.ok("run", "propose", "--spec", json.dumps(spec), "--epoch", journey["epoch_id"], "--campaign-id", "camp", "--iteration", 2, "-k", "prop-2")
    assert resumed["replayed"] is False and restored.ok("run", "campaign", "camp")["next_iteration"] == 3
    assert cli.ok("run", "campaign", "camp")["next_iteration"] == 2  # the original is untouched


# --- contract: exit codes, errors, idempotency ------------------------------------------------------


def test_usage_errors_exit_2_and_never_touch_the_store(fresh):
    assert fresh.run(store=False)[0] == 2
    assert fresh.run("no-such-command")[0] == 2
    assert fresh.run("entity", "declare", "x/1", "Kind")[0] == 2  # a write without an idempotency key
    assert fresh.ok("ledger", "head")["seq"] == 0


def test_usage_errors_are_typed_json_on_stderr_like_every_other_failure(fresh):
    code, document, proc = fresh.run("entity", "declare", "x/1", "Kind")
    assert code == 2 and proc.stdout == ""
    assert document["ok"] is False and document["error"]["type"] == "UsageError"
    assert "--idempotency-key" in document["error"]["message"] and document["error"]["usage"].startswith("usage:")
    assert fresh.run("no-such-command")[1]["error"]["type"] == "UsageError"
    code, document, _ = fresh.run("ledger", "log", "--limit", "-1")
    assert code == 2 and document["error"]["type"] == "UsageError" and "--limit" in document["error"]["message"]
    assert fresh.ok("ledger", "log", "--limit", "0") == []  # zero is a legitimate limit
    code, _, proc = fresh.run("--help", store=False)
    assert code == 0 and "containment none" in proc.stdout  # asking for help is not an error


@pytest.mark.parametrize("allocation", ["null", "[]", "3", '"text"'], ids=["null", "array", "number", "string"])
def test_an_allocation_that_is_not_an_object_is_a_domain_error_and_changes_nothing(fresh, allocation):
    _, opened = open_epoch(fresh)
    spec = fresh.put({"candidate": 1}, "demo.candidate/1")
    proposed = fresh.ok("run", "propose", "--spec", json.dumps(spec), "--epoch", opened["subject"]["subject_id"], "-k", "p1")
    head = fresh.ok("ledger", "head")
    code, document, proc = fresh.run(
        "run", "allocate", proposed["run_id"], "--expected-version", 1, "--allocation", allocation, "-k", "bad-allocation"
    )
    assert code == 3 and "Traceback" not in proc.stderr and document["error"]["type"] == "InvalidPayload"
    assert fresh.ok("ledger", "head") == head and fresh.ok("run", "show", proposed["run_id"])["state"] == "proposed"


@pytest.mark.parametrize(
    "option, value",
    [("--cost", "null"), ("--cost", '"x"'), ("--cost", "[]"), ("--failure", "3"), ("--failure", '"x"'), ("--failure", "[]")],
)
def test_finish_attempt_rejects_a_cost_or_failure_that_is_not_an_object_without_a_traceback(fresh, option, value):
    _, opened = open_epoch(fresh)
    spec = fresh.put({"candidate": 1}, "demo.candidate/1")
    proposed = fresh.ok("run", "propose", "--spec", json.dumps(spec), "--epoch", opened["subject"]["subject_id"], "-k", "p1")
    allocated = fresh.ok("run", "allocate", proposed["run_id"], "--expected-version", 1, "--allocation", "{}", "-k", "a1")
    started = fresh.ok("run", "start-attempt", proposed["run_id"], "--expected-version", allocated["subject"]["version"], "-k", "s1")
    head = fresh.ok("ledger", "head")
    arguments = {"--cost": "{}", "--failure": '{"code": "oom", "message": "m"}', option: value}
    code, document, proc = fresh.run(
        "run", "finish-attempt", proposed["run_id"], "--expected-version", started["subject"]["version"], "--attempt-number", 1,
        "--outcome", "failed", "--cost", arguments["--cost"], "--failure", arguments["--failure"], "-k", "bad-finish",
    )
    assert code == 3 and "Traceback" not in proc.stderr and document["error"]["type"] == "InvalidPayload"
    assert fresh.ok("ledger", "head") == head


@pytest.mark.parametrize(
    "command",
    [
        ("entity", "declare", "x/1", "Package", "--attributes", "3"),
        ("entity", "declare", "x/1", "Package", "--attributes", '"text"'),
        ("relation", "assert", "d/1", "Derive", "--incidences", "null"),
        ("relation", "assert", "d/1", "Derive", "--incidences", '[["in","parent","pkg/a"],["out","child","pkg/b"]]', "--attributes", "3"),
        ("relation", "assert", "d/1", "Derive", "--incidences", '[["in","parent","pkg/a"],["out","child","pkg/b"]]', "--attributes", '"text"'),
    ],
    ids=["entity-number", "entity-string", "incidences-null", "relation-number", "relation-string"],
)
def test_graph_commands_reject_attributes_or_incidences_of_the_wrong_shape_without_a_traceback(fresh, command):
    fresh.ok("entity", "declare", "pkg/a", "Package", "-k", "pa")
    fresh.ok("entity", "declare", "pkg/b", "Package", "-k", "pb")
    head = fresh.ok("ledger", "head")
    code, document, proc = fresh.run(*command, "-k", "bad-graph")
    assert code == 3 and "Traceback" not in proc.stderr and document["error"]["type"] == "InvalidPayload"
    assert fresh.ok("ledger", "head") == head


def test_domain_errors_exit_3_with_a_typed_json_error_on_stderr(fresh):
    components, opened = open_epoch(fresh)
    epoch_id = opened["subject"]["subject_id"]
    spec = fresh.put({"candidate": 1}, "demo.candidate/1")
    proposed = fresh.ok("run", "propose", "--spec", json.dumps(spec), "--epoch", epoch_id, "-k", "p1")
    code, document, proc = fresh.run("run", "allocate", proposed["run_id"], "--expected-version", 7, "--allocation", "{}", "-k", "stale")
    assert code == 3 and proc.stdout == ""
    assert document["ok"] is False and document["error"]["type"] == "VersionConflict"
    code, document, _ = fresh.run("run", "start-attempt", proposed["run_id"], "--expected-version", 1, "-k", "early")
    assert code == 3 and document["error"]["type"] == "IllegalTransition"
    code, document, _ = fresh.run("run", "show", "no-such-run")
    assert code == 3 and document["error"]["type"] == "SubjectNotFound"
    assert fresh.run("ledger", "head", store=False)[0] == 3  # no --store and no environment variable
    code, document, _ = Cli(fresh.root.parent / "nowhere").run("info")
    assert code == 3 and document["error"]["type"] == "LedgerError" and "no store" in document["error"]["message"]


def test_idempotency_keys_replay_identical_requests_and_reject_changed_ones(fresh):
    first = fresh.ok("entity", "declare", "thing/1", "Thing", "--attributes", '{"n": 1}', "-k", "declare-thing")
    again = fresh.ok("entity", "declare", "thing/1", "Thing", "--attributes", '{"n": 1}', "-k", "declare-thing")
    assert first["replayed"] is False and again["replayed"] is True and again["event"]["seq"] == first["event"]["seq"]
    code, document, _ = fresh.run("entity", "declare", "thing/1", "Thing", "--attributes", '{"n": 2}', "-k", "declare-thing")
    assert code == 3 and document["error"]["type"] == "IdempotencyConflict"
    assert fresh.ok("ledger", "head")["seq"] == first["event"]["seq"]


def test_auto_keys_are_generated_and_echoed_so_a_retry_can_reuse_them(fresh):
    one = fresh.ok("entity", "declare", "auto/1", "Thing", "-k", "auto")
    two = fresh.ok("entity", "declare", "auto/2", "Thing", "-k", "auto")
    assert one["idempotency_key"] != two["idempotency_key"] and one["idempotency_key"].startswith("auto:")
    retried = fresh.ok("entity", "declare", "auto/1", "Thing", "-k", one["idempotency_key"])
    assert retried["replayed"] is True


def test_a_tampered_ledger_exits_4_and_names_the_problem(fresh):
    fresh.ok("entity", "declare", "thing/1", "Thing", "-k", "k1")
    fresh.ok("entity", "declare", "thing/2", "Thing", "-k", "k2")
    conn = sqlite3.connect(fresh.root / "ledger.sqlite3")
    for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger'").fetchall():
        conn.execute(f'DROP TRIGGER "{name}"')
    conn.execute("UPDATE events SET recorded_at='2031-01-01T00:00:00.000000Z' WHERE seq=1")
    conn.commit()
    conn.close()
    for command in (("ledger", "verify"), ("store", "verify")):
        document = fresh.fails(4, *command)
        result = document["result"]
        problems = result["ledger"]["problems"] if command[0] == "store" else result["problems"]
        assert document["ok"] is False and "event_hash" in {p["code"] for p in problems}
    code, document, _ = fresh.run("store", "backup", fresh.root.parent / "refused")
    assert code == 4 and document["error"]["type"] == "LedgerIntegrityError"
    assert not (fresh.root.parent / "refused").exists()


def test_artifacts_round_trip_by_reference_and_corruption_is_an_integrity_exit(fresh, tmp_path):
    source = tmp_path / "payload.bin"
    source.write_bytes(b"\x00binary\xffpayload")
    ref = fresh.ok("artifact", "put", "--file", source, "--media-type", "application/octet-stream")["ref"]
    assert ref["length"] == source.stat().st_size and ref["media_type"] == "application/octet-stream"
    target = tmp_path / "copy.bin"
    fresh.ok("artifact", "get", "--ref", json.dumps(ref), "--output", target)
    assert target.read_bytes() == source.read_bytes()
    assert fresh.ok("artifact", "verify", "--ref", json.dumps(ref))["ok"] is True
    ref_file = tmp_path / "ref.json"
    ref_file.write_text(json.dumps(ref))
    assert fresh.ok("artifact", "verify", "--ref", f"@{ref_file}")["ok"] is True
    stored = fresh.root / "artifacts" / "objects" / "sha256" / ref["digest"][:2] / ref["digest"][2:]
    stored.write_bytes(stored.read_bytes()[:-3])
    assert fresh.fails(4, "artifact", "get", "--ref", json.dumps(ref), "--output", tmp_path / "bad.bin")["ok"] is False
    assert not (tmp_path / "bad.bin").exists()
    audit = fresh.fails(4, "artifact", "verify", "--all")
    assert audit["ok"] is False and [p["digest"] for p in audit["result"]["problems"]] == [ref["digest"]]
    missing = {**ref, "digest": "e" * 64}
    assert fresh.run("artifact", "verify", "--ref", json.dumps(missing))[0] == 3


def test_malformed_json_arguments_are_rejected_strictly(fresh):
    for bad in ('{"a": 1, "a": 2}', '{"x": 1.5}', '{"x": NaN}', "{not json}"):
        code, document, _ = fresh.run("artifact", "put", "--json", bad)
        assert code == 3 and document["error"]["type"] in {"CanonicalError", "InvalidPayload"}, bad


# --- requirements and epoch succession --------------------------------------------------------------


def test_requirement_amendment_flow_keeps_every_version_readable(fresh):
    criteria = [{"id": "C1", "text": "rejects NaN"}]
    tests = [{"id": "tests/test_canon.py::test_nan", "text": "NaN is rejected"}]
    defined = fresh.ok(
        "requirement", "define", "REQ-1", "--title", "Strict numbers", "--criteria", json.dumps(criteria), "--tests", json.dumps(tests),
        "--authorized-by", "tester", "-k", "req-def",
    )
    assert defined["subject"]["version"] == 1
    evidence = fresh.put({"log": "FAILED test_inf"}, "demo.evidence/1")
    amended = fresh.ok(
        "requirement", "amend", "REQ-1", "--expected-version", 1,
        "--add-criteria", json.dumps([{"id": "C2", "text": "rejects Infinity"}]),
        "--add-tests", json.dumps([{"id": "tests/test_canon.py::test_inf", "text": "Inf is rejected"}]),
        "--trigger", '{"kind": "engineering_defect", "description": "Infinity slipped through"}',
        "--failing-test", json.dumps({"test_id": "tests/test_canon.py::test_inf", "evidence": evidence}),
        "--rationale", "the defect showed the criteria were incomplete", "--authorized-by", "tester", "-k", "req-amend",
    )
    assert amended["subject"]["version"] == 2
    assert [c["id"] for c in fresh.ok("requirement", "show", "REQ-1")["criteria"]] == ["C1", "C2"]
    assert [c["id"] for c in fresh.ok("requirement", "show", "REQ-1", "--version", 1)["criteria"]] == ["C1"]
    assert fresh.ok("requirement", "show", "REQ-1")["amendments"][0]["failing_test"]["evidence"] == evidence
    assert [r["requirement_id"] for r in fresh.ok("requirement", "list")] == ["REQ-1"]
    code, document, _ = fresh.run(
        "requirement", "define", "REQ-2", "--title", "Sneaky", "--criteria", json.dumps([{"id": "S1", "text": "new oracle", "scope": "scientific"}]),
        "--tests", json.dumps(tests), "--authorized-by", "tester", "-k", "req-sci",
    )
    assert code == 3 and document["error"]["type"] == "GuardViolation" and "new epoch" in document["error"]["message"]


def test_scientific_change_is_a_new_epoch_and_the_old_epoch_stops_accepting_runs(fresh):
    components, opened = open_epoch(fresh)
    old = opened["subject"]["subject_id"]
    spec = fresh.put({"candidate": 1}, "demo.candidate/1")
    fresh.ok("run", "propose", "--spec", json.dumps(spec), "--epoch", old, "-k", "before")
    changed = {**components, "oracle": fresh.put({"component": "oracle", "tag": "v2"}, "demo.oracle/1")}
    successor = fresh.ok(
        "epoch", "succeed", old, "--components", json.dumps(changed), "--expected-version", 1, "--reason", "oracle changed",
        "--authorized-by", "tester", "-k", "succeed",
    )
    assert successor["subject"]["subject_id"] == "epoch/lin/2" and successor["subject"]["state"] == "active"
    shown_old = fresh.ok("epoch", "show", old)
    assert shown_old["state"] == "superseded" and shown_old["superseded_by"] == "epoch/lin/2"
    assert [e["epoch_id"] for e in fresh.ok("epoch", "list")] == [old, "epoch/lin/2"]
    code, document, _ = fresh.run("run", "propose", "--spec", json.dumps(spec), "--epoch", old, "-k", "after")
    assert code == 3 and document["error"]["type"] == "IllegalTransition"
    assert fresh.ok("run", "propose", "--spec", json.dumps(spec), "--epoch", "epoch/lin/2", "-k", "after-new")["replayed"] is False
    code, document, _ = fresh.run(
        "epoch", "succeed", "epoch/lin/2", "--components", json.dumps(changed), "--expected-version", 1, "--reason", "no change",
        "--authorized-by", "tester", "-k", "noop",
    )
    assert code == 3 and document["error"]["type"] in {"GuardViolation", "VersionConflict"}


# --- packaging surface ------------------------------------------------------------------------------


def test_version_and_module_entrypoint_report_without_a_store(tmp_path):
    cli = Cli(tmp_path / "unused")
    code, _, proc = cli.run("--version", store=False)
    assert code == 0 and proc.stdout.strip().startswith("cognitive-core ")
    code, _, proc = cli.run("--help", store=False)
    assert code == 0 and "init" in proc.stdout and "graph" in proc.stdout

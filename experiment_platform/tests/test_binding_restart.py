import json
import subprocess
import sys

from test_cli import Cli


def test_native_cli_receipt_is_durable_and_binds_an_actual_failed_submission(tmp_path):
    cli = Cli(tmp_path / "store")
    cli.ok("init")
    epoch = cli.ok("binding", "register")
    assert cli.ok("binding", "inspect")["artifact"] == epoch["artifact"]
    ds = cli.ok("binding", "dataset", "development")
    assert len(cli.ok("binding", "read", "development")["episodes"]) == 6
    pkg = cli.put({"fixture": True}, "binding.fixture/1")
    cli.fails(3, "binding", "read", "confirmation")
    confirmation = cli.ok("binding", "dataset", "confirmation", "--nominee", json.dumps(pkg))
    assert confirmation != ds
    assert len(cli.ok("binding", "read", "confirmation", "--nominee", json.dumps(pkg))["episodes"]) == 3
    pred = cli.put({"epoch": epoch["artifact"], "dataset": ds, "package": pkg, "episodes": []}, "binding.predictions/1")
    args = ("binding", "predictions", "development", "--package", json.dumps(pkg), "--input", json.dumps(pred), "-k", "a")
    result = cli.ok(*args)
    assert result["pass"] is False and result["counts"] == {"missing": 416}
    assert cli.ok(*args)["receipt"] == result["receipt"]
    cli.ok("binding", "control", "oracle-cheat", "-k", "b")
    cli.ok("store", "backup", tmp_path / "backup")
    recovered = Cli(tmp_path / "backup")
    assert recovered.ok("graph", "verify")["ok"]
    assert len(recovered.ok("graph", "find", "Evaluate")) == 2
    assert recovered.ok("run", "attempts", result["run_id"])[0]["result"] == result["receipt"]


def test_process_death_cannot_rerun_confirmation_and_explicit_recovery_keeps_denominator(tmp_path):
    cli = Cli(tmp_path / "store")
    cli.ok("init")
    code = """
import os, sys
from cognitive_core.binding.protocol import evaluate_runner
from cognitive_core.store import ExperimentStore
with ExperimentStore.open(sys.argv[1]) as s:
    pkg = s.artifacts.put(b"nominee", "application/octet-stream")
    adapter = s.artifacts.put(b"killed test adapter", "application/octet-stream")
    evaluate_runner(s, pkg, adapter, lambda *_: os._exit(47), partition="confirmation", key="one")
"""
    def invoke():
        return subprocess.run([sys.executable, "-c", code, str(cli.root)], cwd=tmp_path, capture_output=True, timeout=60)

    assert invoke().returncode == 47
    replay = invoke()
    assert replay.returncode != 47 and b"already started" in replay.stderr
    run, = cli.ok("run", "list")
    assert run["state"] == "running"
    result = cli.ok("binding", "recover", run["run_id"], "--reason", "worker exited with status 47")
    assert not result["pass"] and result["counts"] == {"censored": 768}
    assert cli.ok("run", "show", run["run_id"])["state"] == "censored"
    assert invoke().returncode == 0
    attempt, = cli.ok("run", "attempts", run["run_id"])
    assert attempt["cost"] == {"planned_events": 768} and attempt["result"] == result["receipt"]

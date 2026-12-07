import shutil
import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from collections import Counter

import psutil
import pytest

from cognitive_core.campaign.meter import supervise, alive
from cognitive_core.campaign.service import Campaign
from cognitive_core.broker.service import Lab
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.package import build
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.errors import GuardViolation


def receipts(campaign):
    from cognitive_core.store import ExperimentStore
    from cognitive_core.artifacts import ArtifactRef
    with ExperimentStore.open(campaign.state["store"]) as store:
        return [store.artifacts.read_json(ArtifactRef.from_dict(u["result"])) for u in campaign.state["units"]]


def confirmed(root):
    with Lab.init(root, storage="copy-allowed") as lab:
        package = build(lab.store, binding_ir(), CONFIG, key="declared-engineering-fixture")
        lab.create_candidate("root", package, key="root")
        lab.prepare("root", "root", key="prepare")
        lab.confirm("root", key="sole-engineering-confirmation")
        lab.authorize("root", reason="declared known-program engineering fixture, not replication", key="authorize")
        promotion = lab.promote("root", key="promote")
        lab.activate(promotion["promotion_id"], key="activate")
    return package


def test_external_process_cpu_and_timeout_are_measured(tmp_path):
    result = supervise({"kind": "cpu-control", "duration_ms": 250}, tmp_path / "burn",
                       cpu_limit_us=2_000_000, wall_limit_us=5_000_000)
    assert result["outcome"] == "completed"
    assert result["cost"]["cpu_us"] > 100_000
    assert result["cost"]["cpu_complete"] is True
    assert result["cost"]["rss_sampled_peak_bytes"] > 0
    timeout = supervise({"kind": "timeout-control"}, tmp_path / "timeout",
                        cpu_limit_us=2_000_000, wall_limit_us=150_000)
    assert timeout["outcome"] == "timeout"
    assert timeout["cost"]["cpu_us"] is None
    assert timeout["cost"]["cpu_complete"] is False
    assert timeout["cost"]["wall_us"] >= 150_000


def test_campaign_reopens_without_redo_and_rejects_stale_snapshot(tmp_path):
    root = tmp_path / "lab"
    confirmed(root)
    campaign = tmp_path / "campaign"
    anchor = tmp_path / "monotonic.sqlite3"
    with Lab.open(root) as lab:
        before = lab.inspect()
    with Campaign.create(campaign, lab=root, anchor=anchor, seed=71, rounds=2, arms=[0]) as c:
        assert len(c.state["allocation"]) == 8
        c.run(max_units=1)
        assert any(u["outcome"] == "completed" for u in c.state["units"]), receipts(c)
        units = list(c.state["units"])
    stale = tmp_path / "stale"
    shutil.copytree(campaign, stale)
    with Campaign.open(campaign, anchor=anchor) as c:
        c.run()
        assert c.state["finished"]
        assert c.state["units"][:len(units)] == units
        assert all(u["outcome"] == "completed" for u in c.state["units"]), receipts(c)
        assert any(p["status"] == "verified" for p in c.state["arms"]["0"]["proposals"])
        assert any(p["status"] == "cache-hit" for p in c.state["arms"]["0"]["proposals"])
        assert c.state["arms"]["static"]["incumbent"]["objective"][0] < 1825
        finished = c.inspect()
        c.run()
        assert c.inspect() == finished
        assert c.state["arms"]["0"]["round"] == 2
    with pytest.raises(GuardViolation, match="stale|checkpoint"):
        Campaign.open(stale, anchor=anchor)
    with Lab.open(root) as lab:
        after = lab.inspect()
        assert before == after
        assert lab.execute([("query", 0, 1)])["outputs"] == [[1, 1, 0]]


def test_missing_anchor_and_insufficient_budget_fail_closed(tmp_path):
    root = tmp_path / "lab"
    confirmed(root)
    anchor = tmp_path / "anchor.sqlite3"
    with Campaign.create(tmp_path / "campaign", lab=root, anchor=anchor, seed=3, rounds=1, arms=[0],
                         budget={"units": 1, "cpu_us": 10_000_000, "wall_us": 30_000_000,
                                 "unit_cpu_us": 2_000_000, "unit_wall_us": 5_000_000}) as c:
        c.run()
        assert c.state["stop"] == "budget-exhausted"
        assert len(c.state["units"]) == 1
    anchor.unlink()
    with pytest.raises(GuardViolation, match="checkpoint"):
        Campaign.open(tmp_path / "campaign", anchor=anchor)


def test_owned_process_kill_censors_once_and_continues_saved_frontier(tmp_path):
    root, campaign, anchor = tmp_path / "lab", tmp_path / "campaign", tmp_path / "checkpoint.sqlite3"
    confirmed(root)
    with Campaign.create(campaign, lab=root, anchor=anchor, seed=71, rounds=3, arms=[0]):
        pass
    command = [sys.executable, str(Path(__file__).with_name("_campaign_crash.py")), str(campaign), str(anchor)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    lines = queue.Queue()
    threading.Thread(target=lambda: lines.put(process.stdout.readline()), daemon=True).start()
    try:
        line = lines.get(timeout=150)
        assert line, process.stderr.read()
        active = json.loads(line)
        assert active["worker"]["ready_driver"]
        with Campaign.open(campaign, anchor=anchor) as c:
            completed = list(c.state["units"])
            frontier = c.state["arms"]["0"]["incumbent"]
            rng = c.state["arms"]["0"]["rng_state"]
            retrieval = c.state["arms"]["0"]["retrieval"]
            with pytest.raises(GuardViolation, match="alive"):
                c.recover()
        # This PID is the real owned supervisor, not Windows' outer venv launcher.
        psutil.Process(active["supervisor"]["pid"]).kill()
        process.communicate(timeout=15)
        until = time.monotonic() + 10
        while alive(active["worker"]) and time.monotonic() < until:
            time.sleep(0.02)
        assert not alive(active["worker"])
        with Campaign.open(campaign, anchor=anchor) as c:
            assert c.state["units"] == completed
            assert c.state["arms"]["0"]["incumbent"] == frontier
            assert c.state["arms"]["0"]["rng_state"] == rng
            assert c.state["arms"]["0"]["retrieval"] == retrieval
            c.recover()
            recovered = c.inspect()
            c.recover()
            assert recovered == c.inspect()
            assert c.state["charges"]["censored_units"] == 1
            assert c.state["units"][-1]["cost"]["cpu_us"] is None
            assert c.state["units"][-1]["reservation"]["cpu_us"] > 0
            c.run()
            assert c.state["finished"]
            assert c.state["arms"]["0"]["round"] == 3
            assert c.state["units"][:len(completed)] == completed
            assert c.state["charges"]["censored_units"] == 1
    finally:
        if process.poll() is None:
            for child in reversed(psutil.Process(process.pid).children(recursive=True)):
                child.kill()
            process.kill()
            process.wait(timeout=15)


def test_finish_projection_crash_reuses_durable_result_without_double_charge(tmp_path, monkeypatch):
    from cognitive_core.campaign.journal import Journal
    from cognitive_core.campaign import service
    root, campaign, anchor = tmp_path / "lab", tmp_path / "campaign", tmp_path / "anchor.sqlite3"
    confirmed(root)
    original = Journal.save

    def crash(self, event):
        if event["kind"] == "UnitFinished":
            raise RuntimeError("crash after projection before final checkpoint")
        return original(self, event)

    with Campaign.create(campaign, lab=root, anchor=anchor, seed=71, rounds=1, arms=[0]) as c:
        with monkeypatch.context() as patch:
            patch.setattr(Journal, "save", crash)
            with pytest.raises(RuntimeError, match="after projection"):
                c.run(max_units=1)
    monkeypatch.setattr(service, "alive", lambda identity: False)
    with Campaign.open(campaign, anchor=anchor) as c:
        c.recover()
        assert c.state["units"][0]["outcome"] == "completed", receipts(c)
        assert c.state["units"][0]["cost"]["cpu_us"] is not None
        final = c.inspect()
        c.recover()
        assert c.inspect() == final


def test_creation_gap_rebuilds_allocation_provenance(tmp_path, monkeypatch):
    root, campaign, anchor = tmp_path / "lab", tmp_path / "campaign", tmp_path / "anchor.sqlite3"
    confirmed(root)
    with monkeypatch.context() as patch:
        def crash(*args):
            raise RuntimeError("allocated but graph not yet projected")
        patch.setattr(Campaign, "_project", crash)
        with pytest.raises(RuntimeError, match="graph not yet"):
            Campaign.create(campaign, lab=root, anchor=anchor, seed=71, rounds=1, arms=[0])
    with Campaign.open(campaign, anchor=anchor) as c, Lab.open(root) as lab:
        matches = [r for r in lab.store.graph.find_relations("Derive", {})
                   if r["attributes"].get("campaign") == c.journal.identity
                   and r["attributes"].get("stage") == "allocation"]
        assert len(matches) == 1


def test_failed_sdk_resolution_retains_assigned_denominator_without_off_fallback(tmp_path, monkeypatch):
    from cognitive_core.campaign import service
    from cognitive_core.artifacts import ArtifactRef
    root, campaign, anchor = tmp_path / "lab", tmp_path / "campaign", tmp_path / "anchor.sqlite3"
    confirmed(root)
    original = service.resolve

    def unavailable(assignment, *, campaign):
        if assignment["id"] == "arm-1":
            raise GuardViolation("provider not ready")
        return original(assignment, campaign=campaign)

    monkeypatch.setattr(service, "resolve", unavailable)
    with Campaign.create(campaign, lab=root, anchor=anchor, seed=71, rounds=1, arms=[0]) as c, Lab.open(root) as lab:
        spec = lab.store.artifacts.read_json(ArtifactRef.from_dict(c.state["spec"]))
        assert len(spec["allocation"]) == 8
        assert Counter(p["status"] for p in spec["preflight"]) == {"resolved": 7, "resolution-failed": 1}
        assert spec["snapshots"][0] is None
        assert c.state["arms"]["0"]["preflight"]["status"] == "resolution-failed"

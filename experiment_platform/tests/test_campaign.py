import shutil

import pytest

from cognitive_core.campaign.meter import supervise
from cognitive_core.campaign.service import Campaign
from cognitive_core.broker.service import Lab
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.package import build
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.errors import GuardViolation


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
        c.run(max_units=5)
        assert any(u["outcome"] == "completed" for u in c.state["units"])
        units = list(c.state["units"])
    stale = tmp_path / "stale"
    shutil.copytree(campaign, stale)
    with Campaign.open(campaign, anchor=anchor) as c:
        c.run()
        assert c.state["finished"]
        assert c.state["units"][:len(units)] == units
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
                         budget={"units": 1, "cpu_us": 2_000_000, "wall_us": 2_000_000,
                                 "unit_cpu_us": 1_000_000, "unit_wall_us": 1_000_000}) as c:
        c.run()
        assert c.state["stop"] == "budget-exhausted"
        assert len(c.state["units"]) == 1
    anchor.unlink()
    with pytest.raises(GuardViolation, match="checkpoint"):
        Campaign.open(tmp_path / "campaign", anchor=anchor)

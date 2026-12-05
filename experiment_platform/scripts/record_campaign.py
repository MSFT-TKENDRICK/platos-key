"""Installed-process L5 proof. Run prepare BEFORE installing the optional campaign extra.

An incompatible historical environment may use one declared engineering fixture
before search. The script never changes an old receipt or confirms a search result.
"""

import argparse
import importlib.util
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


EVENTS = [("add", 0, 1), ("add", 1, 2), ("query", 0, 2), ("remove", 1, 2), ("query", 0, 2)]


def installed():
    import cognitive_core
    location = Path(cognitive_core.__file__).resolve()
    if "site-packages" not in location.parts:
        raise RuntimeError("requires a non-editable installed wheel")
    return location


def frozen():
    root = installed().parent
    from cognitive_core import canonical
    paths = [root / "__init__.py", *(p for name in ("binding", "compiled", "broker")
                                    for p in (root / name).iterdir() if p.suffix in (".py", ".json"))]
    return {p.relative_to(root).as_posix(): canonical.sha256_hex(p.read_bytes()) for p in sorted(paths)}


def prepare(work, archive):
    from cognitive_core import canonical
    from cognitive_core.artifacts import ArtifactRef
    from cognitive_core.broker.backup import restore
    from cognitive_core.broker.service import Lab
    from cognitive_core.compiled.ir import binding_ir
    from cognitive_core.compiled.package import _verify, _environment, build
    from cognitive_core.compiled.schema import CONFIG
    from cognitive_core.errors import GuardViolation

    installed()
    work.mkdir(parents=True, exist_ok=False)
    sdk_absent = importlib.util.find_spec("openfeature") is None
    if not sdk_absent:
        raise RuntimeError("prepare must run before installing the campaign extra")
    diagnostic, baseline_kind, root = None, None, None
    if archive is not None:
        extracted = work / "historical"
        with ZipFile(archive) as z:
            for name in z.namelist():
                destination = (extracted / name).resolve()
                if not destination.is_relative_to(extracted.resolve()):
                    raise RuntimeError("archive traversal")
                if not name.endswith("/"):
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(z.read(name))
        restored = work / "historical-lab"
        restore(extracted / "snapshot", restored)
        with Lab.open(restored) as lab:
            active = lab.record("promotion", lab.record("state").data["active"]).data
            evidence = lab.store.artifacts.read_json(ArtifactRef.from_dict(active["evidence"]))
            # First require the original package and loader source closures, independently of environment.
            lab._load(evidence["integration"])
            if evidence["environment"] != _environment(lab.store).to_dict():
                diagnostic = {"reason": "historical environment differs; no receipt patched",
                              "historical": evidence["environment"], "current": _environment(lab.store).to_dict()}
            else:
                lab.execute(EVENTS)
                root, baseline_kind = restored, "restored-confirmed-L4"
    if root is None:
        root, baseline_kind = work / "engineering-lab", "declared-known-program-engineering-fixture"
        with Lab.init(root, storage="copy-allowed") as lab:
            package = build(lab.store, binding_ir(), CONFIG, key="declared-baseline-before-search")
            lab.create_candidate("baseline", package, key="baseline")
            lab.prepare("baseline", "baseline", key="prepare")
            lab.confirm("baseline", key="sole-engineering-confirmation-before-search")
            lab.authorize("baseline", reason="One known-program engineering fixture; not independent scientific replication",
                          key="authorize")
            promotion = lab.promote("baseline", key="promote")
            lab.activate(promotion["promotion_id"], key="activate")
    with Lab.open(root) as lab:
        output = lab.execute(EVENTS)
        package = ArtifactRef.from_dict(output["package"])
        manifest, _, _ = _verify(lab.store, package)
        baseline = {"kind": baseline_kind, "historical_environment_diagnostic": diagnostic,
                    "lab": str(root.resolve()), "before": output, "state": lab.inspect(),
                    "environment": _environment(lab.store).to_dict(), "frozen_sources": frozen(),
                    "manifest": manifest, "sdk_absent_before_install": sdk_absent,
                    "scope": "known-program engineering; no new scientific replication",
                    "package": package.to_dict(),
                    "report": lab.store.artifacts.read_json(ArtifactRef.from_dict(manifest["certificate"]))}
    (work / "baseline.json").write_bytes(canonical.encode(baseline))
    return {"prepared": str(work), "baseline": baseline_kind, "package": baseline["package"],
            "sdk_absent_before_install": sdk_absent}


def crash_child(work):
    from cognitive_core.campaign.service import Campaign
    with Campaign.open(work / "campaign", anchor=work / "independent-checkpoint.sqlite3") as campaign:
        def pause(controller, worker):
            active = controller.state["active"]
            if active["task"] == {"arm": "0", "round": 1, "kind": "propose"} and worker.get("ready_driver"):
                print(json.dumps(active), flush=True)
                sys.stdin.read(1)
        campaign.run(on_spawn=pause)


def record(work, output):
    import psutil
    from cognitive_core import canonical
    from cognitive_core.artifacts import ArtifactRef
    from cognitive_core.broker.backup import backup
    from cognitive_core.broker.service import Lab
    from cognitive_core.campaign.meter import alive, supervise
    from cognitive_core.campaign.service import Campaign, closure_size, references
    from cognitive_core.compiled.package import _verify, _environment
    from cognitive_core.equiv import verify_proof
    from cognitive_core.levers.provider import sdk_identity
    from cognitive_core.store import ExperimentStore

    installed()
    baseline = canonical.decode_canonical((work / "baseline.json").read_bytes())
    with Lab.open(baseline["lab"]) as lab:
        assert baseline["frozen_sources"] == frozen()
        assert _environment(lab.store).to_dict() == baseline["environment"]
        assert lab.execute(EVENTS) == baseline["before"]
        _verify(lab.store, ArtifactRef.from_dict(baseline["package"]))
    script = Path(sys.prefix) / ("Scripts" if os.name == "nt" else "bin") / (
        "cognitive-core-campaign.exe" if os.name == "nt" else "cognitive-core-campaign")
    transcript = []
    campaign, anchor = work / "campaign", work / "independent-checkpoint.sqlite3"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COGNITIVE_CORE_STORE")}

    def call(operation, *args):
        command = [str(script), operation, str(campaign), "--anchor", str(anchor), *map(str, args)]
        p = subprocess.run(command, env=env, cwd=work, capture_output=True, text=True, encoding="utf-8", timeout=1500)
        transcript.append({"command": command, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr})
        if p.returncode:
            raise RuntimeError(f"{operation}: {p.stderr}")
        return json.loads(p.stdout)["result"]

    call("init", "--lab", baseline["lab"], "--seed", "71", "--rounds", "3")
    call("run", "--max-units", "6")
    child_command = [sys.executable, str(Path(__file__).resolve()), "--work", str(work), "--crash-child"]
    process = subprocess.Popen(child_command, cwd=work, env=env, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    lines = queue.Queue()
    threading.Thread(target=lambda: lines.put(process.stdout.readline()), daemon=True).start()
    try:
        raw = lines.get(timeout=240)
        if not raw:
            raise RuntimeError("child never reached durable checkpoint: " + process.stderr.read())
        active = json.loads(raw)
        assert active["worker"]["ready_driver"]
        before_crash = call("show")
        stale = work / "stale-campaign"
        shutil.copytree(campaign, stale)
        psutil.Process(active["supervisor"]["pid"]).kill()
        stdout, stderr = process.communicate(timeout=15)
        until = time.monotonic()+15
        while alive(active["worker"]) and time.monotonic() < until:
            time.sleep(0.02)
        assert not alive(active["worker"])
        transcript.append({"command": child_command, "launcher_pid": process.pid,
                           "terminated_supervisor": active["supervisor"], "worker": active["worker"],
                           "returncode": process.returncode, "stdout": raw + stdout, "stderr": stderr})
    finally:
        if process.poll() is None:
            for child in reversed(psutil.Process(process.pid).children(recursive=True)):
                child.kill()
            process.kill()
            process.wait(timeout=15)
    reopened = call("show")
    assert reopened == before_crash
    recovered = call("recover")
    assert recovered["state"]["charges"]["censored_units"] == 1
    assert call("recover") == recovered
    result = call("run")
    assert result["state"]["finished"] and result["state"]["stop"] is None
    assert result["state"]["units"][:len(before_crash["state"]["units"])] == before_crash["state"]["units"]
    assert call("run") == result
    from cognitive_core.errors import GuardViolation
    try:
        with Campaign.open(stale, anchor=anchor):
            raise AssertionError("stale campaign accepted")
    except GuardViolation as exc:
        stale_rejected = str(exc)
    controls = {"cpu": supervise({"kind": "cpu-control", "duration_ms": 400}, work / "cpu-positive",
                                 cpu_limit_us=3_000_000, wall_limit_us=10_000_000),
                "timeout": supervise({"kind": "timeout-control"}, work / "timeout-positive",
                                     cpu_limit_us=3_000_000, wall_limit_us=200_000)}
    assert controls["cpu"]["outcome"] == "completed" and controls["cpu"]["cost"]["cpu_us"] > 200_000
    assert controls["timeout"]["outcome"] == "timeout" and controls["timeout"]["cost"]["cpu_us"] is None
    state = result["state"]
    assert Counter(u["outcome"] for u in state["units"]) == {"completed": len(state["units"])-1, "censored": 1}
    summary, all_refs = {}, [ArtifactRef.from_dict(state["spec"])]
    audit_cpu, audit_wall = time.process_time_ns(), time.monotonic_ns()
    with Lab.open(baseline["lab"]) as lab:
        a = lab.store.artifacts
        spec = a.read_json(ArtifactRef.from_dict(state["spec"]))
        for key, arm in state["arms"].items():
            selected = ArtifactRef.from_dict(arm["incumbent"]["package"])
            manifest, ir, _ = _verify(lab.store, selected)
            report = a.read_json(ArtifactRef.from_dict(manifest["certificate"]))
            assert (selected.to_dict() == baseline["package"]
                    or selected.to_dict() in [c["package"] for c in arm["archive"].values()])
            proofs = []
            for candidate in arm["archive"].values():
                compiled, _, _ = _verify(lab.store, ArtifactRef.from_dict(candidate["package"]))
                assert compiled["ir"] == candidate["ir"]
                proof = a.read_json(ArtifactRef.from_dict(candidate["proof"]))
                verify_proof(a.read(ArtifactRef.from_dict(spec["reference"])),
                             a.read(ArtifactRef.from_dict(candidate["ir"])), proof)
                measurement = a.read_json(ArtifactRef.from_dict(candidate["receipt"]))
                assert measurement["pass"] and measurement["counts"] == {"correct": 416}
                assert measurement["bindings"]["package"] == candidate["package"]
                proofs.append({"ir": candidate["ir"], "proof": candidate["proof"], "receipt": candidate["receipt"],
                               "package": candidate["package"], "report": candidate["report"],
                               "coverage": {k: v for k, v in proof["coverage"].items() if k != "by_token"}})
            summary[key] = {"assignment": None if key == "static" else state["allocation"][int(key)],
                            "preflight": arm["preflight"],
                            "rounds": arm["round"], "proposals": len(arm["proposals"]),
                            "statuses": dict(Counter(p["status"] for p in arm["proposals"])),
                            "incumbent": arm["incumbent"], "report": report, "proofs": proofs,
                            "consumption": arm.get("consumption"), "reference_queries": arm.get("reference_queries", 0),
                            "improvements": arm["improvements"], "closure": closure_size(lab.store, [selected])}
        assert lab.inspect() == baseline["state"]
        assert lab.execute(EVENTS) == baseline["before"]
        lab.store.verify().raise_if_failed()
        for u in state["units"]:
            all_refs.extend([ArtifactRef.from_dict(u["result"]), ArtifactRef.from_dict(u["request"])])
        full_closure = closure_size(lab.store, all_refs)
        baseline_closure = closure_size(lab.store, [ArtifactRef.from_dict(baseline["package"])])
        snapshot = backup(lab, work / "final-snapshot")
    index = {"schema": "campaign.installed-proof/1", "baseline": baseline, "sdk": sdk_identity(),
             "campaign": result, "summary": summary, "controls": controls, "snapshot": snapshot,
             "baseline_closure": baseline_closure, "full_artifact_closure": full_closure,
             "restart": {"before": before_crash, "reopened_equal": True, "completed_artifacts_stable": True,
                         "censored_once": True, "continued_rounds": 3, "replay_no_new_work": True,
                         "stale_rejected": stale_rejected, "terminated_supervisor": active["supervisor"]},
             "postcampaign_audit_cost": {"cpu_us": (time.process_time_ns()-audit_cpu)//1000,
                                        "wall_us": (time.monotonic_ns()-audit_wall)//1000},
             "limitations": ["development structural optimization, not inference timing or new task correctness",
                             "no L5 lab promotion, confirmation or meta-improver win",
                             "unknown censored CPU is not zero; admission charge is not measured CPU",
                             "single trusted local process; containment none",
                             "archived checkpoint is inspection-only; resume requires original independently pinned anchor"]}
    (work / "index.json").write_bytes(canonical.encode(index))
    (work / "commands.json").write_bytes(canonical.encode(transcript))
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for name in ("index.json", "commands.json", "baseline.json"):
            archive.write(work / name, name)
        for directory in ("final-snapshot", "campaign"):
            for path in (work / directory).rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(work).as_posix())
        archive.write(anchor, "checkpoint-inspection-only.sqlite3")
    return {"archive": str(output), "sha256": canonical.sha256_hex(output.read_bytes()),
            "baseline_parameters": baseline["report"]["stored_parameters"],
            "arm_parameters": {k: v["report"]["stored_parameters"] for k, v in summary.items()},
            "units": len(state["units"]), "charges": state["charges"], "sdk": index["sdk"]["version"],
            "original_main_unchanged": True, "continued_after_kill": True, "no_new_work_on_replay": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--baseline-archive", type=Path)
    parser.add_argument("--crash-child", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare(args.work, args.baseline_archive), sort_keys=True))
    elif args.crash_child:
        crash_child(args.work)
    elif args.output:
        print(json.dumps(record(args.work, args.output), sort_keys=True))
    else:
        parser.error("use --prepare, --crash-child or --output")

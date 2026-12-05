"""Installed CLI composition proof, with real process termination and a complete restore archive.

This is a protocol fixture, not another scientific replication or a hill-climb.
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def crash_child(root):
    from cognitive_core.broker.service import Lab
    with Lab.open(root) as lab:
        def pause(intent):
            print(json.dumps(intent), flush=True)
            sys.stdin.read(1)
        lab.promote("release", key="promote", after_git=pause)


def record(output):
    import cognitive_core
    from cognitive_core import canonical
    from cognitive_core.broker.cleanup import remove_tree

    location = Path(cognitive_core.__file__).resolve()
    if "site-packages" not in location.parts:
        raise RuntimeError("this proof requires a non-editable installed wheel")
    script = Path(sys.prefix) / ("Scripts" if os.name == "nt" else "bin") / ("cognitive-core.exe" if os.name == "nt" else "cognitive-core")
    transcript = []
    scratch = Path(tempfile.mkdtemp(prefix="cc-l4-"))
    lab, restored, snapshot = (scratch / n for n in ("lab", "restored", "snapshot"))
    store = lab / "store"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "COGNITIVE_CORE_STORE")}
    env["PYTHONIOENCODING"] = "utf-8"

    def call(*args, expect=0):
        command = [str(script), "--store", str(store), *map(str, args)]
        process = subprocess.run(command, cwd=scratch, env=env, capture_output=True, text=True, encoding="utf-8", timeout=180)
        transcript.append({"command": command, "returncode": process.returncode,
                           "stdout": process.stdout, "stderr": process.stderr})
        if process.returncode != expect:
            raise RuntimeError(f"{command}: expected {expect}, got {process.returncode}: {process.stderr}")
        return json.loads(process.stdout if expect == 0 else process.stderr)

    try:
        enrollment = call("lab", "init", lab, "--storage", "copy-allowed")["result"]
        package = call("core", "compile", "-k", "compile")["result"]
        package_file = scratch / "package.json"
        package_file.write_text(json.dumps(package), encoding="utf-8")
        candidate = call("lab", "candidate", "trial", "--package", "@" + str(package_file), "-k", "candidate")["result"]
        call("lab", "candidate", "sibling", "--package", "@" + str(package_file), "-k", "sibling")
        exported = call("lab", "export-tree", "trial", scratch / "worker")["result"]
        assert not (scratch / "worker" / ".git").exists()
        development = call("lab", "evaluate", "trial", "-k", "development")["result"]
        integration = call("lab", "prepare", "release", "trial", "-k", "prepare")["result"]
        call("lab", "authorize", "release", "--reason", "premature", "-k", "premature", expect=3)
        evidence = call("lab", "confirm", "release", "-k", "confirmation")["result"]
        call("lab", "confirm", "release", "-k", "second-look", expect=3)
        call("lab", "promote", "release", "-k", "unauthorized", expect=3)
        authorization = call("lab", "authorize", "release", "--reason",
                             "Explicit local engineering verification only", "-k", "authorize")["result"]
        child_command = [sys.executable, str(Path(__file__).resolve()), "--crash-child", str(lab)]
        process = subprocess.Popen(child_command, cwd=scratch, env=env, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
        lines = queue.Queue()
        reader = threading.Thread(target=lambda: lines.put(process.stdout.readline()), daemon=True)
        reader.start()
        try:
            raw = lines.get(timeout=90)
            if not raw:
                raise RuntimeError("promotion child failed before checkpoint: " + process.stderr.read())
            intent = json.loads(raw)
            pending = call("lab", "inspect")["result"]
            assert pending["pending"] == intent["promotion_id"]
            assert pending["git_refs"][intent["receipt_ref"]] == intent["commit"]
            assert pending["completed_promotions"] == 0
            process.terminate()  # This exact owned process, while blocked AFTER update-ref and BEFORE completion.
            stdout, stderr = process.communicate(timeout=15)
            reader.join(5)
            assert process.returncode != 0
            transcript.append({"command": child_command, "pid": process.pid, "returncode": process.returncode,
                               "stdout": raw + stdout, "stderr": stderr,
                               "termination": "owned PID after confirmed successful Git transaction; not an exception"})
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=15)
        recovered = call("lab", "reconcile", intent["promotion_id"])["result"]
        assert recovered["state"] == "completed"
        assert call("lab", "reconcile", intent["promotion_id"])["result"] == recovered
        assert call("lab", "inspect")["result"]["completed_promotions"] == 1
        call("lab", "prepare", "stale", "sibling", "-k", "stale", expect=3)
        call("lab", "activate", intent["promotion_id"], "-k", "activate")
        events = [{"operation": op, "source": x, "target": y} for op, x, y in
                  (("add", 0, 1), ("add", 1, 2), ("query", 0, 2), ("remove", 1, 2), ("query", 0, 2))]
        before = call("lab", "execute", "--events", json.dumps(events))["result"]
        assert before["outputs"] == [[1, 0, 0], [1, 0, 0], [1, 1, 1], [1, 0, 0], [1, 1, 0]]
        saved = call("lab", "backup", snapshot)["result"]
        removal = call("lab", "remove", lab, "--repo-id", enrollment["repo"]["repo_id"])["result"]
        assert removal["removed"] and not lab.exists()
        call("lab", "restore", snapshot, restored)
        store = restored / "store"
        after = call("lab", "execute", "--events", json.dumps(events))["result"]
        assert after == before
        call("store", "verify")
        call("graph", "verify")
        call("lab", "revoke", "--ref", "@" + str(package_file), "--reason", "post-restore adversarial revocation", "-k", "revoke")
        call("lab", "execute", "--events", json.dumps(events), expect=3)
        call("lab", "rollback", intent["promotion_id"], "fallback", "--reason", "affected fallback", "-k", "fallback", expect=3)
        index = {"schema": "lab.composition-proof/1", "module": str(location), "package": package, "candidate": candidate,
                 "development": development, "integration": integration, "evidence": evidence,
                 "authorization": authorization, "promotion": recovered, "export": exported,
                 "snapshot": saved, "original_removed": removal, "events": events, "before": before, "after": after,
                 "crash": {"pid": process.pid, "returncode": process.returncode, "pending_after_git": pending},
                 "scope": "one declared engineering verification; protocol fixture, not independent replication or hill-climb"}
        output.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(output, "w", ZIP_DEFLATED) as archive:
            archive.writestr("index.json", canonical.encode(index))
            archive.writestr("commands.json", canonical.encode(transcript))
            for path in snapshot.rglob("*"):
                if path.is_file():
                    archive.write(path, "snapshot/" + path.relative_to(snapshot).as_posix())
        return {"ok": True, "archive": str(output), "archive_sha256": canonical.sha256_hex(output.read_bytes()),
                "package": package, "evidence": evidence, "integration": integration["commit"],
                "output_sha256": before["output_sha256"], "commands": len(transcript),
                "terminated_owned_process": process.pid, "original_removed": True}
    finally:
        remove_tree(scratch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--crash-child", type=Path)
    args = parser.parse_args()
    if args.crash_child:
        crash_child(args.crash_child)
    elif args.output:
        print(json.dumps(record(args.output), sort_keys=True))
    else:
        parser.error("--output or --crash-child is required")

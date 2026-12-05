import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from cognitive_core import canonical
from cognitive_core.compiled.certificate import certify
from cognitive_core.compiled.compiler import compile_ir
from cognitive_core.compiled.runtime import Episode


def test_archived_composition_binds_real_saved_bytes_and_restore_commands():
    path = Path(__file__).resolve().parents[1] / "evidence" / "l4-installed-run.zip"
    with ZipFile(path) as archive:
        index = json.loads(archive.read("index.json"))
        commands = json.loads(archive.read("commands.json"))
        snapshot = json.loads(archive.read("snapshot/snapshot.json"))
        for name, record in snapshot["files"].items():
            data = archive.read("snapshot/" + name)
            assert len(data) == record["length"] and hashlib.sha256(data).hexdigest() == record["sha256"]

        def artifact(ref):
            digest = ref["digest"]
            data = archive.read("snapshot/lab/store/artifacts/objects/sha256/" + digest[:2] + "/" + digest[2:])
            assert len(data) == ref["length"] and hashlib.sha256(data).hexdigest() == digest
            return data

        package = json.loads(artifact(index["package"]))
        ir = json.loads(artifact(package["ir"]))
        weights = artifact(package["weights"])
        assert compile_ir(ir, json.loads(artifact(package["config"]))) == weights
        assert certify(ir, weights) == json.loads(artifact(package["certificate"]))
        for engine in ("scalar", "vector"):
            episode = Episode(ir, weights, engine)
            assert [list(episode.step(event)) for event in index["events"]] == index["after"]["outputs"]
        evidence = json.loads(artifact(index["evidence"]))
        receipt = json.loads(artifact(evidence["receipt"]))
        assert receipt["pass"] and receipt["partition"] == "confirmation" and receipt["mode"] == "trusted-runner"
        assert receipt["bindings"]["package"] == index["package"]
        assert evidence["integration"] == index["integration"]
        assert evidence["candidate"] == index["candidate"]
        assert index["before"] == index["after"]
        assert canonical.digest(index["after"]["outputs"]) == index["after"]["output_sha256"]
        assert index["original_removed"]["removed"]
        assert index["crash"]["pending_after_git"]["completed_promotions"] == 0
        assert index["crash"]["returncode"] != 0
        assert any("compile" in row["command"] and row["returncode"] == 0 for row in commands)
        assert any("restore" in row["command"] and row["returncode"] == 0 for row in commands)
        assert any("second-look" in row["command"] and row["returncode"] == 3 for row in commands)

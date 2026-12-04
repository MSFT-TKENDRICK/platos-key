import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from cognitive_core.compiled.certificate import certify
from cognitive_core.compiled.compiler import compile_ir
from cognitive_core.compiled.runtime import Episode


def test_archived_development_measurement_refers_to_executable_saved_bytes():
    path = Path(__file__).resolve().parents[1] / "evidence" / "l3-compiled-run.zip"
    with ZipFile(path) as evidence:
        index = json.loads(evidence.read("index.json"))

        def artifact(ref):
            data = evidence.read("objects/" + ref["digest"])
            assert len(data) == ref["length"] and hashlib.sha256(data).hexdigest() == ref["digest"]
            return data

        pkg = json.loads(artifact(index["package"]))
        ir = json.loads(artifact(pkg["ir"]))
        weights = artifact(pkg["weights"])
        assert certify(ir, weights) == json.loads(artifact(pkg["certificate"]))
        assert weights == compile_ir(ir, json.loads(artifact(pkg["config"])))
        for mode in ("scalar", "vector"):
            episode = Episode(ir, weights, mode)
            assert [list(episode.step(e)) for e in index["events"]] == index["outputs"]
            assert [list(Episode(ir, weights, mode).step(index["events"][-1]))] == index["fresh_process_last_query"]
        report = json.loads(artifact(index["receipt"]))
        assert report["pass"] and report["counts"] == {"correct": 416} and report["partition"] == "development"
        assert report["bindings"]["package"] == index["package"]
        compile_rel, = index["compile"]
        evaluate, = index["evaluate"]
        package, = [i["entity_id"] for i in evaluate["incidences"] if i["role"] == "package"]
        assert package in [i["entity_id"] for i in compile_rel["incidences"] if i["direction"] == "out"]
        events = [json.loads(row) for row in evidence.read("ledger.jsonl").splitlines()]
        for rel in (compile_rel, evaluate):
            assert sum(e["payload"].get("relation_id") == rel["relation_id"] for e in events) == 1

"""Export an actual development-only run from a dedicated initialized store; never access confirmation."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from cognitive_core import canonical
from cognitive_core.artifacts import ArtifactRef
from cognitive_core.compiled.certificate import certify
from cognitive_core.compiled.compiler import compile_ir
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.store import ExperimentStore


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("store", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()

    def cli(*command):
        output = subprocess.check_output([sys.executable, "-m", "cognitive_core", "--store", str(args.store), *command])
        return json.loads(output)["result"]

    with ExperimentStore.open(args.store) as s:
        if s.ledger.head().seq:
            raise SystemExit("use a dedicated empty initialized store; will not export unrelated ledger records")
    pkg = cli("core", "compile", "-k", "known-program")
    ref = json.dumps(pkg)
    events = [{"operation": op, "source": i, "target": j}
              for op, i, j in (("add", 0, 1), ("add", 1, 2), ("query", 0, 2))]
    trace = cli("core", "stream", "--package", ref, "--events", json.dumps(events))
    reset = cli("core", "stream", "--package", ref, "--events", json.dumps(events[-1:]))
    if trace != [[1, 0, 0], [1, 0, 0], [1, 1, 1]] or reset != [[1, 1, 0]]:
        raise RuntimeError("restart/reset mismatch")
    run = cli("core", "evaluate", "development", "--package", ref, "-k", "known-development")
    if not run["pass"] or run["correct"] != 416 or run["total"] != 416:
        raise RuntimeError("compiled nominee failed the fixed development gate")
    cli("store", "verify")
    with ExperimentStore.open(args.store) as s, ZipFile(args.archive, "x", ZIP_DEFLATED) as z:
        def write(name, obj):
            z.writestr(name, canonical.encode(obj))

        model = s.artifacts.read_json(ArtifactRef.from_dict(pkg))
        idx = {"scope": "development only; not a promotion or hill-climb", "package": pkg, "receipt": run["receipt"],
               "runtime_source_bundle_bytes": model["runner"]["length"],
               "compile": s.graph.find_relations("Derive"), "evaluate": s.graph.find_relations("Evaluate"),
               "epoch": model["epoch_sha256"], "store": s.manifest["store_id"],
               "events": events, "outputs": trace, "fresh_process_last_query": reset,
               "sweep": [dict(capacity=n, **certify(ir, compile_ir(ir, CONFIG)))
                         for n in range(2, 9) for ir in [binding_ir(n)]]}
        write("index.json", idx)
        z.writestr("ledger.jsonl", b"".join(canonical.encode(e.to_dict()) + b"\n" for e in s.ledger.events()))
        # A read-only evidence export, not a mutable copy of a store or an allocation of another look.
        for digest in s.artifacts.digests():
            path = s.artifacts.path_for(digest)
            blob = s.artifacts.read(ArtifactRef(digest, path.stat().st_size, "application/octet-stream"))
            z.writestr("objects/" + digest, blob)
    print(json.dumps({"archive": str(args.archive), "pkg": pkg["digest"], "receipt": run["receipt"]["digest"],
                      "weights": model["weights"]["digest"], "runner_bytes": idx["runtime_source_bundle_bytes"],
                      "correct": run["correct"], "reset": reset}, sort_keys=True))


if __name__ == "__main__":
    main()

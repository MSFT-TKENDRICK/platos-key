"""Trusted stage driver. Mutable proposals are IR data, never Python callbacks."""

import os
import faulthandler
import random
import sys
import threading
import time
import traceback
from pathlib import Path

from .. import canonical


def _tuples(value):
    return tuple(_tuples(x) for x in value) if type(value) is list else value


def _lists(value):
    return [_lists(x) for x in value] if type(value) is tuple else value


def execute(request):
    kind = request["kind"]
    if kind == "cpu-control":
        until = time.process_time() + request["duration_ms"]/1000
        value = 0
        while time.process_time() < until:
            value = (value*17 + 11) % 65521
        return {"positive": value, "scope": "CPU-burning child process"}
    if kind == "timeout-control":
        time.sleep(60)
        return {"unexpected": "watchdog did not stop sleeping process"}
    from ..artifacts import ArtifactRef
    from ..compiled.package import build, measure, _verify
    from ..compiled.schema import CONFIG
    from ..equiv import compare
    from ..levers.worker import Factors
    from ..search import proposals, greedy_baseline, estimate
    from ..store import ExperimentStore

    with ExperimentStore.open(request["store"]) as store:
        a = store.artifacts

        def read(reference):
            return a.read(ArtifactRef.from_dict(reference))

        def put(document, schema):
            return a.put_json(document, schema=schema).to_dict()

        if kind == "retrieve":
            parent = canonical.decode_canonical(read(request["parent"]))
            for item in request["archive"]:
                a.verify(ArtifactRef.from_dict(item))
            return {"parent": request["parent"], "retrieval": put({
                "parent": request["parent"], "archive": request["archive"], "round": request["round"],
                "rng_state": request["rng_state"]}, "campaign.retrieval/1"), "estimated": estimate(parent)}
        if kind == "propose":
            parent = canonical.decode_canonical(read(request["parent"]))
            rng = random.Random()
            rng.setstate(_tuples(request["rng_state"]))
            if request["static"]:
                candidate, origins = greedy_baseline(parent)
                choices, consumption = [{"ir": candidate, "origin": origins}], None
            else:
                snapshot = ArtifactRef.from_dict(request["snapshot"])
                factors = Factors(a.read(snapshot), snapshot.digest)
                choices = proposals(parent, factors)
                consumption = factors.receipt()
            rng.shuffle(choices)
            results = [{"ir": put(p["ir"], "numeric.coreir/1"), "origin": p["origin"],
                        "estimated": estimate(p["ir"])} for p in choices]
            return {"proposals": results, "consumption": consumption, "rng_state": _lists(rng.getstate()),
                    "reference_queries": sum(o.get("reference_queries", 0) for p in choices for o in p["origin"])}
        if kind == "proof":
            result = compare(read(request["reference"]), read(request["candidate"]))
            return {"proof": put(result, "campaign.equivalence/1"), "equivalent": result["equivalent"],
                    "coverage": {k: v for k, v in result["coverage"].items() if k != "by_token"},
                    "counterexample": result["counterexample"]}
        if kind == "compile":
            package = build(store, canonical.decode_canonical(read(request["candidate"])), CONFIG,
                            key=request["occurrence"], regime="supplied-coreir")
            document, ir, _ = _verify(store, package)
            report = a.read_json(ArtifactRef.from_dict(document["certificate"]))
            return {"package": package.to_dict(), "report": report, "ir_stages": len(ir["stages"])}
        if kind == "evaluate":
            receipt = measure(store, ArtifactRef.from_dict(request["package"]),
                              partition="development", key=request["occurrence"])
            result = a.read_json(receipt)
            return {"receipt": receipt.to_dict(), "pass": result["pass"], "counts": result["counts"],
                    "total": result["total"],
                    "timing_scope": "whole frozen package.measure; not inference speed"}
        if kind == "cache":
            for ref in request["refs"]:
                a.verify(ArtifactRef.from_dict(ref))
            return {"cache_hit": request["candidate"], "source": request["source"], "refs": request["refs"]}
        if kind == "select":
            winner = request["incumbent"]
            for candidate in request["eligible"]:
                report = candidate["report"]
                objective = [report["stored_parameters"], report["affine_rows"], report["edge_weights"]]
                if (report["layers"] <= request["max_layers"] and candidate["ir_stages"] <= request["max_stages"]
                        and objective < winner["objective"]):
                    winner = {"ir": candidate["ir"], "package": candidate["package"], "objective": objective,
                              "candidate": candidate["id"]}
            return {"selected": winner, "improved": winner["objective"] < request["incumbent"]["objective"],
                    "eligible": [c["id"] for c in request["eligible"]]}
        raise ValueError("unsupported supervised stage " + kind)


def main():
    request_path, result_path = map(Path, sys.argv[1:])
    request = canonical.decode_canonical(request_path.read_bytes())
    faulthandler.dump_traceback_later(10, repeat=False)
    if request["kind"] not in ("cpu-control", "timeout-control"):
        # Windows NumPy DLL initialization can acquire CRT stdio locks. Do it before
        # the EOF watcher blocks on stdin; the external supervisor still meters startup.
        import numpy
    ack = threading.Event()

    def parent_pipe():
        if not sys.stdin.buffer.read(1):
            os._exit(91)  # The owning watchdog disappeared; stop this exact worker, never siblings.
        ack.set()

    threading.Thread(target=parent_pipe, daemon=True).start()
    ready = request_path.with_suffix(".ready.json")
    staged_ready = ready.with_suffix(".tmp")
    staged_ready.write_bytes(canonical.encode({"pid": os.getpid()}))
    staged_ready.replace(ready)
    try:
        result = {"ok": True, "output": execute(request)}
        if any(n == "openfeature" or n.startswith("openfeature.") for n in sys.modules):
            raise RuntimeError("worker illegally imported live OpenFeature SDK")
    except Exception as exc:
        result = {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc),
                                         "traceback": traceback.format_exc()}}
    faulthandler.cancel_dump_traceback_later()
    temporary = result_path.with_suffix(".tmp")
    temporary.write_bytes(canonical.encode(result))
    temporary.replace(result_path)
    ack.wait()


if __name__ == "__main__":
    main()

"""Fail-closed installed proof execution and inert, source-bound evidence receipts."""

import copy
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
from importlib.resources import files
import zipfile

import numpy as np
from numpy._core import _multiarray_umath
import psutil

from .. import canonical
from ..compiled.runtime import Episode
from ..errors import InvalidPayload
from .bounds import examples
from .subject import FormalFailure, PINS, emit_core, load_subject

SCHEMA = "formal.receipt/1"
PROOF_COUNTS = {"foundation": 20, "core": 3, "relation": 35}
NEGATIVES = {
    "gates": ("relu(1 - relu(1 - sum)) ==", "relu(sum) =="),
    "collision": ("decode(encode(x)) != x ||", "decode(encode(x)) != x &&"),
    "horizon": ("ensures power(d, t) * e[t as int] <= envelope(p, d, delta, e[0], t),",
                "ensures power(d, t) * e[t as int] <= envelope(p, d, delta, e[0], t) - 1,"),
    "margin": ("winner - rival > 2 * beta", "winner - rival >= 2 * beta"),
    "dual": ("(-p * h1) * (-q * v1) + (p * h0) * (q * v0)",
             "(-p * h1) * (-p * v1) + (p * h0) * (p * v0)"),
}
FAILURE_SITES = {
    "bad_gates": "relu(sum) == if sum > 0",
    "bad_collision": "decode(encode(x)) != x &&",
    "bad_horizon": "envelope(p, d, delta, e[0], t) - 1",
    "bad_margin": "ensures actual_winner > actual_rival",
    "bad_dual": "(-p * h1) * (-p * v1)",
    "bad_feedback": "assert(core(s, op, x, y).0 =~= reference(s, op, x, y).0)",
    "bad_relation": "assert(after =~= selected.insert((e.1, e.0)))",
}
EXPECTED_COUNTS = {**PROOF_COUNTS, **{"bad_" + name: 20 for name in NEGATIVES},
                   "bad_feedback": 3, "bad_relation": 35}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def closure():
    result = {}

    def walk(folder, prefix=""):
        for item in sorted(folder.iterdir(), key=lambda x: x.name):
            if item.is_dir() and item.name != "__pycache__":
                walk(item, prefix + item.name + "/")
            elif item.name.endswith((".py", ".rs", ".json")) or item.name.startswith("subject."):
                data = item.read_bytes()
                if item.name.endswith((".py", ".rs", ".json")):
                    data = data.replace(b"\r\n", b"\n")
                result[prefix + item.name] = data

    walk(files("cognitive_core"))
    return result


def check_tool(verus, archive):
    """Hash-check the release ZIP AND every installed verifier/vstd/Z3 member."""
    pin = json.loads(files(__package__).joinpath("toolchain.json").read_text())
    archive, verus = Path(archive).resolve(), Path(verus).resolve()
    if not archive.is_file() or not verus.is_file():
        raise FormalFailure("missing pinned Verus executable or release archive")
    archive_digest = digest(archive.read_bytes())
    matching = [key for key, value in pin["assets"].items() if value["sha256"] == archive_digest]
    if len(matching) != 1:
        raise FormalFailure("Verus archive digest is not pinned")
    expected = {}
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            parts = member.filename.split("/")
            if parts[0] != "verus-" + matching[0] or any(p in ("", ".", "..") for p in parts):
                raise FormalFailure("unexpected Verus archive layout")
            target = verus.parent.joinpath(*parts[1:])
            value = digest(z.read(member))
            if not target.is_file() or digest(target.read_bytes()) != value:
                raise FormalFailure("installed Verus member differs from pinned archive: " + member.filename)
            expected["/".join(parts[1:])] = value
    if verus.name not in expected or len(expected) < 5:
        raise FormalFailure("executable is not a release member")
    return {"version": pin["verus"], "rust": pin["rust"], "archive_sha256": archive_digest,
            "platform": matching[0], "members": expected}


def invoke(command, *, cwd, timeout):
    """One worker; kill this worker's descendants on timeout, never unrelated processes."""
    proc = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace")
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            children = psutil.Process(proc.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        proc.kill()
        stdout, stderr = proc.communicate()
    return {"command": list(command), "cwd": str(cwd), "exit_code": proc.returncode,
            "timed_out": timed_out, "stdout": stdout, "stderr": stderr}


def result(record, *, positive, expected_count=None, failure_site=None):
    if record["timed_out"]:
        raise FormalFailure("checker timeout; result UNKNOWN")
    try:
        doc = json.loads(record["stdout"])
        report = doc["verification-results"]
        version = doc["verus"]["version"]
        well_formed = (
            type(report["verified"]) is int and type(report["errors"]) is int
            and report["is-verifying-entire-crate"] is True
            and report["encountered-vir-error"] is False
            and type(report["success"]) is bool
            and type(report["encountered-error"]) is bool
            and version == "0.2026.11.29.f823b28"
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise FormalFailure("malformed or unsupported checker result; UNKNOWN") from exc
    if not well_formed:
        raise FormalFailure("unsupported checker result; UNKNOWN")
    if positive:
        if (record["exit_code"] != 0 or not report["success"] or report["encountered-error"]
                or report["errors"] != 0 or report["verified"] != expected_count):
            raise FormalFailure("positive obligation not fully verified; UNKNOWN")
    elif (record["exit_code"] == 0 or report["success"] or report["errors"] != 1
          or expected_count is None or report["verified"] != expected_count - 1
          or failure_site is None or failure_site not in record["stderr"]
          or not re.search(r"assertion failed|postcondition not satisfied", record["stderr"])):
        raise FormalFailure("negative control was not rejected for a proof obligation; UNKNOWN")
    return report


def _binary_snapshot(state):
    if any(value not in (0, 1) for value in state):
        raise FormalFailure("nonbinary runtime state")
    return [int(value) for value in state]


def runtime_bridge(subject):
    """Engineering examples; intentionally never labeled a universal IEEE proof."""
    events = [("add", 0, 1), ("add", 1, 2), ("query", 0, 2), ("remove", 1, 2),
              ("query", 0, 2), ("other", 0, 1), ("add", 9, 2), ("query", 0, 2)]
    expected = [(1, 0, 0), (1, 0, 0), (1, 1, 1), (1, 0, 0),
                (1, 1, 0), (0, 0, 0), (0, 0, 0), (1, 1, 0)]
    records = {}
    for mode in ("scalar", "vector"):
        core = Episode(subject.ir, subject.weights, mode)
        outputs = [core.step(event) for event in events]
        if outputs != expected:
            raise FormalFailure("runtime witness disagreement")
        state = core.state
        for malformed in (("add", True, 1), ("add", 0), {"extra": 1}):
            try:
                core.step(malformed)
            except InvalidPayload:
                if core.state != state:
                    raise FormalFailure("malformed event changed state")
            else:
                raise FormalFailure("malformed event unexpectedly accepted")
        resets = []
        for _ in range(2):
            fresh = Episode(subject.ir, subject.weights, mode)
            if any(fresh.state) or fresh.step(("query", 0, 2)) != (1, 1, 0):
                raise FormalFailure("fresh episode reset witness failed")
            resets.append(_binary_snapshot(fresh.state))
        records[mode] = {"events": events, "outputs": outputs, "final_state": _binary_snapshot(state),
                         "malformed_preserved_state": 3, "fresh_resets": resets}
    # Cancellation without an absolute-sum bound is insufficient for arbitrary reduction order.
    bad_terms = np.asarray([2**24, 1, -(2**24), -1], dtype=np.float32)
    sequential = np.float32(0)
    for term in bad_terms:
        sequential = np.float32(sequential + term)
    if sequential != -1 or sum(int(v) for v in bad_terms) != 0:
        raise FormalFailure("binary32 bad-order counterexample changed")
    return {"status": "EMPIRICAL", "records": records, "binary32_bad_order": {
        "terms": [2**24, 1, -(2**24), -1], "integer_sum": 0, "sequential_binary32_sum": -1},
        "python": platform.python_version(), "numpy": np.__version__,
        "psutil": psutil.__version__,
        "python_executable_sha256": digest(Path(sys.executable).read_bytes()),
        "numpy_core_sha256": digest(Path(_multiarray_umath.__file__).read_bytes()),
        "numeric": "vector float32; scalar Python binary64 stored in array('f'); binary integer range only"}


def check(verus, archive, output, *, timeout=90):
    if type(timeout) is not int or not 1 <= timeout <= 300:
        raise FormalFailure("timeout must be 1..300 seconds per sequential obligation")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    records = []
    try:
        tool = check_tool(verus, archive)
        subject = load_subject()
        source = closure()
        for name, data in source.items():
            target = output / "sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        foundation = source["formal/foundation.rs"].decode()
        generated = emit_core(subject.ir)
        relation = source["formal/relation.rs"].decode()
        obligations = {"foundation": foundation, "core": generated, "relation": relation}
        for name, (before, after) in NEGATIVES.items():
            if foundation.count(before) != 1:
                raise FormalFailure("negative control no longer targets exactly one expression: " + name)
            obligations["bad_" + name] = foundation.replace(before, after)
        corrupt = copy.deepcopy(subject.ir)
        corrupt["next"][0], corrupt["next"][1] = corrupt["next"][1], corrupt["next"][0]
        obligations["bad_feedback"] = emit_core(corrupt)
        before = "let clear = updates(grid(v, v).remove(e), false);"
        if relation.count(before) != 1:
            raise FormalFailure("relation negative no longer targets the common suffix")
        obligations["bad_relation"] = relation.replace(before, "let clear = updates(grid(v, v), false);")
        for name, text in obligations.items():
            if re.search(r"\b(assume|admit|axiom|external_body|external_fn_specification)\b", text):
                raise FormalFailure("untrusted proof escape in " + name)
            path = output / (name + ".rs")
            path.write_text(text, encoding="utf-8")
            command = [str(Path(verus).resolve()), path.name, "--num-threads", "1",
                       "--rlimit", "10", "--output-json"]
            record = invoke(command, cwd=output, timeout=timeout)
            _json(output / (name + ".log.json"), record)
            summary = result(record, positive=name in PROOF_COUNTS,
                             expected_count=EXPECTED_COUNTS[name],
                             failure_site=FAILURE_SITES.get(name))
            records.append({"name": name, "sha256": digest(path.read_bytes()),
                            "result": summary, "log": name + ".log.json"})
        _json(output / "examples.json", examples())
        _json(output / "runtime.json", runtime_bridge(subject))
        registry = json.loads(source["formal/registry.json"])
        _json(output / "claims.json", registry)
        artifacts = {str(p.relative_to(output)).replace("\\", "/"): digest(p.read_bytes())
                     for p in output.rglob("*") if p.is_file()}
        receipt = {"schema": SCHEMA, "engineering": "CHECKED", "scientific": "NOT_RUN",
                   "authority": "inspection-only; not live proof, promotion, budget or confirmation authority",
                   "tool": tool, "subject": PINS, "certificate": subject.report,
                   "source_closure": {name: digest(data) for name, data in source.items()},
                   "obligations": records, "artifacts": artifacts,
                   "assumptions_sha256": digest(source["formal/registry.json"])}
        _json(output / "receipt.json", receipt)
        (output / "receipt.sha256").write_text(digest((output / "receipt.json").read_bytes()) + "\n")
        return receipt
    except (OSError, ValueError, TypeError) as exc:
        _json(output / "failure.json", {"schema": SCHEMA, "status": "UNKNOWN", "error": str(exc),
                                       "completed_obligations": records})
        raise


def inspect_receipt(folder):
    """Detect accidental corruption/drift. Hashes are not authentication or a fresh proof run."""
    root = Path(folder).resolve()
    try:
        data = (root / "receipt.json").read_bytes()
        if digest(data) != (root / "receipt.sha256").read_text().strip():
            raise FormalFailure("receipt digest mismatch")
        doc = json.loads(data)
        if (doc["schema"] != SCHEMA or doc["engineering"] != "CHECKED" or doc["subject"] != PINS
                or doc["source_closure"] != {k: digest(v) for k, v in closure().items()}):
            raise FormalFailure("stale or misbound receipt/source closure")
        expected_names = list(EXPECTED_COUNTS)
        if [item["name"] for item in doc["obligations"]] != expected_names:
            raise FormalFailure("missing mandatory proof gates")
        required = {"examples.json", "runtime.json", "claims.json"}
        required.update("sources/" + name for name in doc["source_closure"])
        required.update(name + suffix for name in expected_names for suffix in (".rs", ".log.json"))
        if set(doc["artifacts"]) != required:
            raise FormalFailure("incomplete artifact manifest")
        for name, expected in doc["artifacts"].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or digest(path.read_bytes()) != expected:
                raise FormalFailure("tampered or missing receipt artifact: " + name)
        for item in doc["obligations"]:
            name = item["name"]
            if (item["log"] != name + ".log.json"
                    or item["sha256"] != doc["artifacts"][name + ".rs"]):
                raise FormalFailure("misbound proof log or source")
            result(json.loads((root / item["log"]).read_text()), positive=name in PROOF_COUNTS,
                   expected_count=EXPECTED_COUNTS[name],
                   failure_site=FAILURE_SITES.get(name))
        if doc["assumptions_sha256"] != doc["source_closure"]["formal/registry.json"]:
            raise FormalFailure("assumption binding mismatch")
        for name, expected in doc["source_closure"].items():
            if doc["artifacts"]["sources/" + name] != expected:
                raise FormalFailure("source artifact differs from installed closure")
        if json.loads((root / "claims.json").read_text()) != json.loads(
                files(__package__).joinpath("registry.json").read_text()):
            raise FormalFailure("claim or assumption drift")
        return {"status": "ARCHIVED_ONLY", "live_authority": False, "receipt_sha256": digest(data)}
    except (KeyError, TypeError, OSError, ValueError) as exc:
        raise FormalFailure(f"receipt inspection failed: {exc}") from exc

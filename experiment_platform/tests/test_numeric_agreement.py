"""Black-box transition coverage: state is reached and restored only via real events."""

import itertools
import struct
import subprocess
import sys

import pytest

from cognitive_core import canonical
from cognitive_core.binding.datasets import AUDIT_SEEDS, contract, sequence
from cognitive_core.binding.oracles import MatrixWalk
from cognitive_core.compiled.certificate import certify
from cognitive_core.compiled.compiler import compile_ir
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.runtime import Episode
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.errors import InvalidPayload


def engines(n):
    ir = binding_ir(n)
    weights = compile_ir(ir, CONFIG)
    return [Episode(ir, weights, mode) for mode in ("vector", "scalar")]


@pytest.mark.parametrize("n", (1, 2, 3))
def test_every_reachable_state_and_event_class(n):
    machines = engines(n)
    oracle = MatrixWalk(n)

    def step(item):
        prediction = oracle.step(item)
        post = tuple(bit for row in oracle.matrix for bit in row)
        for machine in machines:
            assert machine.step(item) == prediction
            assert machine.state == post

    previous = valid = invalid = 0
    for counter in range(1 << (n*n)):
        mask = counter ^ (counter >> 1)
        if counter:
            change = previous ^ mask
            step(("add" if mask & change else "remove", *divmod(change.bit_length()-1, n)))
        previous = mask
        for op, i, j in itertools.product(("add", "remove", "query", "unknown"), range(-1, n+1), range(-1, n+1)):
            inside = 0 <= i < n and 0 <= j < n
            present = inside and bool(mask & (1 << (n*i+j)))
            step((op, i, j))
            if inside and (op == "remove" and present or op == "add" and not present):
                step(("remove" if op == "add" else "add", i, j))
            accepted = inside and op != "unknown"
            valid += accepted
            invalid += not accepted
    assert (valid, invalid) == {1: (6, 66), 2: (192, 832), 3: (13824, 37376)}[n]


def test_golden_vectors_at_declared_capacity():
    for case in contract()["golden_scenarios"]:
        for machine in engines(case["capacity"]):
            assert [list(machine.step(e)) for e in case["events"]] == case["expected"]


@pytest.mark.parametrize("seed", AUDIT_SEEDS)
def test_long_deployed_streams_and_metamorphic_renaming(seed):
    a, b = engines(8)
    renamed = engines(8)[0]
    oracle = MatrixWalk(8)

    def rename(i):
        return (3*i + seed) % 8 if 0 <= i < 8 else i

    for op, x, y in sequence(seed, 2048):
        event = op, x, y
        assert a.step(event) == b.step(event) == renamed.step((op, rename(x), rename(y))) == oracle.step(event)
        post = tuple(bit for row in oracle.matrix for bit in row)
        assert a.state == b.state == post
        permuted = renamed.state
        assert tuple(permuted[8*rename(i)+rename(j)] for i,j in itertools.product(range(8), repeat=2)) == post


def test_saved_gadget_corruptions_detected_independently():
    ir = binding_ir(3)
    data = compile_ir(ir, CONFIG)
    end = 9 + struct.unpack_from("<I", data, 5)[0]
    header = canonical.decode(data[9:end])
    m, k = header["layers"][0]
    # First row is NOR(unknown-op, unknown-source, unknown-target).
    for offset, fmt, value in ((end+4*m, "I", 0), (end+4*(m+k), "f", 1.0), (end+4*(m+2*k), "f", 2.0)):
        mutant = bytearray(data)
        struct.pack_into("<"+fmt, mutant, offset, value)
        with pytest.raises(InvalidPayload, match="wiring|coefficients"):
            certify(ir, bytes(mutant))
    for field in ("next", "outputs"):
        h = {**header, field: list(reversed(header[field]))}
        encoded = canonical.encode(h)
        with pytest.raises(InvalidPayload, match=field):
            certify(ir, data[:5] + struct.pack("<I", len(encoded)) + encoded + data[end:])


def test_actual_footprint_scales_by_construction():
    for n in range(2, 9):
        ir = binding_ir(n)
        report = certify(ir, compile_ir(ir, CONFIG))
        assert report["layers"] == 9
        assert report["affine_rows"] == 9*n*n + 5*n + 7
        assert report["edge_weights"] == 18*n*n + 5*n + 10
        params = 27*n*n + 10*n + 17
        assert report["nonzero_parameters"] == report["stored_parameters"] == params
        assert report["state_bits"] == n*n
        assert report["parameter_bytes"] == report["sparse_index_bytes"] == 4*params
        assert 8*params < report["tensor_bytes"] < 8*params + 1024
        assert report["max_abs_partial_sum_bound"] <= max(n+1, 4)


def test_unsaturated_sum_is_not_certified_as_boolean_or():
    ir = {"schema": "boolean-stream/1", "fields": [{"name": "a", "type": "int", "labels": [1]}],
          "state_bits": 1, "stages": [[["ANY", [0, 0]]]], "outputs": [3], "next": [3]}
    data = bytearray(compile_ir(ir, CONFIG))
    start = 9 + struct.unpack_from("<I", data, 5)[0]
    # Replace NONE(NONE(x,x)) by COPY(ReLU(x+x)): it returns 2 on a present token.
    struct.pack_into("<3f", data, start + 12, 1, 1, 0)
    struct.pack_into("<2f", data, start + 32, 1, 0)
    with pytest.raises(InvalidPayload, match="coefficients"):
        certify(ir, bytes(data))


def test_standalone_runner_without_candidate_generator_compiler_or_task_solver(tmp_path):
    ir = binding_ir(8)
    (tmp_path / "weights").write_bytes(compile_ir(ir, CONFIG))
    (tmp_path / "ir").write_bytes(canonical.encode(ir))
    code = """
import sys
class Block:
    def find_spec(self, name, *args):
        if name.startswith(('cognitive_core.binding', 'cognitive_core.compiled.ir', 'cognitive_core.compiled.compiler')):
            raise RuntimeError('forbidden runtime dependency: ' + name)
sys.meta_path.insert(0, Block())
from cognitive_core.compiled.stream import main
raise SystemExit(main(['--ir','ir','--weights','weights']))
"""
    events = ['{"operation":"add","source":2,"target":3}', '{"operation":"add","source":1,"target":2}',
              '{"operation":"query","source":1,"target":3}']
    cmd = [sys.executable, "-c", code]
    for rows, expected in ((events, ["[1,0,0]", "[1,0,0]", "[1,1,1]"]), (events[-1:], ["[1,1,0]"])):
        out = subprocess.run(cmd, input="\n".join(rows), cwd=tmp_path, check=True, capture_output=True, text=True)
        assert out.stdout.splitlines() == expected
    bad = subprocess.run(cmd, input='["add",0,1]', cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode != 0 and not bad.stdout and "named record" in bad.stderr

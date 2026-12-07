import copy

import pytest

from cognitive_core.compiled.ir import binding_ir
from cognitive_core.threshold.checker import Rejected, certify
from cognitive_core.threshold.tape import emit


def one_entity():
    return {
        "schema": "signed-relu/1", "domain": "binary-state/framed-one-hot/1",
        "fields": binding_ir(1)["fields"], "state_bits": 1,
        "stages": [
            [[1, [[3, -1], [5, -1], [7, -1]]],
             [0, [[2, 1], [5, -1], [7, -1]]],
             [-2, [[0, 1], [4, 1], [6, 1], [8, -1]]],
             [-3, [[1, 1], [4, 1], [6, 1], [8, 1]]]],
            [[0, [[8, 1], [11, 1], [12, -1]]], [-1, [[10, 1], [8, 1]]]]],
        "next": [13], "outputs": [9, 10, 14],
    }


def test_complete_saved_image():
    ir = one_entity()
    cert = certify(ir, emit(ir), root=binding_ir(1))
    assert cert["objective"] == [25, 6, 19, 2]
    assert cert["coverage"]["event_classes"] == 16
    assert cert["coverage"]["states_per_event"] == "2"
    assert cert["equivalent"] and cert["binary"]


@pytest.mark.parametrize(("attack", "reason"), [
    ("two", "nonbinary"), ("bias", "equivalence"), ("exclusivity", "nonbinary"),
    ("domain", "domain"), ("cost", "reported"), ("weights", "image"),
])
def test_fail_closed(attack, reason):
    ir = copy.deepcopy(one_entity())
    if attack == "two":
        ir["stages"][0].append([0, [[8, 2]]])  # even dead rows must be binary
    if attack == "bias":
        ir["stages"][1][1][0] -= 1
    if attack == "exclusivity":
        ir["stages"][0].append([0, [[4, 1], [6, 1]]])  # different fields can coincide
    if attack == "domain":
        ir["domain"] = "known-tokens-only"
    image = emit(ir)
    if attack == "weights":
        image = image[:-4] + bytes(4)
    with pytest.raises(Rejected, match=reason):
        certify(ir, image, root=binding_ir(1), reported=24 if attack == "cost" else None)


def test_greedy_and_joint_neighbours():
    from cognitive_core.threshold.campaign import campaign
    log, static, best = campaign(2)
    assert log[static]["certificate"]["equivalent"] and log[best]["certificate"]["binary"]
    assert log[best]["certificate"]["objective"] <= log[static]["certificate"]["objective"]
    assert len(log) == len({tuple(row["policy"]) for row in log})
    assert any(row["phase"] == "joint" for row in log)

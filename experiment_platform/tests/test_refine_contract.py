import pytest

from cognitive_core.errors import GuardViolation
from cognitive_core.refine.contract import (
    ROOT_ENVELOPE,
    OBJECTIVE,
    objective,
    require_improvement,
    validate_proposal,
    validate_within_root_envelope,
)


def test_cost_objective_is_exact_lexicographic_order():
    assert OBJECTIVE == ("stored_parameters", "affine_rows", "edge_weights")
    assert objective({"stored_parameters": 1682, "affine_rows": 575, "edge_weights": 1107}) == (1682, 575, 1107)
    require_improvement((1682, 575, 1107), (1762, 559, 1203))
    with pytest.raises(GuardViolation, match="strict"):
        require_improvement((1762, 559, 1203), (1762, 558, 1203))


def test_original_root_envelope_is_not_derived_from_current_comparator():
    assert ROOT_ENVELOPE == {"max_layers": 9, "max_stages": 5}
    validate_within_root_envelope({"layers": 9, "stages": 5}, ROOT_ENVELOPE)
    with pytest.raises(GuardViolation, match="root envelope"):
        validate_within_root_envelope({"layers": 10, "stages": 4}, ROOT_ENVELOPE)
    with pytest.raises(GuardViolation, match="root envelope"):
        validate_within_root_envelope({"layers": 8, "stages": 6}, ROOT_ENVELOPE)


def test_proposal_contract_is_versioned_and_binds_the_original_root():
    proposal = {
        "schema": "refine.proposal/1",
        "root_ir": {"digest": "56cc8eecbd1e44212fdb0697d7db44fb28c7b80fee52c2d762e5edff3897d26f"},
        "comparator": {"release": "root", "ir": {"digest": "b" * 64}},
        "package": {"digest": "c" * 64},
        "proof": {"digest": "d" * 64},
        "campaign": {"digest": "e" * 64},
        "source": {"digest": "f" * 64},
        "config": {"digest": "1" * 64},
        "attempt": {"digest": "2" * 64},
        "provenance": {"digest": "3" * 64},
        "outputs": [{"digest": "4" * 64}],
    }
    assert validate_proposal(proposal) == proposal
    with pytest.raises(GuardViolation, match="root"):
        validate_proposal({**proposal, "root_ir": {"digest": "0" * 64}})
    with pytest.raises(GuardViolation, match="fields"):
        validate_proposal({**proposal, "producer": "trusted"})

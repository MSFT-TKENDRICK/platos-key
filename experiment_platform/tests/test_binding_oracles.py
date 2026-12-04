import pytest

from cognitive_core.binding.audit import certify
from cognitive_core.binding.events import FramingError, event
from cognitive_core.binding.oracles import MatrixWalk, SetJoin


@pytest.mark.parametrize("record", [
    None, ["add", 0, 0], {}, {"operation": "add", "source": 0},
    {"operation": "add", "source": 0, "target": 0, "extra": 0},
    {"operation": 0, "source": 0, "target": 0},
    *({"operation": "add", "source": x, "target": 0} for x in (True, False, "1", 1.0, None)),
])
def test_framing_is_not_a_scored_event(record):
    with pytest.raises(FramingError):
        event(record)


@pytest.mark.parametrize("oracle", [SetJoin, MatrixWalk])
def test_every_edge_fits_and_a_new_episode_starts_empty(oracle):
    full = oracle(8)
    for s in range(8):
        for t in range(8):
            assert full.step(("add", s, t)) == (1, 0, 0)
    assert len(full.edges()) == 64
    assert all(full.step(("query", s, t)) == (1, 1, 1) for s, t in full.edges())
    assert oracle(8).step(("query", 7, 7)) == (1, 1, 0)


def test_bounded_certificate_covers_post_states_and_outputs_and_reports_exact_units():
    report = certify()
    assert report["golden_events"] == 32
    assert [(r["states"], r["valid"], r["invalid"]) for r in report["exhaustive"]] == [
        (2, 6, 66), (16, 192, 832), (512, 13824, 37376),
    ]
    assert report["sample"]["original_events"] == report["sample"]["renamed_events"] == 4 * 2048

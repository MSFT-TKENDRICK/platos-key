import pytest

from cognitive_core.broker.service import Lab
from cognitive_core.compiled.ir import binding_ir
from cognitive_core.compiled.package import build
from cognitive_core.compiled.schema import CONFIG
from cognitive_core.errors import GuardViolation
from cognitive_core.refine.service import Refinery


@pytest.fixture(scope="module")
def promoted_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("v1-root") / "lab"
    with Lab.init(root, storage="copy-allowed") as lab:
        package = build(lab.store, binding_ir(), CONFIG, key="root-compile")
        lab.create_candidate("baseline", package, key="root-candidate")
        lab.evaluate("baseline", key="root-development")
        lab.prepare("root", "baseline", key="root-integration")
        lab.confirm("root", key="root-confirmation")
        lab.authorize("root", reason="Existing L4 engineering release only", key="root-authorization")
        promotion = lab.promote("root", key="root-promotion")
        lab.activate(promotion["promotion_id"], key="root-activation")
    return root


def test_adoption_transfers_ownership_and_fences_already_open_v1_handles(promoted_root, tmp_path):
    anchor_home = tmp_path / "independent-anchors"
    with Lab.open(promoted_root) as legacy:
        with Refinery.open(promoted_root, anchors=anchor_home) as refinery:
            adopted = refinery.adopt("root", reason="Opt in to cost-only equivalent refinement")
            assert adopted["comparator"] == "root"
            assert adopted["cycles"] == 0
            assert adopted["main"] == legacy.repo.resolve("refs/heads/main")
            with pytest.raises(GuardViolation, match="unresolved"):
                legacy.intent("root", key="legacy-after-adoption")
            with pytest.raises(GuardViolation, match="activation"):
                legacy.activate(legacy.record("state").data["active"], key="legacy-activate")

    with Refinery.open(promoted_root, anchors=anchor_home) as reopened:
        assert reopened.inspect()["lineage"] == adopted["lineage"]
        assert reopened.adopt("root", reason="Idempotent adoption replay")["cycles"] == 0

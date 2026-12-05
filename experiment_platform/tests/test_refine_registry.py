import pytest

from cognitive_core.errors import UnknownKind
from cognitive_core.registry import standard_registry
from cognitive_core.refine.registry import refine_registry


def test_v2_registry_extends_the_legacy_event_set_without_rewriting_it():
    registry = refine_registry()
    assert registry.get("LabEnrolled").schema_version == 1
    assert registry.get("LabRevoked").schema_version == 1
    assert registry.get("RefineAdopted").schema_version == 2
    assert registry.get("RefineIntent").schema_version == 2
    assert registry.get("RefineCompleted").schema_version == 2
    with pytest.raises(UnknownKind):
        standard_registry().get("RefineAdopted")

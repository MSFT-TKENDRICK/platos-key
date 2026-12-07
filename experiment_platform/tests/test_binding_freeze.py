import pytest

from cognitive_core.binding import epoch
from cognitive_core.errors import GuardViolation
from cognitive_core.store import ExperimentStore


@pytest.mark.parametrize("existing", [False, True])
def test_changed_implementation_cannot_register_as_v1_even_in_a_brand_new_store(tmp_path, monkeypatch, existing):
    with ExperimentStore.init(tmp_path / "store") as store:
        if existing:
            original = epoch.register_epoch(store)
        actual = epoch.sources

        def modified(names, *args):
            source = actual(names, *args)
            if "scoring" in source:
                source["scoring"] += "\n# different implementation\n"
            return source

        monkeypatch.setattr(epoch, "sources", modified)
        head = store.ledger.head()
        with pytest.raises(GuardViolation, match="epoch"):
            epoch.register_epoch(store)
        assert store.ledger.head() == head
        if existing:
            assert store.plane.epoch(epoch.EPOCH).components == original.components

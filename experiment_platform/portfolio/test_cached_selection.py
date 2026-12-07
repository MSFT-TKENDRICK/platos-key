import json
import shutil
from pathlib import Path

import portfolio


def test_offline_cached_selection(tmp_path, monkeypatch):
    source = Path(__file__).parent
    expected = json.loads((source / "portfolio-report.json").read_text(encoding="utf-8"))
    for path in [*source.glob("*.json"), *source.glob("*.npz")]:
        shutil.copy(path, tmp_path)

    def no_models(*args):
        raise AssertionError("cache miss: offline CI never loads a model")

    monkeypatch.setattr(portfolio, "embed", no_models)
    actual = portfolio.main(tmp_path)
    assert actual["decision"] == expected["decision"]
    assert actual["rubric"] == expected["rubric"]
    assert actual["v3_pool_ref_blind"]["latent_map_valid"]

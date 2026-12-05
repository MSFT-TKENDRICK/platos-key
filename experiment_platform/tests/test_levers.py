import subprocess
import sys

import pytest

from cognitive_core import canonical
from cognitive_core.errors import GuardViolation
from cognitive_core.levers import allocate, resolve
from cognitive_core.levers.worker import Factors


def test_real_sdk_assignment_precedes_resolution_and_worker_is_detached():
    plan = allocate(seed=71)
    assert len(plan) == 8
    assert len({canonical.digest(arm["values"]) for arm in plan}) == 8
    payload, digest = resolve(plan[0], campaign="first")
    doc = canonical.decode_canonical(payload)
    assert doc["sdk"]["version"] == "0.10.0"
    assert doc["provider"]["name"] == "cognitive-core-static/1"
    assert doc["context"] == {"targeting_key": "first/" + plan[0]["id"]}
    assert doc["assigned"] == plan[0]
    assert all(r["reason"] == "STATIC" and r["error_code"] is None for r in doc["resolutions"].values())
    worker = Factors(payload, digest)
    assert worker.read("fusion") is plan[0]["values"]["fusion"]
    assert worker.receipt()["unused"] == ["cells", "sharing"]
    with pytest.raises(GuardViolation, match="unknown"):
        worker.read("jacobian")
    with pytest.raises(GuardViolation, match="digest"):
        Factors(payload + b" ", digest)
    assert worker.receipt()["unknown"] == ["jacobian"]


def test_off_is_a_resolved_treatment_and_campaign_domains_are_isolated():
    off = {"id": "off", "values": {"fusion": False, "sharing": False, "cells": False}}
    on = {"id": "on", "values": {"fusion": True, "sharing": True, "cells": True}}
    one, _ = resolve(off, campaign="one")
    two, _ = resolve(on, campaign="two")
    assert canonical.decode(one)["provider"]["domain"] != canonical.decode(two)["provider"]["domain"]
    assert canonical.decode(one)["resolutions"]["fusion"]["variant"] == "off"
    assert canonical.decode(two)["resolutions"]["fusion"]["value"] is True
    assert canonical.decode(one)["resolutions"]["fusion"]["value"] is False
    with pytest.raises(GuardViolation, match="factor"):
        resolve({"id": "bad", "values": {**off["values"], "backend": "Tracr"}}, campaign="one")
    with pytest.raises(GuardViolation, match="type"):
        resolve({"id": "bad", "values": {**off["values"], "fusion": 0}}, campaign="one")


def test_worker_and_numeric_runtime_do_not_import_openfeature():
    code = ("import sys; import cognitive_core.levers.worker; import cognitive_core.compiled.stream; "
            "assert not any(n == 'openfeature' or n.startswith('openfeature.') for n in sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True)

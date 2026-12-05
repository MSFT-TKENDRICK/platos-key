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


@pytest.mark.parametrize("fault", ["no-provider", "not-ready", "missing", "default", "variant", "error", "drift", "hook"])
def test_sdk_failures_cannot_be_silently_assigned_off(monkeypatch, fault):
    import uuid
    from openfeature import api
    from openfeature.evaluation_context import EvaluationContext
    from openfeature.flag_evaluation import Reason
    from openfeature.hook import Hook
    from openfeature.provider import ProviderStatus
    from cognitive_core.levers.provider import StaticProvider, resolve_client

    assignment = {"id": "off", "values": dict.fromkeys(("fusion", "sharing", "cells"), False)}
    provider = StaticProvider(canonical.encode(assignment["values"]), "ctx")
    domain = uuid.uuid4().hex
    if fault != "no-provider":
        api.set_provider_and_wait(provider, domain)
    client = api.get_client(domain)
    if fault == "not-ready":
        monkeypatch.setattr(client, "get_provider_status", lambda: ProviderStatus.NOT_READY)
    elif fault == "missing":
        provider._export = b"{}"
    elif fault == "hook":
        class ContextChanger(Hook):
            def before(self, context, hints):
                return EvaluationContext(targeting_key="different")
        client.add_hooks([ContextChanger()])
    elif fault in ("default", "variant", "error", "drift"):
        original = client.get_boolean_details

        def changed(*args, **kwargs):
            details = original(*args, **kwargs)
            if fault == "default":
                details.reason = Reason.DEFAULT
            elif fault == "variant":
                details.variant = "undeclared"
            elif fault == "error":
                details.error_message = "bad resolution"
            else:
                provider._export = b"{}"
            return details
        monkeypatch.setattr(client, "get_boolean_details", changed)
    with pytest.raises(GuardViolation):
        resolve_client(client, assignment, context="ctx")


def test_mutating_live_provider_after_export_does_not_change_worker():
    from openfeature import api
    arm = allocate(seed=0)[0]
    payload, digest = resolve(arm, campaign="immutable")
    domain = canonical.decode(payload)["provider"]["domain"]
    api.get_client(domain).provider._export = b"{}"
    worker = Factors(payload, digest)
    assert {key: worker.read(key) for key in arm["values"]} == arm["values"]

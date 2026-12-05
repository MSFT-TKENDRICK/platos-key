"""Pinned static export through the actual OpenFeature client, with fail-closed preflight."""

import importlib.metadata
import sys
import uuid
from pathlib import Path

from openfeature import api
from openfeature.evaluation_context import EvaluationContext
from openfeature.exception import FlagNotFoundError, TypeMismatchError
from openfeature.flag_evaluation import FlagResolutionDetails, Reason
from openfeature.provider import AbstractProvider, Metadata, ProviderStatus

from .. import canonical
from ..errors import GuardViolation
from . import REGISTRY, validate_assignment

SDK_SOURCE_SHA256 = "5545424fd0dfe175f3e96aed5136ba424f6a719deae611740e8590f06465db98"


def sdk_identity():
    dist = importlib.metadata.distribution("openfeature-sdk")
    sources = {str(p): canonical.sha256_hex(Path(dist.locate_file(p)).read_bytes())
               for p in dist.files if str(p).startswith("openfeature/") and str(p).endswith(".py")}
    if dist.version != "0.10.0" or canonical.digest(sources) != SDK_SOURCE_SHA256:
        raise GuardViolation("unidentified or unpinned OpenFeature SDK")
    for name, module in list(sys.modules.items()):
        if name == "openfeature" or name.startswith("openfeature."):
            relative = name.replace(".", "/")
            candidates = [relative + ".py", relative + "/__init__.py"]
            origin = getattr(module, "__file__", None)
            if name == "openfeature" and origin is None:
                if list(map(lambda p: Path(p).resolve(), module.__path__)) != [Path(dist.locate_file("openfeature")).resolve()]:
                    raise GuardViolation("SDK namespace differs from pinned distribution")
                continue
            if not any(p in sources and origin and Path(origin).resolve() == Path(dist.locate_file(p)).resolve()
                       for p in candidates):
                raise GuardViolation("imported SDK differs from the pinned distribution")
    return {"distribution": "openfeature-sdk", "version": dist.version, "sources": sources,
            "sha256": canonical.digest(sources)}


class StaticProvider(AbstractProvider):
    def __init__(self, export: bytes, context: str):
        super().__init__()
        self._export = bytes(export)
        self._context = context
        self.contexts = []

    def export(self):
        return self._export

    def get_metadata(self):
        return Metadata(name="cognitive-core-static/1")

    def resolve_boolean_details(self, flag_key, default_value, evaluation_context=None):
        observed = {"targeting_key": evaluation_context.targeting_key,
                    "attributes": dict(evaluation_context.attributes)}
        self.contexts.append(observed)
        if observed != {"targeting_key": self._context, "attributes": {}}:
            raise GuardViolation("effective context changed")
        values = canonical.decode_canonical(self.export())
        if flag_key not in values:
            raise FlagNotFoundError(flag_key)
        value = values[flag_key]
        if type(value) is not bool:
            raise TypeMismatchError(flag_key)
        return FlagResolutionDetails(value=value, variant="on" if value else "off", reason=Reason.STATIC)

    def _unsupported(self, *args, **kwargs):
        raise TypeMismatchError("registry only declares Boolean generation factors")

    resolve_string_details = _unsupported
    resolve_integer_details = _unsupported
    resolve_float_details = _unsupported
    resolve_object_details = _unsupported


def resolve_client(client, assignment, *, context):
    """Also exposed for conformance controls. No ambient hooks or contexts are admitted."""
    validate_assignment(assignment)
    provider = client.provider
    expected = canonical.encode(assignment["values"])

    def check():
        if type(provider) is not StaticProvider or client.provider is not provider:
            raise GuardViolation("explicit pinned provider required; no default provider")
        if client.get_provider_status() != ProviderStatus.READY:
            raise GuardViolation("provider not ready")
        if (api.get_hooks() or client.hooks or provider.get_provider_hooks()
                or api.get_evaluation_context() != EvaluationContext()
                or api.get_transaction_context() != EvaluationContext()
                or client.context != EvaluationContext()):
            raise GuardViolation("ambient context or hooks not permitted")
        if provider.export() != expected:
            raise GuardViolation("provider revision drift or missing key")

    check()
    resolutions = {}
    for key in REGISTRY:
        check()
        details = client.get_boolean_details(key, not assignment["values"][key],
                                             evaluation_context=EvaluationContext(targeting_key=context))
        check()
        if (details.flag_key != key or type(details.value) is not bool
                or details.value is not assignment["values"][key] or details.reason != Reason.STATIC
                or details.variant != ("on" if details.value else "off")
                or details.error_code is not None or details.error_message is not None):
            raise GuardViolation(f"SDK fallback/error/undeclared variant for {key}: {details}")
        resolutions[key] = {"value": details.value, "variant": details.variant, "reason": details.reason.value,
                            "error_code": details.error_code, "error_message": details.error_message}
    if provider.contexts[-len(REGISTRY):] != [
            {"targeting_key": context, "attributes": {}} for _ in REGISTRY]:
        raise GuardViolation("provider did not observe exact effective context")
    return resolutions


def resolve(assignment, *, campaign):
    context = campaign + "/" + assignment["id"]
    export = canonical.encode(assignment["values"])
    domain = "cognitive-core/" + campaign + "/" + uuid.uuid4().hex
    provider = StaticProvider(export, context)
    api.set_provider_and_wait(provider, domain=domain)
    client = api.get_client(domain=domain, version="campaign/1")
    resolutions = resolve_client(client, assignment, context=context)
    document = {"schema": "campaign.levers/1", "registry": REGISTRY, "assigned": assignment,
                "sdk": sdk_identity(),
                "provider": {"name": provider.get_metadata().name, "domain": domain,
                             "source_sha256": canonical.sha256_hex(Path(__file__).read_bytes()),
                             "config": assignment["values"], "revision_sha256": canonical.sha256_hex(export)},
                "context": {"targeting_key": context}, "hooks": [],
                "hook_configuration_sha256": canonical.digest([]), "resolutions": resolutions}
    payload = canonical.encode(document)
    return payload, canonical.sha256_hex(payload)

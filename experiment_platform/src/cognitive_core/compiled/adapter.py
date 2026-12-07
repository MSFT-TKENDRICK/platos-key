"""The trusted, task-independent adapter. Never execute source code found in an artifact."""

from .. import canonical
from ..artifacts import ArtifactRef
from ..errors import GuardViolation
from .certificate import certify
from .runtime import Episode


def materials(store, package_bytes):
    doc = canonical.decode_canonical(package_bytes)
    if type(doc) is not dict or not {"ir", "weights", "certificate"} <= doc.keys():
        raise GuardViolation("incomplete numeric package")
    a = store.artifacts
    ir = a.read_json(ArtifactRef.from_dict(doc["ir"]), schema="numeric.coreir/1")
    model = ArtifactRef.from_dict(doc["weights"])
    if model.schema != "numeric.tensors/1" or model.media_type != "application/octet-stream":
        raise GuardViolation("unsupported tensor image reference")
    weights = a.read(model)
    report = certify(ir, weights)
    supplied = a.read_json(ArtifactRef.from_dict(doc["certificate"]), schema="numeric.certificate/1")
    if canonical.encode(report) != canonical.encode(supplied):
        raise GuardViolation("certificate does not describe the verified IR and weights")
    return ir, weights, report


def predict(store, package_bytes, events):
    ir, weights, _ = materials(store, package_bytes)
    vector, scalar = (Episode(ir, weights, mode) for mode in ("vector", "scalar"))
    predictions = []
    for event in events:
        row = vector.step(event)
        if scalar.step(event) != row or scalar.state != vector.state:
            raise GuardViolation("numeric engines disagree on output or recurrent state")
        predictions.append(row)
    return predictions

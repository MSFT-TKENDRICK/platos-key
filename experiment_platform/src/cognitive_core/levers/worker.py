"""Immutable byte delivery and actual cooperative reads; deliberately no OpenFeature import."""

from .. import canonical
from ..errors import GuardViolation
from . import REGISTRY, validate_assignment


class Factors:
    def __init__(self, payload: bytes, digest: str):
        if type(payload) is not bytes or canonical.sha256_hex(payload) != digest:
            raise GuardViolation("factor snapshot digest mismatch")
        self._payload, self.digest = payload, digest
        doc = canonical.decode_canonical(payload)
        if doc["schema"] != "campaign.levers/1" or doc["registry"] != REGISTRY:
            raise GuardViolation("unsupported factor snapshot")
        validate_assignment(doc["assigned"])
        self._reads, self._unknown = [], []
        for key, value in doc["assigned"]["values"].items():
            r = doc["resolutions"][key]
            if (r["value"] is not value or r["reason"] != "STATIC" or r["error_code"] is not None
                    or r["error_message"] is not None or r["variant"] != ("on" if value else "off")):
                raise GuardViolation("invalid resolved factor")

    def read(self, key):
        if key not in REGISTRY:
            self._unknown.append(key)
            raise GuardViolation("unknown factor read: " + str(key))
        self._reads.append(key)
        return canonical.decode_canonical(self._payload)["resolutions"][key]["value"]

    def receipt(self):
        return {"snapshot_sha256": self.digest, "reads": list(self._reads), "unknown": list(self._unknown),
                "unused": sorted(set(REGISTRY) - set(self._reads)),
                "scope": "cooperative generation consumption; not malicious-code attestation"}

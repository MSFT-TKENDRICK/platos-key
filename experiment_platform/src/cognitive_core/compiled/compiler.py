"""Lower causal Boolean gadgets to a sparse binary32 affine + ReLU tape."""

import struct

import numpy as np

from .. import canonical
from ..errors import InvalidPayload
from .schema import CONFIG, field_width, validate


def compile_ir(ir, config):
    validate(ir)
    if config != CONFIG:
        raise InvalidPayload("unsupported compiler backend or numeric contract")
    logical = list(range(field_width(ir["fields"]) + ir["state_bits"]))
    physical = len(logical)
    layers, pieces = [], []

    def emit(rows):
        layers.append([len(rows), sum(len(ids) for ids, _, _ in rows)])
        for vals, dtype in (([len(ids) for ids, _, _ in rows], "<u4"),
                            ([i for ids, _, _ in rows for i in ids], "<u4"),
                            ([w for ids, w, _ in rows for _ in ids], "<f4"),
                            ([b for _, _, b in rows], "<f4")):
            pieces.append(np.asarray(vals, dtype=dtype).tobytes())

    for stage in ir["stages"]:
        first, saturate, positions = [], [], []
        for op, args in stage:
            ids = [logical[a] for a in args]
            weight = -1 if op in ("ANY", "NOT") else 1
            bias = 1 - len(ids) if op == "ALL" else int(op in ("NOT", "ANY"))
            idx = physical + len(first)
            first.append((ids, weight, bias))
            if op == "ANY":  # 1 - ReLU(1 - sum(x)); the second row has its own saved coefficients
                idx2 = physical + len(stage) + len(saturate)
                saturate.append(([idx], -1, 1))
                idx = idx2
            positions.append(idx)
        emit(first)
        if saturate:
            emit(saturate)
        physical += len(first) + len(saturate)
        logical.extend(positions)
    header = canonical.encode({"fields": ir["fields"], "state_bits": ir["state_bits"], "layers": layers,
                               "next": [logical[i] for i in ir["next"]], "outputs": [logical[i] for i in ir["outputs"]]})
    return b"CCRF\x01" + struct.pack("<I", len(header)) + header + b"".join(pieces)

"""Independent translation validator: parse on-disk tensors with struct, not the emitter or runner."""

import hashlib
import struct

from .. import canonical
from ..errors import InvalidPayload
from .schema import field_width, validate


def certify(ir, data):
    """Prove each boundary by composition on binary inputs, including the recurrent feedback map."""
    validate(ir)

    def require(ok, detail):
        if not ok:
            raise InvalidPayload(f"tensor certificate rejected: {detail}")

    require(type(data) is bytes and len(data) >= 9 and data[:5] == b"CCRF\x01", "format")
    offset = 9 + struct.unpack_from("<I", data, 5)[0]
    require(offset <= len(data), "header size")
    h = canonical.decode(data[9:offset])
    require(type(h) is dict and set(h) == {"fields", "state_bits", "layers", "next", "outputs"}
            and canonical.encode(h) == data[9:offset], "header")
    require(canonical.encode(h["fields"]) == canonical.encode(ir["fields"])
            and type(h["state_bits"]) is int and h["state_bits"] == ir["state_bits"], "token/state interface")
    width = field_width(ir["fields"]) + ir["state_bits"]
    mapping = list(range(width))
    shapes = []
    edges = rows = active_bias = max_abs_partial = max_coeff = 0

    def check_layer(specs):
        nonlocal offset, width, edges, rows, active_bias, max_abs_partial, max_coeff
        sizes = [len(args) for _, args in specs]
        m, k = len(sizes), sum(sizes)
        shapes.append([m, k])
        require(offset + 8*(m+k) <= len(data), "tensor extent")
        require(struct.unpack_from(f"<{m}I", data, offset) == tuple(sizes), "fan-ins")
        inds = struct.unpack_from(f"<{k}I", data, offset + 4*m)
        coeff = offset + 4*(m+k)
        biases = coeff + 4*k
        cursor = 0
        for row, (kind, args) in enumerate(specs):
            # ALL: max(0, sum - (k-1)); NONE: max(0, 1-sum); COPY: identity.
            # Each lies in {0,1} for binary operands. NOT is unary NONE, ANY is NONE of NONE.
            w, b = {"ALL": (1, 1-len(args)), "NONE": (-1, 1), "COPY": (1, 0)}[kind]
            require(inds[cursor:cursor+len(args)] == tuple(args), "gadget wiring")
            require(data[coeff+4*cursor:coeff+4*(cursor+len(args))] == struct.pack("<f", w)*len(args)
                    and data[biases+4*row:biases+4*row+4] == struct.pack("<f", b), "gadget coefficients")
            bound = abs(b) + len(args)*abs(w)
            require(bound <= 2**24, "not exactly representable in binary32")
            max_abs_partial = max(max_abs_partial, bound)
            max_coeff = max(max_coeff, abs(b), abs(w))
            active_bias += int(b != 0)
            cursor += len(args)
        offset += 8*(m+k)
        edges += k
        rows += m
        start = width
        width += m
        return list(range(start, width))

    for stage in ir["stages"]:
        negated = [i for i, (op, _) in enumerate(stage) if op == "ANY"]
        refs = check_layer([({"ANY": "NONE", "NOT": "NONE"}.get(op, op), [mapping[a] for a in args])
                            for op, args in stage])
        if negated:
            positive = check_layer([("NONE", [refs[i]]) for i in negated])
            for idx, ref in zip(negated, positive, strict=True):
                refs[idx] = ref
        mapping.extend(refs)
    require(offset == len(data), "trailing tensors")
    for key, expected in (("layers", shapes), ("next", [mapping[i] for i in ir["next"]]),
                          ("outputs", [mapping[i] for i in ir["outputs"]])):
        require(canonical.encode(h[key]) == canonical.encode(expected), key)
    return {"coreir_sha256": canonical.digest(ir), "tensor_sha256": hashlib.sha256(data).hexdigest(),
            "state_bits": ir["state_bits"], "recurrent_bytes": 4*ir["state_bits"],
            "activation_tape_slots": width, "layers": len(shapes), "affine_rows": rows,
            "edge_weights": edges, "bias_slots": rows, "nonzero_parameters": edges+active_bias,
            "stored_parameters": edges+rows, "parameter_bytes": 4*(edges+rows),
            "sparse_index_bytes": 4*(edges+rows), "tensor_bytes": len(data),
            "max_abs_coefficient": max_coeff, "max_abs_partial_sum_bound": max_abs_partial,
            "scope": "exact on binary tokens and zero-initialized binary feedback; no noise tolerance"}

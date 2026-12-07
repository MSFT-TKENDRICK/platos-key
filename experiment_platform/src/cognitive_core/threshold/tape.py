"""One staged signed integer row = one stored CCRF affine/ReLU row."""

import struct

from .. import canonical


def emit(ir):
    shapes, chunks = [], []
    for stage in ir["stages"]:
        lengths = [len(edges) for _, edges in stage]
        terms = [term for _, edges in stage for term in edges]
        shapes.append([len(stage), len(terms)])
        for fmt, values in (("I", lengths), ("I", [i for i, _ in terms]),
                            ("f", [w for _, w in terms]), ("f", [b for b, _ in stage])):
            chunks.append(struct.pack(f"<{len(values)}{fmt}", *values))
    header = canonical.encode({k: ir[k] for k in ("fields", "state_bits", "next", "outputs")} | {"layers": shapes})
    return b"CCRF\x01" + struct.pack("<I", len(header)) + header + b"".join(chunks)

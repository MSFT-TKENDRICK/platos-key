"""Boolean vector CoreIR. Wires address input tokens, previous state, then staged gadget outputs."""

from ..errors import InvalidPayload

CONFIG = {"backend": "sparse-affine-relu/1", "numeric": "binary32-exact-integer/1"}
OPS = {"ALL", "ANY", "NOT", "COPY"}
MAX_WIRES = 16384
MAX_FANIN = 128


def field_width(fields):
    if type(fields) is not list or not 1 <= len(fields) <= 16:
        raise InvalidPayload("expected 1..16 token fields")
    names = set()
    width = 0
    for f in fields:
        if type(f) is not dict or set(f) != {"name", "type", "labels"}:
            raise InvalidPayload("invalid token field")
        if type(f["name"]) is not str or not f["name"] or f["name"] in names:
            raise InvalidPayload("expected distinct field names")
        names.add(f["name"])
        kind = {"int": int, "str": str}.get(f["type"]) if type(f["type"]) is str else None
        labels = f["labels"]
        if (type(labels) is not list or not 1 <= len(labels) <= MAX_FANIN or
                not all(type(v) is kind for v in labels) or len(set(labels)) != len(labels)):
            raise InvalidPayload("invalid typed token vocabulary")
        width += len(labels) + 1  # final code in each field is UNKNOWN
    return width


def wires(values, limit):
    return type(values) is list and bool(values) and all(type(i) is int and 0 <= i < limit for i in values)


def validate(ir):
    if (type(ir) is not dict or set(ir) != {"schema", "fields", "state_bits", "stages", "next", "outputs"}
            or ir["schema"] != "boolean-stream/1"):
        raise InvalidPayload("unsupported CoreIR schema")
    bits = ir["state_bits"]
    if type(bits) is not int or not 1 <= bits <= 256:
        raise InvalidPayload("unsupported recurrent width")
    width = field_width(ir["fields"]) + bits
    if type(ir["stages"]) is not list or not 1 <= len(ir["stages"]) <= 64:
        raise InvalidPayload("unsupported CoreIR depth")
    for stage in ir["stages"]:
        if type(stage) is not list or not stage or width + len(stage) > MAX_WIRES:
            raise InvalidPayload("unsupported CoreIR width")
        for g in stage:
            if type(g) is not list or len(g) != 2 or type(g[0]) is not str or g[0] not in OPS:
                raise InvalidPayload("unsupported Boolean gadget")
            op, args = g
            if not wires(args, width) or len(args) > MAX_FANIN or (op in ("NOT", "COPY") and len(args) != 1):
                raise InvalidPayload("invalid or non-causal gadget inputs")
        width += len(stage)
    if (not wires(ir["next"], width) or len(ir["next"]) != bits or not wires(ir["outputs"], width)
            or len(ir["outputs"]) > MAX_FANIN):
        raise InvalidPayload("invalid state or output routing")

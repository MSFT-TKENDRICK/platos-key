"""Task-independent saved-byte scanner. Only token lookup, affine/ReLU, feedback and readout."""

import struct
from array import array
from dataclasses import dataclass

import numpy as np

from .. import canonical
from ..errors import InvalidPayload
from .certificate import certify
from .schema import MAX_FANIN, MAX_WIRES, field_width, wires


@dataclass(frozen=True)
class Layer:
    starts: object
    indices: object
    weights: object
    biases: object


def unpack(data):
    if type(data) is not bytes or len(data) < 9 or data[:5] != b"CCRF\x01":
        raise InvalidPayload("unsupported tensor image")
    size, = struct.unpack_from("<I", data, 5)
    if size > 1_000_000 or size + 9 > len(data):
        raise InvalidPayload("invalid tensor header size")
    h = canonical.decode(data[9:9+size])
    if type(h) is not dict or set(h) != {"fields", "state_bits", "layers", "next", "outputs"}:
        raise InvalidPayload("invalid tensor header")
    width = field_width(h["fields"])
    if type(h["state_bits"]) is not int or not 1 <= h["state_bits"] <= 256:
        raise InvalidPayload("invalid tensor state width")
    width += h["state_bits"]
    if type(h["layers"]) is not list or not 1 <= len(h["layers"]) <= 128:
        raise InvalidPayload("invalid tensor depth")
    pos = size + 9
    result = []
    for shape in h["layers"]:
        if type(shape) is not list or len(shape) != 2 or not all(type(v) is int for v in shape):
            raise InvalidPayload("invalid layer dimensions")
        rows, terms = shape
        if not (1 <= rows and width + rows <= 2*MAX_WIRES and rows <= terms <= rows*MAX_FANIN):
            raise InvalidPayload("unsupported layer dimensions")
        if pos + 8*(rows+terms) > len(data):
            raise InvalidPayload("truncated tensors")
        arrays = []
        for count, dtype in ((rows, "<u4"), (terms, "<u4"), (terms, "<f4"), (rows, "<f4")):
            arrays.append(np.frombuffer(data, dtype, count, pos))
            pos += 4*count
        lens, ids, w, b = arrays
        if (int(lens.sum()) != terms or lens.min() < 1 or lens.max() > MAX_FANIN or ids.max() >= width
                or not np.isfinite(w).all() or not np.isfinite(b).all()):
            raise InvalidPayload("invalid tensor coordinates or coefficients")
        starts = np.cumsum(lens, dtype=np.intp) - lens
        result.append(Layer(starts.astype(np.intp), ids.astype(np.intp), w, b))
        width += rows
    if (pos != len(data) or not wires(h["next"], width) or len(h["next"]) != h["state_bits"]
            or not wires(h["outputs"], width) or len(h["outputs"]) > MAX_FANIN):
        raise InvalidPayload("invalid tensor length or feedback/readout shape")
    return h, result, width


class Episode:
    """A fresh zero state. No initial-state argument, oracle, callback, or per-operation dispatch."""

    def __init__(self, ir, data, engine="vector"):
        certify(ir, data)
        h, self._layers, width = unpack(data)
        if engine not in ("scalar", "vector"):
            raise InvalidPayload("unsupported execution engine")
        self._tokens = []
        offset = 0
        for f in h["fields"]:
            table = {v: offset+i for i, v in enumerate(f["labels"])}
            offset += len(table)
            self._tokens.append((f["name"], int if f["type"] == "int" else str, table, offset))
            offset += 1
        self._inputs = offset
        self._base = offset + h["state_bits"]
        self._readout, self._feedback = h["outputs"], h["next"]
        self._scalar = engine == "scalar"
        self._tape = array("f", [0])*width if self._scalar else np.zeros(width, dtype=np.float32)
        if self._scalar:
            self._rows = []
            for layer in self._layers:
                ends = list(layer.starts[1:]) + [len(layer.indices)]
                for lo, hi, bias in zip(layer.starts, ends, layer.biases, strict=True):
                    self._rows.append((float(bias), tuple(zip(layer.indices[lo:hi].tolist(), layer.weights[lo:hi].tolist()))))

    @property
    def state(self):
        return tuple(self._tape[self._inputs:self._base])

    def step(self, values):
        if type(values) is dict:
            if values.keys() != {k for k, _, _, _ in self._tokens}:
                raise InvalidPayload("event fields do not match tensor interface")
            values = [values[k] for k, _, _, _ in self._tokens]
        if type(values) not in (tuple, list) or len(values) != len(self._tokens):
            raise InvalidPayload("event arity does not match tensor interface")
        ids = []
        for v, (_, kind, table, unknown) in zip(values, self._tokens, strict=True):
            if type(v) is not kind:
                raise InvalidPayload("event token type does not match tensor interface")
            ids.append(table.get(v, unknown))
        tape = self._tape
        if self._scalar:
            tape[:self._inputs] = array("f", [0])*self._inputs
            for i in ids:
                tape[i] = 1
            for i, (bias, edges) in enumerate(self._rows, self._base):
                tape[i] = max(0, bias + sum(tape[j]*w for j, w in edges))
        else:
            tape[:self._inputs] = 0
            tape[ids] = 1
            start = self._base
            for layer in self._layers:
                target = tape[start:start+len(layer.biases)]
                np.add.reduceat(tape[layer.indices]*layer.weights, layer.starts, out=target)
                target += layer.biases
                np.maximum(target, 0, out=target)
                start += len(target)
        result = tuple(int(tape[i]) for i in self._readout)
        if self._scalar:
            tape[self._inputs:self._base] = array("f", (tape[i] for i in self._feedback))
        else:
            tape[self._inputs:self._base] = tape[self._feedback]
        return result

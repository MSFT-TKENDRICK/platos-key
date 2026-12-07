"""Standalone JSON-lines runner. One process is one episode; no store, evaluator or compiler imports."""

import argparse
import sys
from pathlib import Path

from .. import canonical
from ..errors import CognitiveCoreError, InvalidPayload
from .runtime import Episode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ir", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--engine", choices=("scalar", "vector"), default="vector")
    args = parser.parse_args(argv)
    try:
        model = Episode(canonical.decode_canonical(args.ir.read_bytes()), args.weights.read_bytes(), args.engine)
        for line in sys.stdin.buffer:
            row = canonical.decode(line)
            if type(row) is not dict:
                raise InvalidPayload("wire event must be a named record")
            print(canonical.encode(list(model.step(row))).decode("ascii"), flush=True)
    except (OSError, CognitiveCoreError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

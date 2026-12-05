"""Optional installed campaign entry point; intentionally separate from the numeric stream."""

import argparse
import json
import sqlite3
import sys

from ..errors import CognitiveCoreError
from .service import Campaign


def main():
    parser = argparse.ArgumentParser(description="Development search only; no confirmation or promotion")
    parser.add_argument("operation", choices=("init", "run", "show", "recover"))
    parser.add_argument("root")
    parser.add_argument("--anchor", required=True, help="Independently retained monotonic checkpoint SQLite file")
    parser.add_argument("--lab")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--max-units", type=int)
    args = parser.parse_args()
    if args.operation == "init" and not args.lab:
        parser.error("init requires --lab with an already-confirmed baseline")
    if args.max_units is not None and args.max_units < 0:
        parser.error("--max-units must be nonnegative")
    try:
        context = (Campaign.create(args.root, lab=args.lab, anchor=args.anchor, seed=args.seed, rounds=args.rounds)
                   if args.operation == "init" else Campaign.open(args.root, anchor=args.anchor))
        with context as campaign:
            if args.operation == "run":
                campaign.run(max_units=args.max_units)
            elif args.operation == "recover":
                campaign.recover()
            print(json.dumps({"ok": True, "result": campaign.inspect()}, sort_keys=True))
    except (CognitiveCoreError, OSError, sqlite3.Error) as exc:
        print(json.dumps({"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

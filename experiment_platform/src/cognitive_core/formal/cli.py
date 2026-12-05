"""Installed proof entrypoint; all gates run, no skip or mock success path."""

import argparse
import json
import sys

from .bounds import examples
from .evidence import check, inspect_receipt
from .subject import FormalFailure


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("check")
    run.add_argument("--verus", required=True)
    run.add_argument("--archive", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--timeout", type=int, default=90)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("folder")
    sub.add_parser("examples")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            value = check(args.verus, args.archive, args.out, timeout=args.timeout)
            value = {"engineering": value["engineering"], "scientific": value["scientific"],
                     "obligations": len(value["obligations"]), "receipt": args.out}
        elif args.command == "inspect":
            value = inspect_receipt(args.folder)
        else:
            value = examples()
    except (FormalFailure, OSError) as exc:
        print(json.dumps({"status": "UNKNOWN", "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(value, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

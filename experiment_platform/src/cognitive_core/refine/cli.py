"""Separate command-line entry point for the v2 local refinement authority."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import canonical
from ..artifacts import ArtifactRef
from .backup import backup, restore
from .service import Refinery


def _reference(value):
    path = Path(value)
    raw = path.read_text(encoding="utf-8") if path.is_file() else value
    decoded = json.loads(raw)
    return ArtifactRef.from_dict(decoded)


def _parser():
    parser = argparse.ArgumentParser(prog="cognitive-core-refine")
    commands = parser.add_subparsers(dest="command", required=True)

    def lab_command(name, *arguments):
        command = commands.add_parser(name)
        command.add_argument("root", type=Path)
        command.add_argument("--anchors", type=Path)
        for specification in arguments:
            command.add_argument(*specification[0],
                                 **(specification[1] if len(specification) > 1 else {}))
        return command

    lab_command("inspect")
    lab_command("adopt", (("root_request",),), (("--reason",), {"required": True}))
    lab_command("import-l5", (("archive",), {"type": Path}))
    lab_command("candidate", (("name",),), (("proposal",),))
    lab_command("import-candidate", (("name",),), (("proposal",),), (("source_repo",), {"type": Path}),
                (("source_commit",),))
    lab_command("redeploy-candidate", (("name",),), (("target_release",),))
    lab_command("prepare", (("request",),), (("candidate",),),
                (("--mode",), {"choices": ("promotion", "redeploy"), "default": "promotion"}))
    lab_command("evidence", (("request",),))
    lab_command("authorize", (("request",),), (("--reason",), {"required": True}))
    lab_command("promote", (("request",),))
    lab_command("reconcile", (("operation",),))
    lab_command("abandon", (("operation",),), (("--reason",), {"required": True}))
    lab_command("activate", (("release",),))
    lab_command("activate-root")
    lab_command("execute", (("events",), {"type": Path}))
    lab_command("revoke", (("reference",),), (("--reason",), {"required": True}))
    lab_command("export-candidate", (("name",),), (("destination",), {"type": Path}))
    command = commands.add_parser("backup")
    command.add_argument("root", type=Path)
    command.add_argument("destination", type=Path)
    command.add_argument("--anchors", type=Path)
    command = commands.add_parser("restore")
    command.add_argument("snapshot", type=Path)
    command.add_argument("destination", type=Path)
    command.add_argument("--origin", type=Path, required=True)
    command.add_argument("--anchors", type=Path, required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "restore":
        result = restore(args.snapshot, args.destination, anchors=args.anchors, origin=args.origin)
    elif args.command == "backup":
        with Refinery.open(args.root, anchors=args.anchors) as refinery:
            result = backup(refinery, args.destination)
    else:
        with Refinery.open(args.root, anchors=args.anchors) as refinery:
            if args.command == "inspect":
                result = refinery.inspect()
            elif args.command == "adopt":
                result = refinery.adopt(args.root_request, reason=args.reason)
            elif args.command == "import-l5":
                result = refinery.import_l5_archive(args.archive)
            elif args.command == "candidate":
                result = refinery.create_candidate(args.name, _reference(args.proposal))
            elif args.command == "import-candidate":
                result = refinery.import_candidate(args.name, _reference(args.proposal),
                                                   args.source_repo, args.source_commit)
            elif args.command == "redeploy-candidate":
                result = refinery.create_redeploy_candidate(args.name, args.target_release)
            elif args.command == "prepare":
                result = refinery.prepare(args.request, args.candidate, mode=args.mode)
            elif args.command == "evidence":
                result = refinery.make_evidence(args.request)
            elif args.command == "authorize":
                result = refinery.authorize(args.request, reason=args.reason)
            elif args.command == "promote":
                result = refinery.promote(args.request)
            elif args.command == "reconcile":
                result = refinery.reconcile(args.operation)
            elif args.command == "abandon":
                result = refinery.abandon(args.operation, reason=args.reason)
            elif args.command == "activate":
                result = refinery.activate(args.release)
            elif args.command == "activate-root":
                result = refinery.activate_root()
            elif args.command == "execute":
                events = canonical.decode_canonical(args.events.read_bytes())
                if type(events) is not list:
                    raise ValueError("execution input must be a canonical JSON array")
                result = refinery.execute(events)
            elif args.command == "revoke":
                result = refinery.revoke(_reference(args.reference), reason=args.reason)
            elif args.command == "export-candidate":
                result = refinery.export_candidate(args.name, args.destination)
            else:
                raise AssertionError(f"unhandled command {args.command!r}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

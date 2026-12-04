"""Binding subcommands of the L1 JSON CLI."""

from .audit import certify
from .controls import NAMES
from .datasets import PLAN
from .epoch import EPOCH, register_epoch
from .protocol import access_dataset, evaluate_control, evaluate_predictions, recover_interrupted


def _summary(store, ref):
    report = store.artifacts.read_json(ref)
    return {"receipt": ref.to_dict(), **{k: report[k] for k in (
        "run_id", "mode", "pass", "correct", "scored", "total", "counts", "cost",
    )}}


def add_commands(top, ref_arg):
    group = top.group("binding", "frozen bounded binding evaluator (single trusted local process, containment none)")
    group.leaf("certify", lambda a, s: certify(), "rerun oracle agreement (no candidate)", store=False)
    group.leaf("register", lambda a, s: register_epoch(s), "register or check the immutable evaluator epoch")
    group.leaf("inspect", lambda a, s: s.plane.epoch(EPOCH), "inspect the stored epoch, including retired epochs")

    def dataset(args, store):
        ref = access_dataset(store, args.partition, args.nominee)
        return store.artifacts.read_json(ref) if args.binding_command == "read" else ref

    for name in ("dataset", "read"):
        p = group.leaf(name, dataset, "obtain the fixed dataset reference or its verified events; confirmation spends exposure")
        p.add_argument("partition", choices=("development",))
        p.add_argument("--nominee", type=ref_arg, metavar="REF|@FILE")
    p = group.leaf("control", lambda a, s: _summary(s, evaluate_control(s, a.name, key=a.key)),
                   "score a labelled development-only test control", write=True)
    p.add_argument("name", choices=NAMES)
    p = group.leaf("predictions", lambda a, s: _summary(s, evaluate_predictions(
        s, a.package, a.input, partition=a.partition, key=a.key)),
        "score an untrusted prediction artifact (not saved-model execution evidence)", write=True)
    p.add_argument("partition", choices=tuple(PLAN))
    p.add_argument("--package", type=ref_arg, required=True, metavar="REF|@FILE")
    p.add_argument("--input", type=ref_arg, required=True, metavar="REF|@FILE")
    p = group.leaf("recover", lambda a, s: _summary(s, recover_interrupted(s, a.run_id, reason=a.reason)),
                   "censor an interrupted worker or finish publishing its existing receipt; never re-execute")
    p.add_argument("run_id")
    p.add_argument("--reason", required=True)

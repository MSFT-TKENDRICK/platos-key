"""The ``cognitive-core`` command line: a thin, scriptable surface over :class:`ExperimentStore`.

Contract (the part scripts may rely on):

* One JSON document per invocation. Success: ``{"ok": true, "result": ...}`` on stdout, exit 0.
  A verification that finds problems prints ``{"ok": false, "result": <report>}`` on stdout, exit 4.
  Any other failure prints ``{"ok": false, "error": {"type", "message"}}`` on stderr.
* Exit codes: 0 success, 2 usage error, 3 domain error (a rejected command, a missing record, a bad argument),
  4 integrity failure (tampered ledger, corrupt or missing-bytes artifact, diverged projection).
* Structured arguments are strict JSON, decoded with the canonical decoder (no duplicate keys, floats or NaN).
  ``@path`` reads the value from a file. Global options come before the subcommand.
* Every write needs ``-k/--idempotency-key``. Re-running with the same key and the same request returns the
  original event with ``"replayed": true``. ``-k auto`` generates ``auto:<uuid4>`` and echoes it; an auto key is
  only a retry key if the caller saves it, because a repeated ``-k auto`` is a new request.

Trust profile: a single trusted local process, containment none. This is a convenience wrapper around a local
directory, not a sandbox and not a security boundary.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import os
import sqlite3
import sys
import uuid
from pathlib import Path
from typing import Any, Callable, NoReturn

from . import __version__, canonical
from .artifacts import CANONICAL_JSON_MEDIA_TYPE, ArtifactIntegrityError, ArtifactRef
from .binding.commands import add_commands as add_binding_commands
from .compiled.commands import add_commands as add_core_commands
from .broker.commands import add_commands as add_lab_commands
from .errors import CognitiveCoreError, InvalidPayload, InvalidQuery, LedgerError, LedgerIntegrityError, ProjectionDivergence, SubjectNotFound
from .ledger import AppendResult, Head
from .lifecycle import OUTCOMES, CommandResult
from .store import ExperimentStore, backup_store
from .trust import TRUST_PROFILE

STORE_ENV = "COGNITIVE_CORE_STORE"
EXIT_OK, EXIT_USAGE, EXIT_DOMAIN, EXIT_INTEGRITY = 0, 2, 3, 4
TRUST_NOTE = "single trusted local process, containment none; this is not a sandbox and not a security boundary"


class VerificationFailed(Exception):
    """A verification ran to completion and found problems; carries the report so it can be printed."""

    def __init__(self, report: dict[str, Any]) -> None:
        super().__init__("verification failed")
        self.report = report


class UsageError(Exception):
    """The command line itself was malformed. Carries the usage line of the (sub)command that rejected it."""

    def __init__(self, message: str, usage: str) -> None:
        super().__init__(message)
        self.usage = usage


class _Parser(argparse.ArgumentParser):
    """argparse prints text and exits on a usage error; here it raises, so every failure is typed JSON.
    Sub-parsers are created with ``type(self)``, so the whole tree behaves the same. ``--help`` and
    ``--version`` still print and exit 0."""

    def error(self, message: str) -> NoReturn:
        raise UsageError(message, self.format_usage().strip())


# --- argument parsing helpers --------------------------------------------------------------------


def json_arg(text: str) -> Any:
    """Strict JSON from the command line; ``@path`` reads the document from a file."""
    if text.startswith("@"):
        try:
            data = Path(text[1:]).read_bytes()
        except OSError as exc:
            raise InvalidPayload(f"cannot read {text[1:]}: {exc}") from exc
    else:
        data = text.encode("utf-8", errors="surrogateescape")
    return canonical.decode(data)


def ref_arg(text: str) -> ArtifactRef:
    return ArtifactRef.from_dict(json_arg(text))


def refs_arg(text: str) -> dict[str, ArtifactRef]:
    value = json_arg(text)
    if type(value) is not dict:
        raise InvalidPayload("expected an object mapping names to artifact references")
    return {name: ArtifactRef.from_dict(ref) for name, ref in value.items()}


def head_arg(text: str) -> Head:
    seq, _, digest = text.partition(":")
    if not seq.isdigit() or len(digest) != 64:
        raise InvalidQuery("--expect-head must look like SEQ:SHA256HEX")
    return Head(int(seq), digest)


def idempotency_key(text: str) -> str:
    return f"auto:{uuid.uuid4()}" if text == "auto" else text


def non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return value


def _bindings(pairs: list[str] | None) -> dict[str, str]:
    bindings: dict[str, str] = {}
    for pair in pairs or []:
        role, separator, entity = pair.partition("=")
        if not separator or not role or not entity:
            raise InvalidQuery(f"--bind expects ROLE=ENTITY_ID, got {pair!r}")
        bindings[role] = entity
    return bindings


# --- rendering -----------------------------------------------------------------------------------


def render(value: Any) -> Any:
    if isinstance(value, CommandResult):
        out = {"event": value.event.to_dict(), "replayed": value.replayed, "subject": render(value.subject), "run_id": value.run_id}
        return {k: v for k, v in out.items() if v is not None}
    if isinstance(value, AppendResult):
        return {"event": value.event.to_dict(), "replayed": value.replayed}
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: render(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (list, tuple)):
        return [render(item) for item in value]
    if isinstance(value, dict):
        return {key: render(item) for key, item in value.items()}
    return value


def emit(stream: Any, document: dict[str, Any], pretty: bool) -> None:
    text = json.dumps(document, sort_keys=True, ensure_ascii=True, indent=2 if pretty else None, separators=None if pretty else (",", ":"))
    stream.write(text + "\n")
    stream.flush()


# --- command implementations ---------------------------------------------------------------------
# Each takes (args, store) and returns something ``render`` understands. ``init``, ``restore`` and the other
# commands flagged ``store=False`` are given ``store=None``.


def _write(args: argparse.Namespace, result: Any) -> dict[str, Any]:
    rendered = render(result)
    rendered["idempotency_key"] = args.key
    return rendered


def _head(store: ExperimentStore) -> dict[str, Any]:
    head = store.ledger.head()
    return {"seq": head.seq, "event_hash": head.event_hash}


def cmd_init(args: argparse.Namespace, store: None) -> Any:
    with ExperimentStore.init(_require_root(args), store_id=args.store_id) as created:
        return _describe(created)


def _describe(store: ExperimentStore) -> dict[str, Any]:
    meta = store.ledger.meta()
    return {
        "root": str(store.root), "store_id": meta["store_id"], "trust_profile": store.manifest["trust_profile"],
        "trust_note": TRUST_NOTE, "canonical_version": meta["canonical_version"], "ledger_format": meta["ledger_format"],
        "created_at": meta["created_at"], "ledger_head": _head(store),
    }


def cmd_info(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _describe(store) | {
        "counts": {"epochs": len(store.plane.epochs()), "runs": len(store.plane.runs()), "requirements": len(store.plane.requirements())},
        "projection": store.graph.status().to_dict(),
    }


def cmd_artifact_put(args: argparse.Namespace, store: ExperimentStore) -> Any:
    if args.json is not None:
        ref = store.artifacts.put_json(json_arg(args.json), schema=args.schema) if args.media_type is None else store.artifacts.put(
            canonical.encode(json_arg(args.json)), args.media_type, args.schema
        )
    else:
        data = Path(args.file).read_bytes() if args.file is not None else sys.stdin.buffer.read()
        ref = store.artifacts.put(data, args.media_type or "application/octet-stream", args.schema)
    return {"ref": ref.to_dict()}


def cmd_artifact_get(args: argparse.Namespace, store: ExperimentStore) -> Any:
    ref = ref_arg(args.ref)
    data = store.artifacts.read(ref)  # verifies length and digest before a byte reaches the output file
    output = Path(args.output)
    if output.exists():
        raise InvalidPayload(f"{output} already exists; refusing to overwrite it")
    staged = output.with_name(f"{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        staged.write_bytes(data)
        os.replace(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return {"ref": ref.to_dict(), "output": str(output), "bytes": len(data)}


def cmd_artifact_verify(args: argparse.Namespace, store: ExperimentStore) -> Any:
    if args.all:
        problems = store.artifacts.verify_all()
        report = {
            "ok": not problems, "checked": sum(1 for _ in store.artifacts.digests()),
            "problems": [{"digest": p.digest, "reason": p.reason} for p in problems],
        }
        if problems:
            raise VerificationFailed(report)
        return report
    ref = ref_arg(args.ref)
    store.artifacts.verify(ref)
    return {"ok": True, "ref": ref.to_dict()}


def cmd_epoch_open(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.plane.open_epoch(
        args.lineage, refs_arg(args.components), authorized_by=args.authorized_by, idempotency_key=args.key))


def cmd_epoch_succeed(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.plane.succeed_epoch(
        args.epoch_id, refs_arg(args.components), expected_version=args.expected_version, authorized_by=args.authorized_by,
        reason=args.reason, idempotency_key=args.key))


def cmd_requirement_define(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.plane.define_requirement(
        args.requirement_id, title=args.title, criteria=json_arg(args.criteria), tests=json_arg(args.tests),
        authorized_by=args.authorized_by, idempotency_key=args.key))


def cmd_requirement_amend(args: argparse.Namespace, store: ExperimentStore) -> Any:
    failing = json_arg(args.failing_test)
    if type(failing) is dict and "evidence" in failing:
        failing = {**failing, "evidence": ArtifactRef.from_dict(failing["evidence"])}
    return _write(args, store.plane.amend_requirement(
        args.requirement_id, expected_version=args.expected_version, add_criteria=json_arg(args.add_criteria),
        add_tests=json_arg(args.add_tests), trigger=json_arg(args.trigger), failing_test=failing, rationale=args.rationale,
        authorized_by=args.authorized_by, idempotency_key=args.key))


def cmd_requirement_show(args: argparse.Namespace, store: ExperimentStore) -> Any:
    view = store.plane.requirement(args.requirement_id)
    return view if args.version is None else view.at_version(args.version)


def cmd_run_propose(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.plane.propose_run(
        ref_arg(args.spec), args.epoch, idempotency_key=args.key, campaign_id=args.campaign_id, iteration=args.iteration))


def cmd_run_allocate(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.plane.allocate_run(
        args.run_id, expected_version=args.expected_version, allocation=json_arg(args.allocation), idempotency_key=args.key))


def cmd_run_start_attempt(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.plane.start_attempt(
        args.run_id, expected_version=args.expected_version, retry_reason=args.retry_reason, idempotency_key=args.key))


def cmd_run_finish_attempt(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.plane.finish_attempt(
        args.run_id, expected_version=args.expected_version, attempt_number=args.attempt_number, outcome=args.outcome,
        cost=json_arg(args.cost), result=None if args.result is None else ref_arg(args.result),
        failure=None if args.failure is None else json_arg(args.failure), idempotency_key=args.key))


def cmd_run_finish(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.plane.finish_run(args.run_id, expected_version=args.expected_version, idempotency_key=args.key))


def cmd_run_cancel(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.plane.cancel_run(
        args.run_id, expected_version=args.expected_version, reason=args.reason, idempotency_key=args.key))


def cmd_run_invalidate(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.plane.invalidate_run(
        args.run_id, expected_version=args.expected_version, reason=args.reason, authority=args.authority, idempotency_key=args.key))


def cmd_entity_declare(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.graph.declare_entity(
        args.entity_id, args.entity_kind, artifact=None if args.artifact is None else ref_arg(args.artifact),
        attributes=None if args.attributes is None else json_arg(args.attributes), idempotency_key=args.key))


def cmd_relation_assert(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.graph.assert_relation(
        args.relation_id, args.relation_kind, json_arg(args.incidences),
        attributes=None if args.attributes is None else json_arg(args.attributes), caused_by=args.caused_by or (),
        idempotency_key=args.key))


def cmd_assertion_make(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.graph.make_assertion(
        args.assertion_id, args.subject_id, args.predicate, object_entity=args.object_entity,
        value=None if args.value is None else json_arg(args.value),
        evidence=None if args.evidence is None else ref_arg(args.evidence), status=args.status,
        caused_by=args.caused_by or (), idempotency_key=args.key))


def cmd_retract(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _write(args, store.graph.retract(args.event_id, reason=args.reason, authority=args.authority, idempotency_key=args.key))


def cmd_lever_ensure_null(args: argparse.Namespace, store: ExperimentStore) -> Any:
    entity_id, ref = store.graph.ensure_null_lever_snapshot()
    return {"entity_id": entity_id, "ref": ref.to_dict()}


def cmd_ledger_head(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _head(store)


def cmd_ledger_log(args: argparse.Namespace, store: ExperimentStore) -> Any:
    events = store.ledger.events(after=args.after, until=args.until)
    return [event.to_dict() for event in (events if args.limit is None else itertools.islice(events, args.limit))]


def cmd_ledger_event(args: argparse.Namespace, store: ExperimentStore) -> Any:
    event = store.ledger.event(args.seq)
    if event is None:
        raise SubjectNotFound(f"no event with seq {args.seq}")
    return event.to_dict()


def _checked(report: Any) -> Any:
    result = report.to_dict()
    if not report.ok:
        raise VerificationFailed(result)
    return result


def cmd_ledger_verify(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _checked(store.ledger.verify(None if args.expect_head is None else head_arg(args.expect_head)))


def cmd_store_verify(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _checked(store.verify(None if args.expect_head is None else head_arg(args.expect_head)))


def cmd_store_backup(args: argparse.Namespace, store: ExperimentStore) -> Any:
    root = store.root
    store.close()
    return backup_store(root, args.destination)


def cmd_store_restore(args: argparse.Namespace, store: None) -> Any:
    return backup_store(args.source, args.destination)


def _query(args: argparse.Namespace) -> dict[str, Any]:
    return {"as_of": args.as_of, "view": args.view, "include_superseded": args.include_superseded}


def cmd_graph_status(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return store.graph.status()


def cmd_graph_sync(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return store.graph.sync()


def cmd_graph_rebuild(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return store.graph.rebuild()


def cmd_graph_verify(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return _checked(store.graph.verify())


def cmd_graph_snapshot(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return store.graph.snapshot(**_query(args))


def cmd_graph_entity(args: argparse.Namespace, store: ExperimentStore) -> Any:
    found = store.graph.entity(args.entity_id, **_query(args))
    if found is None:
        raise SubjectNotFound(f"entity {args.entity_id!r} is not in this view")
    return found


def cmd_graph_relation(args: argparse.Namespace, store: ExperimentStore) -> Any:
    found = store.graph.relation(args.relation_id, **_query(args))
    if found is None:
        raise SubjectNotFound(f"relation {args.relation_id!r} is not in this view")
    return found


def cmd_graph_find(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return store.graph.find_relations(args.kind, bindings=_bindings(args.bind), **_query(args))


def cmd_graph_assertions(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return store.graph.assertions(args.subject, args.predicate, **_query(args))


def cmd_graph_provenance(args: argparse.Namespace, store: ExperimentStore) -> Any:
    return store.graph.provenance(args.entity_id, direction=args.direction, **_query(args))


def cmd_graph_export(args: argparse.Namespace, store: ExperimentStore) -> Any:
    snapshot = store.graph.snapshot(**_query(args))
    meta = store.ledger.meta()
    document = canonical.encode({
        "format": "cognitive-core-graph-export", "format_version": 1, "store_id": meta["store_id"],
        "trust_profile": store.manifest["trust_profile"], "ledger_head": _head(store), "snapshot": snapshot.to_dict(),
    })
    output = Path(args.output)
    if output.exists():
        raise InvalidPayload(f"{output} already exists; refusing to overwrite it")
    staged = output.with_name(f"{output.name}.{uuid.uuid4().hex}.tmp")
    try:
        staged.write_bytes(document)
        os.replace(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return {"output": str(output), "bytes": len(document), "sha256": canonical.sha256_hex(document), "snapshot_digest": snapshot.digest}


# --- parser --------------------------------------------------------------------------------------


Handler = Callable[[argparse.Namespace, Any], Any]


class _Builder:
    def __init__(self, subparsers: Any) -> None:
        self.subparsers = subparsers

    def leaf(self, name: str, handler: Handler, help: str, *, write: bool = False, store: bool = True) -> argparse.ArgumentParser:
        parser = self.subparsers.add_parser(name, help=help, description=help)
        parser.set_defaults(handler=handler, needs_store=store)
        if write:
            parser.add_argument("-k", "--idempotency-key", dest="key", required=True, type=idempotency_key, metavar="KEY",
                                help="retry key; 'auto' generates and echoes one (not retry-safe unless saved)")
        return parser

    def group(self, name: str, help: str) -> "_Builder":
        parser = self.subparsers.add_parser(name, help=help, description=help)
        return _Builder(parser.add_subparsers(dest=f"{name}_command", metavar="COMMAND", required=True))


def _view_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--as-of", type=int, default=None, metavar="SEQ", help="ledger sequence to read the graph as of")
    parser.add_argument("--view", choices=("believed", "corrected"), default="believed",
                        help="believed = what was known at that point; corrected = with later supersession applied")
    parser.add_argument("--include-superseded", action="store_true", help="include superseded relations and assertions")


def build_parser() -> argparse.ArgumentParser:
    root = _Parser(
        prog="cognitive-core",
        description="Durable control ledger, content-addressed artifacts, hypergraph projection and requirements. "
        f"Trust profile: {TRUST_NOTE}.",
    )
    root.add_argument("--store", metavar="DIR", default=None, help=f"store directory (default: ${STORE_ENV})")
    root.add_argument("--pretty", action="store_true", help="indent the JSON output")
    root.add_argument("--version", action="version", version=f"cognitive-core {__version__}")
    top = _Builder(root.add_subparsers(dest="command", metavar="COMMAND", required=True))
    add_binding_commands(top, ref_arg)
    add_core_commands(top, ref_arg, json_arg)
    add_lab_commands(top, ref_arg, json_arg)

    p = top.leaf("init", cmd_init, "create a new empty store at --store", store=False)
    p.add_argument("--store-id", default=None, help="stable store identity (default: a random UUID)")
    top.leaf("info", cmd_info, "store identity, trust profile, ledger head, projection status and record counts")

    artifact = top.group("artifact", "content-addressed artifacts")
    p = artifact.leaf("put", cmd_artifact_put, "store bytes and print the artifact reference")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", metavar="PATH")
    source.add_argument("--json", metavar="JSON|@FILE", help="a strict JSON value, stored in canonical form")
    source.add_argument("--stdin", action="store_true")
    p.add_argument("--media-type", default=None, help=f"default: {CANONICAL_JSON_MEDIA_TYPE} for --json, else application/octet-stream")
    p.add_argument("--schema", default=None, metavar="NAME/VERSION")
    p = artifact.leaf("get", cmd_artifact_get, "write a verified artifact to a new file")
    p.add_argument("--ref", required=True, metavar="JSON|@FILE")
    p.add_argument("--output", required=True, metavar="PATH")
    p = artifact.leaf("verify", cmd_artifact_verify, "verify one artifact or every stored object")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--ref", metavar="JSON|@FILE")
    target.add_argument("--all", action="store_true")

    epoch = top.group("epoch", "immutable scientific epochs")
    p = epoch.leaf("open", cmd_epoch_open, "open the first epoch of a lineage", write=True)
    p.add_argument("--lineage", required=True)
    p.add_argument("--components", required=True, metavar="JSON|@FILE", help="spec, oracle, evaluator, generator, decision_rule refs")
    p.add_argument("--authorized-by", required=True)
    p = epoch.leaf("succeed", cmd_epoch_succeed, "freeze a changed scientific scope as the next epoch", write=True)
    p.add_argument("epoch_id")
    p.add_argument("--components", required=True, metavar="JSON|@FILE")
    p.add_argument("--expected-version", required=True, type=int)
    p.add_argument("--authorized-by", required=True)
    p.add_argument("--reason", required=True)
    p = epoch.leaf("show", lambda a, s: s.plane.epoch(a.epoch_id), "show one epoch")
    p.add_argument("epoch_id")
    epoch.leaf("list", lambda a, s: s.plane.epochs(), "list epochs")

    req = top.group("requirement", "versioned engineering requirements")
    p = req.leaf("define", cmd_requirement_define, "define a requirement", write=True)
    p.add_argument("requirement_id")
    p.add_argument("--title", required=True)
    p.add_argument("--criteria", required=True, metavar="JSON|@FILE", help='[{"id", "text", "scope"?}]')
    p.add_argument("--tests", required=True, metavar="JSON|@FILE", help='[{"id", "text"}]')
    p.add_argument("--authorized-by", required=True)
    p = req.leaf("amend", cmd_requirement_amend, "add criteria or tests after an engineering defect", write=True)
    p.add_argument("requirement_id")
    p.add_argument("--expected-version", required=True, type=int)
    p.add_argument("--add-criteria", default="[]", metavar="JSON|@FILE")
    p.add_argument("--add-tests", default="[]", metavar="JSON|@FILE")
    p.add_argument("--trigger", required=True, metavar="JSON|@FILE", help='{"kind", "description"}')
    p.add_argument("--failing-test", required=True, metavar="JSON|@FILE", help='{"test_id", "evidence": <artifact ref>}')
    p.add_argument("--rationale", required=True)
    p.add_argument("--authorized-by", required=True)
    p = req.leaf("show", cmd_requirement_show, "show a requirement, optionally as of an earlier version")
    p.add_argument("requirement_id")
    p.add_argument("--version", type=int, default=None)
    req.leaf("list", lambda a, s: s.plane.requirements(), "list requirements")

    run = top.group("run", "run occurrences, attempts, costs and campaigns")
    p = run.leaf("propose", cmd_run_propose, "propose a run of a spec under an active epoch", write=True)
    p.add_argument("--spec", required=True, metavar="JSON|@FILE")
    p.add_argument("--epoch", required=True)
    p.add_argument("--campaign-id", default=None)
    p.add_argument("--iteration", type=int, default=None)
    p = run.leaf("allocate", cmd_run_allocate, "record the allocation for a proposed run", write=True)
    p.add_argument("run_id")
    p.add_argument("--expected-version", required=True, type=int)
    p.add_argument("--allocation", required=True, metavar="JSON|@FILE")
    p = run.leaf("start-attempt", cmd_run_start_attempt, "start an attempt (a retry needs a reason)", write=True)
    p.add_argument("run_id")
    p.add_argument("--expected-version", required=True, type=int)
    p.add_argument("--retry-reason", default=None)
    p = run.leaf("finish-attempt", cmd_run_finish_attempt, "record an attempt's outcome and cost", write=True)
    p.add_argument("run_id")
    p.add_argument("--expected-version", required=True, type=int)
    p.add_argument("--attempt-number", required=True, type=int)
    p.add_argument("--outcome", required=True, choices=OUTCOMES)
    p.add_argument("--cost", required=True, metavar="JSON|@FILE", help='integer counters, e.g. {"wall_ms": 40}')
    p.add_argument("--result", default=None, metavar="JSON|@FILE")
    p.add_argument("--failure", default=None, metavar="JSON|@FILE", help='{"code", "message"}')
    p = run.leaf("finish", cmd_run_finish, "close a run after its last attempt", write=True)
    p.add_argument("run_id")
    p.add_argument("--expected-version", required=True, type=int)
    p = run.leaf("cancel", cmd_run_cancel, "cancel a run that has not started", write=True)
    p.add_argument("run_id")
    p.add_argument("--expected-version", required=True, type=int)
    p.add_argument("--reason", required=True)
    p = run.leaf("invalidate", cmd_run_invalidate, "invalidate a finished run (the original result stays recorded)", write=True)
    p.add_argument("run_id")
    p.add_argument("--expected-version", required=True, type=int)
    p.add_argument("--reason", required=True)
    p.add_argument("--authority", required=True)
    p = run.leaf("show", lambda a, s: s.plane.run(a.run_id), "show one run")
    p.add_argument("run_id")
    p = run.leaf("list", lambda a, s: s.plane.runs(campaign_id=a.campaign), "list runs")
    p.add_argument("--campaign", default=None)
    p = run.leaf("attempts", lambda a, s: s.plane.attempts(a.run_id), "list a run's attempts")
    p.add_argument("run_id")
    p = run.leaf("campaign", lambda a, s: s.plane.campaign(a.campaign_id), "summarise a campaign: iterations, failures, costs")
    p.add_argument("campaign_id")

    entity = top.group("entity", "graph entities")
    p = entity.leaf("declare", cmd_entity_declare, "declare an entity", write=True)
    p.add_argument("entity_id")
    p.add_argument("entity_kind")
    p.add_argument("--artifact", default=None, metavar="JSON|@FILE")
    p.add_argument("--attributes", default=None, metavar="JSON|@FILE")
    relation = top.group("relation", "graph relations")
    p = relation.leaf("assert", cmd_relation_assert, "assert a relation over role-labelled incidences", write=True)
    p.add_argument("relation_id")
    p.add_argument("relation_kind")
    p.add_argument("--incidences", required=True, metavar="JSON|@FILE", help='[["in"|"out", role, entity_id], ...]')
    p.add_argument("--attributes", default=None, metavar="JSON|@FILE")
    p.add_argument("--caused-by", action="append", default=None, metavar="EVENT_ID")
    assertion = top.group("assertion", "graph assertions")
    p = assertion.leaf("make", cmd_assertion_make, "make an assertion about an entity", write=True)
    p.add_argument("assertion_id")
    p.add_argument("subject_id")
    p.add_argument("predicate")
    p.add_argument("--object-entity", default=None)
    p.add_argument("--value", default=None, metavar="JSON|@FILE")
    p.add_argument("--evidence", default=None, metavar="JSON|@FILE")
    p.add_argument("--status", choices=("asserted", "observed", "hypothesis"), default="asserted")
    p.add_argument("--caused-by", action="append", default=None, metavar="EVENT_ID")
    p = top.leaf("retract", cmd_retract, "supersede a relation or assertion event without deleting it", write=True)
    p.add_argument("event_id")
    p.add_argument("--reason", required=True)
    p.add_argument("--authority", required=True)
    lever = top.group("lever", "lever snapshots")
    lever.leaf("ensure-null", cmd_lever_ensure_null, "declare the digested null lever snapshot (idempotent)")

    ledger = top.group("ledger", "the append-only ledger")
    ledger.leaf("head", cmd_ledger_head, "print the head sequence number and hash")
    p = ledger.leaf("log", cmd_ledger_log, "list events after a sequence number")
    p.add_argument("--after", type=int, default=0)
    p.add_argument("--until", type=int, default=None)
    p.add_argument("--limit", type=non_negative_int, default=None)
    p = ledger.leaf("event", cmd_ledger_event, "show one event")
    p.add_argument("seq", type=int)
    p = ledger.leaf("verify", cmd_ledger_verify, "verify the hash chain, guards and subject state")
    p.add_argument("--expect-head", default=None, metavar="SEQ:HASH", help="a head recorded earlier; detects truncation and rewrites")

    graph = top.group("graph", "the rebuildable hypergraph projection")
    graph.leaf("status", cmd_graph_status, "projection watermark, version and lag")
    graph.leaf("sync", cmd_graph_sync, "apply new ledger events to the projection")
    graph.leaf("rebuild", cmd_graph_rebuild, "drop the projection and replay the ledger")
    graph.leaf("verify", cmd_graph_verify, "check the projection against a fresh replay")
    _view_options(graph.leaf("snapshot", cmd_graph_snapshot, "entities, relations and assertions as of a ledger prefix"))
    p = graph.leaf("entity", cmd_graph_entity, "show one entity")
    p.add_argument("entity_id")
    _view_options(p)
    p = graph.leaf("relation", cmd_graph_relation, "show one relation")
    p.add_argument("relation_id")
    _view_options(p)
    p = graph.leaf("find", cmd_graph_find, "find relations of a kind whose roles are bound to given entities")
    p.add_argument("kind")
    p.add_argument("--bind", action="append", metavar="ROLE=ENTITY_ID")
    _view_options(p)
    p = graph.leaf("assertions", cmd_graph_assertions, "list assertions")
    p.add_argument("--subject", default=None)
    p.add_argument("--predicate", default=None)
    _view_options(p)
    p = graph.leaf("provenance", cmd_graph_provenance, "what an entity was derived from (up) or fed into (down)")
    p.add_argument("entity_id")
    p.add_argument("--direction", choices=("up", "down"), default="up")
    _view_options(p)
    p = graph.leaf("export", cmd_graph_export, "write a canonical snapshot document to a new file")
    p.add_argument("--output", required=True, metavar="PATH")
    _view_options(p)

    store = top.group("store", "whole-store operations")
    p = store.leaf("verify", cmd_store_verify, "verify the ledger and every artifact it references")
    p.add_argument("--expect-head", default=None, metavar="SEQ:HASH")
    p = store.leaf("backup", cmd_store_backup, "copy the store to a new directory, publishing it only if it verifies")
    p.add_argument("destination")
    p = store.leaf("restore", cmd_store_restore, "restore a backup into a new directory (verified like a backup)", store=False)
    p.add_argument("source")
    p.add_argument("destination")
    return root


# --- entry point ---------------------------------------------------------------------------------


def _require_root(args: argparse.Namespace) -> str:
    root = args.store or os.environ.get(STORE_ENV)
    if not root:
        raise LedgerError(f"no store given: pass --store DIR or set {STORE_ENV}")
    return root


def _error(exc: BaseException) -> dict[str, Any]:
    return {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except UsageError as exc:  # --pretty is not known yet when parsing fails, so the error is compact JSON
        error = _error(exc)
        error["error"]["usage"] = exc.usage
        emit(sys.stderr, error, False)
        return EXIT_USAGE
    except CognitiveCoreError as exc:  # an argument type function rejected its value (e.g. an unreadable @file)
        emit(sys.stderr, _error(exc), False)
        return EXIT_USAGE
    except SystemExit as exc:  # --help and --version
        return exc.code if isinstance(exc.code, int) else (EXIT_OK if exc.code is None else EXIT_USAGE)
    store: ExperimentStore | None = None
    try:
        if args.needs_store:
            store = ExperimentStore.open(_require_root(args))
        result = render(args.handler(args, store))
    except VerificationFailed as failed:
        emit(sys.stdout, {"ok": False, "result": failed.report}, args.pretty)
        return EXIT_INTEGRITY
    except (LedgerIntegrityError, ArtifactIntegrityError, ProjectionDivergence) as exc:
        emit(sys.stderr, _error(exc), args.pretty)
        return EXIT_INTEGRITY
    except sqlite3.OperationalError as exc:  # locked or unreadable right now: an operational failure, not proof of tampering
        emit(sys.stderr, _error(exc), args.pretty)
        return EXIT_DOMAIN
    except sqlite3.DatabaseError as exc:  # e.g. "file is not a database"
        emit(sys.stderr, _error(exc), args.pretty)
        return EXIT_INTEGRITY
    except (CognitiveCoreError, OSError) as exc:
        emit(sys.stderr, _error(exc), args.pretty)
        return EXIT_DOMAIN
    finally:
        if store is not None:
            store.close()
    emit(sys.stdout, {"ok": True, "result": result}, args.pretty)
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

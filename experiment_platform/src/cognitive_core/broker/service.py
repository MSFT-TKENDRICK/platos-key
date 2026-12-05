"""Local engineering-release API; numeric data only, no contender code execution."""

from __future__ import annotations

from functools import partial
from pathlib import Path

from .. import canonical
from ..artifacts import ArtifactRef
from ..binding.epoch import EPOCH, register_epoch
from ..binding.protocol import evaluate_runner
from ..compiled.adapter import predict
from ..compiled.package import _environment, _sources, measure, open_core
from ..errors import GuardViolation, IdempotencyConflict
from ..store import ExperimentStore
from ..trust import trust_profile
from .events import live, sid
from .git import GitRepository, closure

POLICY = {"schema": "lab.engineering-verification/1", "profile": "single-trusted-local-process",
          "containment": "none", "claim": "one integrated engineering verification, not hill-climbing or replication",
          "confirmation": "binding-v1 one nominee / one occurrence including failed and censored executions",
          "integration": "whole-tree", "reuse": "identical whole tree and closure only; fresh integration check",
          "release_target": "broker-owned local lab only", "remote_protected_release": "unsupported"}


def _refs(doc):
    return [ArtifactRef.from_dict(value) for value in doc.values()
            if type(value) is dict and {"algorithm", "digest", "length", "media_type"} <= value.keys()]


class Lab:
    def __init__(self, root: Path, store: ExperimentStore):
        self.root, self.store = Path(root).resolve(), store
        self.repo = GitRepository(self.root)
        enrolled = self.record("state").data
        if enrolled["repo"] != self.repo.identity:
            raise GuardViolation("ledger and lab repository identities disagree")

    @classmethod
    def init(cls, root, *, storage, profile="single-trusted-local-process"):
        if profile != "single-trusted-local-process":
            raise GuardViolation("unsupported isolation profile; containment is none")
        if storage != "copy-allowed":
            raise GuardViolation("persistent lab metadata requires explicit copy-allowed storage; strict CoW is an export capability")
        root = Path(root).resolve()
        repo = GitRepository.create(root)
        with ExperimentStore.init(root / "store") as store:
            epoch = register_epoch(store)
            a = store.artifacts
            policy = a.put_json(POLICY, schema=POLICY["schema"])
            authority = a.put_json({"role": "local-release-authority", "principal": "explicit-local-operator",
                                    "trust": trust_profile(), "authentication": "none; trusted owner only"},
                                   schema="lab.authority/1")
            campaign = a.put_json({"name": "L4 integrated engineering verification", "store": store.manifest["store_id"],
                                   "epoch": epoch.artifact.to_dict(), "policy": policy.to_dict(),
                                   "new_replication_claim": False}, schema="lab.campaign/1")
            store.ledger.append("LabEnrolled", {
                "repo": repo.identity, "storage": storage, "policy": policy.to_dict(), "authority": authority.to_dict(),
                "campaign": campaign.to_dict(), "epoch": epoch.artifact.to_dict(),
                "confirmation_run": store.plane.run_id_for("binding:v1:confirmation:one-look"),
            }, command_key="lab:enroll")
        return cls.open(root)

    @classmethod
    def open(cls, root):
        root = Path(root).resolve()
        store = ExperimentStore.open(root / "store")
        try:
            return cls(root, store)
        except BaseException:
            store.close()
            raise

    def close(self):
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def record(self, kind, identity=""):
        result = self.store.ledger.subject(sid(kind, identity))
        if result is None:
            raise GuardViolation(f"missing lab {kind} {identity}")
        return result

    def _append(self, kind, payload, key):
        return self.store.ledger.append(kind, payload, command_key="lab:" + key, producer="local-broker/1")

    def inspect(self):
        state = self.record("state")
        return {**state.data, "version": state.version,
                "git_refs": {line.split()[1]: line.split()[0] for line in
                             self.repo.git("for-each-ref", "--format=%(objectname) %(refname)").decode().splitlines()},
                "completed_promotions": sum(e.kind == "LabCompleted" for e in self.store.ledger.events())}

    def _installed_loader(self):
        return _sources(self.store, ["cognitive_core.broker." + name for name in
                                    ("__init__", "git", "storage", "events", "service", "backup", "commands", "cleanup")])

    def _package_files(self, package):
        open_core(self.store, package)
        doc = self.store.artifacts.read_json(package)
        epoch = register_epoch(self.store)
        _, treatment = self.store.graph.ensure_null_lever_snapshot()
        return {"core.ir.json": self.store.artifacts.read(ArtifactRef.from_dict(doc["ir"])),
                "config.json": self.store.artifacts.read(ArtifactRef.from_dict(doc["config"])),
                "package.ref.json": canonical.encode(package.to_dict()),
                "runtime.ref.json": canonical.encode(doc["runner"]),
                "epoch.ref.json": canonical.encode(epoch.artifact.to_dict()),
                "treatment.ref.json": canonical.encode(treatment.to_dict())}

    def create_candidate(self, name, package, *, key, source=None):
        files = self._package_files(package)
        base = self.repo.resolve("refs/heads/main")
        old = self.store.ledger.subject(sid("candidate", name))
        if old is not None:
            base = old.data["base"]
        refs = [package, *_refs(self.store.artifacts.read_json(package))]
        self._append("LabCandidateRequested", {"name": name, "package": package.to_dict(), "base": base,
                                               "refs": [r.to_dict() for r in refs],
                                               "source": source or {"kind": "compiled-package"}}, key)
        if old is not None and old.state == "committed":
            return old.data
        branch = f"refs/heads/experiments/{name}"
        commit = self.repo.resolve(branch, missing=True)
        if commit is None:
            candidate = self.repo.candidate(name, files, base)
            commit = candidate["commit"]
        if self.repo.tree(commit) != files:
            raise GuardViolation("candidate branch differs from persisted source intent")
        data = {"name": name, "commit": commit, "tree": self.repo.tree_oid(commit), "branch": branch,
                "base": base, "package": package.to_dict(), "repo_id": self.repo.identity["repo_id"],
                "source": source or {"kind": "compiled-package"}}
        self._append("LabCandidateCommitted", data, key + ":commit")
        return data

    def import_candidate(self, name, source, commit, package, *, key):
        verified = self.repo.quarantine_tree(source, commit)
        if verified != self._package_files(package):
            raise GuardViolation("imported source/config/artifact references differ from compiled numeric package")
        return self.create_candidate(name, package, key=key,
                                     source={"kind": "quarantined-git", "commit": commit})

    def overlay_candidate(self, name, destination, *, allow_mount=False):
        from .storage import OverlayTree
        candidate = self._candidate(name)
        return OverlayTree(Path(destination), self.repo.tree(candidate["commit"]), allow_mount=allow_mount)

    def _candidate(self, name):
        candidate = self.record("candidate", name)
        if candidate.state != "committed":
            raise GuardViolation("uncommitted work is not a candidate")
        doc = candidate.data
        if self.repo.tree(doc["commit"]) != self._package_files(ArtifactRef.from_dict(doc["package"])):
            raise GuardViolation("candidate source/artifact closure changed")
        return doc

    def export_candidate(self, name, destination):
        candidate = self._candidate(name)
        return self.repo.export(candidate["commit"], Path(destination), self.record("state").data["storage"])

    def evaluate(self, name, *, key):
        candidate = self._candidate(name)
        return measure(self.store, ArtifactRef.from_dict(candidate["package"]), partition="development", key=key)

    def prepare(self, request, candidate, *, key):
        c = self._candidate(candidate)
        base = self.repo.resolve("refs/heads/main")
        if base != c["base"]:
            raise GuardViolation("candidate expected base is stale")
        self._append("LabIntegrationRequested", {"request": request, "candidate": candidate, "base": base}, key)
        existing = self.record("integration", request)
        if existing.state == "prepared":
            return existing.data
        files = self.repo.tree(c["commit"])
        loader = self._installed_loader()
        registry = {"schema": "lab.registry/1", "default": "binding-v1", "slots": {"binding-v1": c["package"]},
                    "loader": loader.to_dict(), "runtime": canonical.decode_canonical(files["runtime.ref.json"]),
                    "epoch": canonical.decode_canonical(files["epoch.ref.json"]),
                    "treatment": canonical.decode_canonical(files["treatment.ref.json"])}
        registry_ref = self.store.artifacts.put_json(registry, schema="lab.registry/1")
        files["registry.json"] = self.store.artifacts.read(registry_ref)
        branch = "refs/heads/integrations/" + request
        commit = self.repo.resolve(branch, missing=True)
        if commit is None:
            commit = self.repo.commit(files, base, "Integration " + request)
            self.repo.git("update-ref", "--stdin", data=f"create {branch} {commit}\n".encode())
        if self.repo.tree(commit) != files:
            raise GuardViolation("integration branch differs from prepared closure")
        refs = [registry_ref, loader, *register_epoch(self.store).components.values(),
                *_refs(registry), *_refs(self.store.artifacts.read_json(
            ArtifactRef.from_dict(c["package"]))), ArtifactRef.from_dict(c["package"])]
        data = {"request": request, "candidate": candidate, "commit": commit, "tree": self.repo.tree_oid(commit),
                "base": base, "package": c["package"], "registry": registry_ref.to_dict(),
                "refs": [r.to_dict() for r in refs], "closure": closure(files)}
        self._append("LabIntegration", data, key + ":prepared")
        self._load(data)
        return data

    def _load(self, integration):
        files = self.repo.tree(integration["commit"])
        if closure(files) != integration["closure"] or self.repo.tree_oid(integration["commit"]) != integration["tree"]:
            raise GuardViolation("whole integration tree changed")
        registry = canonical.decode_canonical(files["registry.json"])
        if files["registry.json"] != self.store.artifacts.read(ArtifactRef.from_dict(integration["registry"])):
            raise GuardViolation("registry artifact differs from Git loader routing")
        if (set(registry) != {"schema", "default", "slots", "loader", "runtime", "epoch", "treatment"}
                or registry["schema"] != "lab.registry/1" or registry["default"] != "binding-v1"
                or registry["slots"] != {"binding-v1": integration["package"]}
                or registry["loader"] != self._installed_loader().to_dict()
                or any(registry[k] != canonical.decode_canonical(files[f"{f}.ref.json"])
                       for k, f in (("runtime", "runtime"), ("epoch", "epoch"), ("treatment", "treatment")))):
            raise GuardViolation("registry routing or trusted installed loader differs from integration")
        package = ArtifactRef.from_dict(registry["slots"][registry["default"]])
        if {k: v for k, v in files.items() if k != "registry.json"} != self._package_files(package):
            raise GuardViolation("materialized source/runtime/config/epoch/treatment closure differs")
        for reference in integration["refs"]:
            self.store.artifacts.verify(ArtifactRef.from_dict(reference))
        return package, registry

    def _predict(self, integration, data, events):
        package, _ = self._load(integration)
        if self.store.artifacts.read(package) != data:
            raise GuardViolation("evaluator supplied a different numeric package")
        return predict(self.store, data, events)

    def confirm(self, request, *, key):
        if self.store.ledger.subject(sid("evidence", request)) is not None:
            raise GuardViolation("confirmation was consumed; no second look or retry")
        integration = self.record("integration", request).data
        state = self.record("state").data
        if state["pending"] or state["main"] != integration["base"] or self.repo.resolve("refs/heads/main") != integration["base"]:
            raise GuardViolation("confirmation requires current expected base and no unresolved intent")
        package, _ = self._load(integration)
        candidate = self._candidate(integration["candidate"])
        state = self.record("state").data
        adapter = self.store.artifacts.put_json({
            "repo": self.repo.identity, "candidate": candidate, "integration": integration,
            "environment": _environment(self.store).to_dict(), "policy": state["policy"],
            "authority": state["authority"], "campaign": state["campaign"],
            "loader": self._installed_loader().to_dict(),
        }, schema="lab.measurement-adapter/1")
        receipt = evaluate_runner(self.store, package, adapter, partial(self._predict, integration),
                                  partition="confirmation", key=key)
        report = self.store.artifacts.read_json(receipt)
        if not report["pass"]:
            raise GuardViolation(f"integrated confirmation failed/censored: {receipt.digest}; budget remains consumed")
        refs = [*integration["refs"], *report["bindings"].values(), receipt.to_dict(), adapter.to_dict(),
                *[state[k] for k in ("policy", "authority", "campaign")],
                _environment(self.store).to_dict()]
        evidence = self.store.artifacts.put_json({
            "schema": "lab.evidence/1", "repo": self.repo.identity, "candidate": candidate,
            "integration": integration, "receipt": receipt.to_dict(), "refs": refs,
            "environment": _environment(self.store).to_dict(), "policy": state["policy"],
            "authority": state["authority"], "campaign": state["campaign"], "trust": trust_profile(), "reuse": None,
        }, schema="lab.evidence/1")
        self._append("LabEvidence", {"request": request, "ref": evidence.to_dict(), "receipt": receipt.to_dict(),
                                     "run": report["run_id"], "refs": refs}, key + ":evidence")
        return evidence

    def _evidence(self, request):
        integration = self.record("integration", request).data
        package, _ = self._load(integration)
        record = self.record("evidence", request).data
        evidence = ArtifactRef.from_dict(record["ref"])
        doc = self.store.artifacts.read_json(evidence, schema="lab.evidence/1")
        state = self.record("state").data
        if (doc["repo"] != self.repo.identity or doc["integration"] != integration
                or doc["candidate"] != self.record("candidate", integration["candidate"]).data
                or any(doc[k] != state[k] for k in ("policy", "authority", "campaign"))
                or doc["environment"] != _environment(self.store).to_dict()
                or doc["refs"] != record["refs"] or doc["receipt"] != record["receipt"]):
            raise GuardViolation("evidence does not bind this complete integration/environment/policy")
        for reference in [record["ref"], *doc["refs"]]:
            self.store.artifacts.verify(ArtifactRef.from_dict(reference))
        with self.store.ledger.transact() as txn:
            live(txn.view, [ArtifactRef.from_dict(r) for r in [record["ref"], *doc["refs"]]])
        receipt = ArtifactRef.from_dict(doc["receipt"])
        report = self.store.artifacts.read_json(receipt)
        run = self.store.plane.run(report["run_id"])
        proposal = self.store.ledger.event(self.store.ledger.subject("run/" + run.run_id).created_seq)
        nominee = self.store.ledger.entity("binding/v1/nomination")
        if (proposal.kind != "RunProposed" or proposal.command_key != "binding:v1:confirmation:one-look"
                or run.run_id != state["confirmation_run"] or nominee is None
                or nominee.data["artifact"] != package.to_dict()):
            raise GuardViolation("evidence lacks the reserved one-look proposal and frozen nominee")
        attempt, = self.store.plane.attempts(run.run_id)
        spec = self.store.artifacts.read_json(run.spec)
        adapter = self.store.artifacts.read_json(ArtifactRef.from_dict(report["bindings"]["source"]))
        attested = integration
        if doc["reuse"] is not None:
            reuse = doc["reuse"]
            original, prior = self._evidence(reuse["request"])
            if (original.to_dict() != reuse["evidence"] or prior["receipt"] != doc["receipt"]
                    or prior["integration"]["tree"] != integration["tree"]
                    or prior["integration"]["closure"] != integration["closure"]):
                raise GuardViolation("reuse changed the whole behavioral closure")
            episode = open_core(self.store, package)
            actual = [list(episode.step(event)) for event in reuse["events"]]
            if actual != reuse["outputs"]:
                raise GuardViolation("fresh integration routing check differs from recorded smoke")
            attested = prior["integration"]
            while prior["reuse"] is not None:
                _, prior = self._evidence(prior["reuse"]["request"])
                attested = prior["integration"]
        if (not report["pass"] or report["mode"] != "trusted-runner" or report["partition"] != "confirmation"
                or report["bindings"]["package"] != package.to_dict() or report["bindings"] != spec["bindings"]
                or run.state != "completed" or attempt.result != receipt or attempt.outcome != "completed"
                or report["run_id"] != record["run"] or adapter["integration"] != attested
                or adapter["repo"] != self.repo.identity or adapter["environment"] != doc["environment"]):
            raise GuardViolation("missing independently executed bound confirmation")
        return evidence, doc

    def authorize(self, request, *, reason, key):
        evidence, _ = self._evidence(request)
        authority = self.record("state").data["authority"]
        document = {"request": request, "evidence": evidence.to_dict(), "authority": authority, "reason": reason}
        ref = self.store.artifacts.put_json(document, schema="lab.authorization/1")
        self._append("LabAuthorized", {**document, "ref": ref.to_dict()}, key)
        return ref

    def intent(self, request, *, key):
        identity = canonical.digest(key)
        old = self.store.ledger.subject(sid("promotion", identity))
        if old is not None:
            if old.data["request"] != request:
                raise IdempotencyConflict("promotion key reused with changed payload")
            if old.state == "abandoned":
                raise GuardViolation("promotion intent was abandoned; old worker is fenced")
            return old.data
        evidence, doc = self._evidence(request)
        auth = self.record("authorization", request).data
        lab = self.record("state")
        if lab.data["pending"]:
            raise GuardViolation("unresolved promotion intent fences this lab")
        integration = doc["integration"]
        if self.repo.resolve("refs/heads/main") != integration["base"]:
            raise GuardViolation("expected old Git base changed")
        payload = {"promotion_id": identity, "request": request, "evidence": evidence.to_dict(),
                   "authorization": auth["ref"], "commit": integration["commit"], "base": integration["base"],
                   "receipt_ref": "refs/receipts/" + identity, "version": lab.version,
                   "refs": [*doc["refs"], auth["ref"]]}
        self._append("LabIntent", payload, key)
        return payload

    def promote(self, request, *, key, after_git=None):
        intent = self.intent(request, key=key)
        promotion = self.record("promotion", intent["promotion_id"])
        if promotion.state == "completed":
            return self.reconcile(intent["promotion_id"])
        self._evidence_bytes(intent)
        # Hold the command writer during the guarded external effect; revocation cannot
        # interleave between this final check and update-ref. Still NOT a distributed transaction.
        with self.store.ledger.transact() as txn:
            current = txn.view.require_subject(sid("promotion", intent["promotion_id"]), states=("pending",))
            if txn.view.require_subject(sid("state")).data["pending"] != current.data["promotion_id"]:
                raise GuardViolation("promotion no longer owns the intent fence")
            live(txn.view, [ArtifactRef.from_dict(r) for r in intent["refs"]] +
                 [ArtifactRef.from_dict(intent["evidence"])])
            if self.repo.resolve(intent["receipt_ref"], missing=True) is None:
                self.repo.promote(intent["commit"], intent["base"], intent["receipt_ref"])
        if after_git is not None:
            after_git(intent)
        return self.reconcile(intent["promotion_id"])

    def _evidence_bytes(self, intent):
        for r in [intent["evidence"], intent["authorization"], *intent["refs"]]:
            self.store.artifacts.verify(ArtifactRef.from_dict(r))
        integration = self.record("integration", intent["request"]).data
        if closure(self.repo.tree(intent["commit"])) != integration["closure"]:
            raise GuardViolation("receipt integration closure changed")

    def reconcile(self, identity):
        promotion = self.record("promotion", identity)
        intent = promotion.data
        target = self.repo.resolve(intent["receipt_ref"], missing=True)
        main = self.repo.resolve("refs/heads/main")
        if promotion.state == "abandoned":
            if target is not None:
                raise GuardViolation("abandoned intent unexpectedly has a Git receipt")
            return {**intent, "state": "abandoned"}
        if target is None:
            if main != intent["base"]:
                raise GuardViolation("base advanced without matching receipt; unresolved intent remains fenced")
            return {**intent, "state": "pending"}
        if target != intent["commit"]:
            raise GuardViolation("wrong durable receipt target")
        self._evidence_bytes(intent)
        if promotion.state != "completed":
            self._append("LabCompleted", {"promotion_id": identity}, "complete:" + identity)
        self._project_promotion(intent)
        return {**intent, "state": "completed"}

    def _project_promotion(self, intent):
        a = self.store.artifacts
        integration = self.record("integration", intent["request"]).data
        integrated = a.put_json(integration, schema="lab.integration/1")
        receipt = a.put_json(intent, schema="lab.promotion/1")
        parents = [("Integration", integrated), ("ReleaseEvidence", ArtifactRef.from_dict(intent["evidence"])),
                   ("LocalAuthorization", ArtifactRef.from_dict(intent["authorization"])),
                   ("ReleasePolicy", ArtifactRef.from_dict(self.record("state").data["policy"]))]
        links = []
        for direction, role, entries in (("in", "parent", parents), ("out", "child", [("PromotionReceipt", receipt)])):
            for kind, ref in entries:
                entity = f"broker/{kind}/{ref.digest}"
                self.store.graph.declare_entity(entity, kind, artifact=ref, idempotency_key=entity)
                links.append((direction, role, entity))
        self.store.graph.assert_relation("broker/promote/" + intent["promotion_id"], "Derive", links,
                                         attributes={"operation": "Promote", "repo_id": self.repo.identity["repo_id"],
                                                     "git_receipt_ref": intent["receipt_ref"]},
                                         idempotency_key="broker:promote:" + intent["promotion_id"])

    def abandon(self, identity, *, reason, key):
        with self.store.ledger.transact() as txn:
            intent = txn.view.require_subject(sid("promotion", identity), states=("pending",)).data
            if (self.repo.resolve(intent["receipt_ref"], missing=True) is not None
                    or self.repo.resolve("refs/heads/main") != intent["base"]):
                raise GuardViolation("cannot abandon an applied or conflicted Git effect; reconcile or investigate")
            txn.append("LabAbandoned", {"promotion_id": identity, "reason": reason},
                       command_key="lab:" + key, producer="local-broker/1")
        return {**intent, "state": "abandoned"}

    def activate(self, identity, *, key):
        result = self.reconcile(identity)
        if result["state"] != "completed" or self.repo.resolve("refs/heads/main") != result["commit"]:
            raise GuardViolation("activation requires completed receipt and current main")
        _, doc = self._evidence(result["request"])
        package = doc["integration"]["package"]
        self._append("LabActivated", {"promotion_id": identity, "package": package}, key)
        return {"promotion_id": identity, "package": package}

    def execute(self, events):
        identity = self.record("state").data["active"]
        if identity is None:
            raise GuardViolation("no active release")
        result = self.reconcile(identity)
        if self.repo.resolve("refs/heads/main") != result["commit"]:
            raise GuardViolation("active selection does not match main")
        _, doc = self._evidence(result["request"])
        package, _ = self._load(doc["integration"])
        episode = open_core(self.store, package)
        with self.store.ledger.transact() as txn:
            live(txn.view, [ArtifactRef.from_dict(r) for r in
                           [result["evidence"], result["authorization"], *result["refs"]]])
            state = txn.view.require_subject(sid("state")).data
            if (state["active"] != identity or state["pending"]
                    or self.repo.resolve("refs/heads/main") != result["commit"]
                    or self.repo.resolve(result["receipt_ref"]) != result["commit"]):
                raise GuardViolation("active receipt/selection changed before execution")
            outputs = [list(episode.step(event)) for event in events]
        return {"package": package.to_dict(), "integration": result["commit"], "outputs": outputs,
                "output_sha256": canonical.digest(outputs)}

    def revoke(self, reference, *, reason, key):
        self.store.artifacts.verify(reference)
        self._append("LabRevoked", {"ref": reference.to_dict(), "reason": reason}, key)
        return {"revoked": reference.to_dict()}

    def rollback(self, previous, request, *, reason, key):
        # v1 permits reuse only when the entire behavioral tree is unchanged. No
        # fresh confirmation is manufactured for a second package in this store.
        prior = self.record("promotion", previous).data
        try:
            original, doc = self._evidence(prior["request"])
        except GuardViolation as exc:
            raise GuardViolation("no valid fallback; stop: " + str(exc)) from exc
        package = ArtifactRef.from_dict(doc["integration"]["package"])
        self.create_candidate("rollback-" + canonical.digest(key)[:16], package, key=key + ":candidate")
        integration = self.prepare(request, "rollback-" + canonical.digest(key)[:16], key=key + ":prepare")
        if integration["tree"] != doc["integration"]["tree"]:
            raise GuardViolation("no valid fallback: changed integration tree requires a new prespecified protocol")
        self._load(integration)
        events = [{"operation": "add", "source": 0, "target": 1},
                  {"operation": "add", "source": 1, "target": 2},
                  {"operation": "query", "source": 0, "target": 2}]
        episode = open_core(self.store, package)
        reuse = {"request": prior["request"], "evidence": original.to_dict(), "events": events,
                 "outputs": [list(episode.step(event)) for event in events]}
        refs = [*doc["refs"], original.to_dict()]
        updated = {**doc, "candidate": self.record("candidate", integration["candidate"]).data,
                   "integration": integration, "reuse": reuse, "refs": refs}
        evidence = self.store.artifacts.put_json(updated, schema="lab.evidence/1")
        receipt = self.store.artifacts.read_json(ArtifactRef.from_dict(doc["receipt"]))
        self._append("LabEvidence", {"request": request, "ref": evidence.to_dict(), "receipt": doc["receipt"],
                                     "run": receipt["run_id"], "refs": refs}, key + ":reuse")
        return {"request": request, "evidence": evidence.to_dict(), "reason": reason,
                "state": "awaiting-explicit-authorization"}

    def backup(self, destination):
        from .backup import backup
        return backup(self, Path(destination))

    @staticmethod
    def restore(source, destination):
        from .backup import restore
        return restore(Path(source), Path(destination))

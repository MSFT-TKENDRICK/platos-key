"""Scriptable local lab commands. Authorization is a distinct operator action."""

from pathlib import Path


def add_commands(top, ref_arg, json_arg):
    from .service import Lab
    group = top.group("lab", "broker-owned local engineering release (containment none; no remote promotion)")

    def initialize(a, s):
        with Lab.init(a.destination, storage=a.storage, profile=a.profile) as lab:
            return lab.record("state").data

    p = group.leaf("init", initialize, "create a separate, explicitly enrolled local lab and verification campaign", store=False)
    p.add_argument("destination")
    p.add_argument("--storage", required=True, choices=("copy-allowed",))
    p.add_argument("--profile", default="single-trusted-local-process")

    def lab(s):
        return Lab(s.root.parent, s)

    p = group.leaf("inspect", lambda a, s: lab(s).inspect(), "read command-side release state and actual Git refs")
    p = group.leaf("candidate", lambda a, s: lab(s).create_candidate(a.name, a.package, key=a.key),
                   "commit a compiled package to a broker-owned experiment branch and worktree", write=True)
    p.add_argument("name")
    p.add_argument("--package", type=ref_arg, required=True)
    p = group.leaf("import", lambda a, s: lab(s).import_candidate(a.name, a.source, a.commit, a.package, key=a.key),
                   "quarantine a local Git commit and enroll only matching numeric data", write=True)
    p.add_argument("name")
    p.add_argument("source", type=Path)
    p.add_argument("commit")
    p.add_argument("--package", type=ref_arg, required=True)
    p = group.leaf("export-tree", lambda a, s: lab(s).export_candidate(a.name, a.destination),
                   "export validated raw blobs without Git metadata, filters or evaluator data")
    p.add_argument("name")
    p.add_argument("destination")
    p = group.leaf("evaluate", lambda a, s: lab(s).evaluate(a.name, key=a.key), "evaluate candidate saved bytes on development", write=True)
    p.add_argument("name")
    p = group.leaf("prepare", lambda a, s: lab(s).prepare(a.request, a.candidate, key=a.key),
                   "stage the final integration registry and immutable whole-tree closure", write=True)
    p.add_argument("request")
    p.add_argument("candidate")
    p = group.leaf("confirm", lambda a, s: lab(s).confirm(a.request, key=a.key),
                   "consume the campaign's sole legal confirmation through the final integration loader", write=True)
    p.add_argument("request")
    p = group.leaf("authorize", lambda a, s: lab(s).authorize(a.request, reason=a.reason, key=a.key),
                   "explicit local-operator authorization, distinct from optimizer nomination", write=True)
    p.add_argument("request")
    p.add_argument("--reason", required=True)
    for name in ("intent", "promote"):
        p = group.leaf(name, lambda a, s, n=name: getattr(lab(s), n)(a.request, key=a.key),
                       "record intent" if name == "intent" else "guarded local main plus durable receipt ref transaction", write=True)
        p.add_argument("request")
    p = group.leaf("reconcile", lambda a, s: lab(s).reconcile(a.promotion), "reconcile a durable receipt with its ledger intent")
    p.add_argument("promotion")
    p = group.leaf("abandon", lambda a, s: lab(s).abandon(a.promotion, reason=a.reason, key=a.key),
                   "cancel an unapplied intent only with absent receipt and unchanged base", write=True)
    p.add_argument("promotion")
    p.add_argument("--reason", required=True)
    p = group.leaf("activate", lambda a, s: lab(s).activate(a.promotion, key=a.key),
                   "recheck evidence, routing, revocation and receipt before selection", write=True)
    p.add_argument("promotion")
    p = group.leaf("execute", lambda a, s: lab(s).execute(a.events), "execute active saved numeric bytes, rechecking authorization")
    p.add_argument("--events", type=json_arg, required=True)
    p = group.leaf("revoke", lambda a, s: lab(s).revoke(a.ref, reason=a.reason, key=a.key),
                   "revoke a closure artifact/authority/epoch and block affected activation", write=True)
    p.add_argument("--ref", type=ref_arg, required=True)
    p.add_argument("--reason", required=True)
    p = group.leaf("rollback", lambda a, s: lab(s).rollback(a.promotion, a.request, reason=a.reason, key=a.key),
                   "request a new authorized selection; stop when v1 has no valid fallback", write=True)
    p.add_argument("promotion")
    p.add_argument("request")
    p.add_argument("--reason", required=True)
    p = group.leaf("backup", lambda a, s: lab(s).backup(a.destination), "verified Git/ledger/artifact/projection restore package")
    p.add_argument("destination", type=Path)
    def remove(a, s):
        from .cleanup import remove_lab
        return remove_lab(a.root, a.repo_id)
    p = group.leaf("remove", remove, "delete exactly one disposable broker-owned lab by verified repository identity", store=False)
    p.add_argument("root", type=Path)
    p.add_argument("--repo-id", required=True)
    p = group.leaf("restore", lambda a, s: Lab.restore(a.source, a.destination), "verify and restore into a separate directory", store=False)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)

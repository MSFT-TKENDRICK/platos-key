"""``cognitive-core-knowledge``: build, query and check the knowledge hypergraph.

Every command re-derives verdicts from the corpus, the Lean audit (re-hashed against the current sources, so an edited
proof demotes its rules to ``unproved``) and the measured evidence; nothing is cached between runs except the store.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import corpus as C
from . import export as X
from . import geometry, lean_axioms, logic
from . import graph_build as G
from . import retrieve as R


def load_all(evidence: Path | None = None, corpus_path: Path | None = None, lean_root: Path | None = None) -> dict[str, Any]:
    evidence = Path(evidence) if evidence else C.default_evidence_dir()
    lean_root = lean_root or C.default_lean_root()
    document, raw = C.read_corpus_json(corpus_path)
    lean = C.load_lean_evidence(evidence / "lean-axioms.json")
    corpus = C.build(document, raw, lean, lean_root=lean_root)
    measurements = C.load_measurements(evidence)
    verdicts = logic.evaluate_all(corpus, measurements)
    snapshot_path = evidence / "geometry-snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8")) if snapshot_path.is_file() else None
    dispositions = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(evidence.glob("panel*-dispositions.json"))]
    graph = G.build_graph(corpus, verdicts, measurements, snapshot=snapshot, lean_evidence=lean, corpus_document=document,
                          dispositions=dispositions)
    return {"corpus": corpus, "measurements": measurements, "verdicts": verdicts, "graph": graph, "dispositions": dispositions}


def _open_store(path: Path, create: bool):
    from ..store import ExperimentStore

    schema = G.knowledge_schema()
    if create and (not path.exists() or not any(path.iterdir())):
        return ExperimentStore.init(path, schema=schema)
    return ExperimentStore.open(path, schema=schema)


def _write(text: str, out: str | None) -> None:
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cognitive-core-knowledge", description=__doc__.splitlines()[0])
    parser.add_argument("--evidence", type=Path, help="evidence/knowledge directory (default: the repository's)")
    parser.add_argument("--corpus", type=Path, help="corpus JSON (default: the packaged corpus.json)")
    parser.add_argument("--lean-root", type=Path, help="Lean project used to re-hash proof sources")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="build the hypergraph; optionally ingest it into an ExperimentStore")
    p.add_argument("--store", type=Path)
    p.add_argument("--out", help="write the graph JSON here")
    sub.add_parser("verdicts", help="one line per hypothesis: status, strength, pruning, reason")
    p = sub.add_parser("query", help="kgRAG: cited context pack for a question")
    p.add_argument("text")
    p.add_argument("-k", type=int, default=6)
    p.add_argument("--hops", type=int, default=1)
    p.add_argument("--budget", type=int, default=40)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("check", help="judge an ad-hoc hypothesis before running it")
    p.add_argument("--assume", nargs="*", default=[])
    p.add_argument("--claim", required=True)
    p.add_argument("--form", default="existential", choices=[f for f in C.FORMS if f != "instance"])
    p = sub.add_parser("preflight", help="which goals a writer design can no longer reach")
    p.add_argument("--design", nargs="+", required=True)
    p.add_argument("--goal", nargs="+", required=True)
    sub.add_parser("suggest", help="measurements that would decide the most open hypotheses")
    p = sub.add_parser("export")
    p.add_argument("--format", choices=("hif", "nt", "jsonl", "graph"), required=True)
    p.add_argument("--out")
    p = sub.add_parser("verify", help="check a store's integrity and that it matches the current corpus and evidence")
    p.add_argument("--store", type=Path, required=True)
    p = sub.add_parser("snapshot", help="recompute geometry-snapshot.json from a drift run")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p = sub.add_parser("audit-lean", help="compile the Lean proofs, audit axioms, check must-fail fixtures")
    p.add_argument("--out", type=Path)
    p.add_argument("--no-build", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.command == "snapshot":
            out = args.out or (args.evidence or C.default_evidence_dir()) / "geometry-snapshot.json"
            geometry.write_snapshot(geometry.build_snapshot(args.run), out)
            print(json.dumps({"written": str(out)}))
            return 0
        if args.command == "audit-lean":
            evidence = lean_axioms.audit_with_fixtures(args.lean_root, build=not args.no_build)
            out = args.out or (args.evidence or C.default_evidence_dir()) / "lean-axioms.json"
            out.write_text(_json(evidence), encoding="utf-8", newline="\n")
            print(json.dumps({"written": str(out), "ok": evidence["ok"], "fixtures_all_rejected": evidence["fixtures_all_rejected"]}))
            return 0 if evidence["ok"] and evidence["fixtures_all_rejected"] else 1

        ctx = load_all(args.evidence, args.corpus, args.lean_root)
        corpus, graph, verdicts = ctx["corpus"], ctx["graph"], ctx["verdicts"]
        if args.command == "build":
            result: dict[str, Any] = {"nodes": len(graph.nodes), "edges": len(graph.edges), "digest": graph.digest(), **graph.meta}
            if args.store:
                with _open_store(args.store, create=True) as store:
                    result["ingested"] = G.ingest(graph, store)
                    result["store_ok"] = store.verify().ok
            if args.out:
                _write(_json(graph.to_dict()), args.out)
            print(json.dumps(result, sort_keys=True))
            return 0 if result.get("store_ok", True) else 1
        if args.command == "verdicts":
            for v in verdicts:
                tag = "/".join(x for x in (v.strength, v.pruning) if x)
                print(f"{v.status:<12} {tag:<22} {v.hypothesis}: {v.reason}")
            return 0
        if args.command == "query":
            pack = R.retrieve(graph, args.text, k=args.k, hops=args.hops, budget=args.budget)
            sys.stdout.write(_json(pack) if args.json else pack["text"] + "\n")
            return 0
        if args.command == "check":
            h = C.Hypothesis("adhoc", args.form, "ad-hoc hypothesis", tuple(C.lit(a) for a in args.assume), C.lit(args.claim), "cli")
            for literal in (*h.assumes, h.claim):
                corpus.atom(literal)
            print(_json(logic.evaluate(corpus, h).to_dict(corpus)), end="")
            return 0
        if args.command == "preflight":
            print(_json(logic.preflight(corpus, args.design, args.goal)), end="")
            return 0
        if args.command == "suggest":
            print(_json(logic.suggest(corpus, verdicts)), end="")
            return 0
        if args.command == "export":
            text = {"hif": lambda: _json(X.to_hif(graph)), "nt": lambda: X.to_ntriples(graph),
                    "jsonl": lambda: X.to_jsonl(X.registry(graph)), "graph": lambda: _json(graph.to_dict())}[args.format]()
            _write(text, args.out)
            return 0
        if args.command == "verify":
            with _open_store(args.store, create=False) as store:
                integrity = store.verify().ok
                stored = G.graph_from_store(store)
            current = stored.digest() == graph.digest()
            missing = sorted(set(graph.nodes) - set(stored.nodes))[:10]
            print(json.dumps({"integrity": integrity, "matches_current": current, "stored_digest": stored.digest(),
                              "current_digest": graph.digest(), "missing_nodes": missing}, sort_keys=True))
            return 0 if integrity and current else 1
    except (C.CorpusError, lean_axioms.LeanAuditError, KeyError, ValueError, OSError) as exc:
        print(json.dumps({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

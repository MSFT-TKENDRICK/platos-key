"""Write evidence/knowledge/panel2-adjudication.json from the raw blind panel-2 review.

Usage: python scripts/panel2_adjudicate.py <final-panel-review.json>

Method: each finding (claimId, requestedModel, mechanism, counterexample, remedy) is assigned to the cluster of its
claim whose regex matches earliest in the mechanism (falling back to mechanism + counterexample); the same cluster id
under two claims merges them, and the cluster's claim field lists every claim cited; a cluster is AGREED when >= 2
distinct models are in it, SINGLE otherwise. Unmatched findings are kept per claim as ``<claim>-other`` so none is
silently dropped. Regexes are lexical and were written after reading the findings, so cluster boundaries are the
adjudicator's judgement, not a model output; the per-finding assignment is recorded so it can be audited.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "knowledge" / "panel2-adjudication.json"
SCHEMA = "knowledge.panel-adjudication/1"

# claim -> (cluster id, short mechanism, regex). The cluster whose regex matches earliest in the mechanism wins; ties go
# to list order. An id reused under several claims is one cluster.
_T4 = ("P2-T4-premises", "R.T4/T4a/T4n/T4s omit nondegeneracy and sign premises (kappa*c != 0, v != 0, b + v != 0, "
       "inner-product norm) and R.T4a promotes a possibly non-positive limit to slope -1",
       r"R\.T4|sep_not_power_law|sep_mul_n_tendsto|sep_const|hκc|nondegenera|asymptotic_slope|drift_power_law|bias_dominance")
_RG = ("P2-random-guess-informal", "H.no_rule_random_guess_extrapolation decided through informal R.T3x",
       r"random.?guess|T3x")
_SI = ("P2-span-intrinsic-informal", "H.span_vs_intrinsic_toy REFUTED through informal R.span_metric (TwoNN is an "
       "estimate)", r"span_vs_intrinsic|span_metric|TwoNN")
_T1R = ("P2-T1r-increment", "R.T1r / H.linear_writer_rank: rank of the increment XW vs of post-write states",
        r"T1r|rank_increased|linear_writer_rank|K3-increment|increment")
_AFF = ("P2-affine-gloss", "writer.affine and other literals said to be missing from the glossary",
        r"writer\.affine|typed-schema|glossary")
_ENG = ("P2-engine-contract", "engine contract: witness existentials reported SUPPORTED and informal rules deciding "
        "DEAD/SUPPORTED", r"C4|witness|existential|informal|R\.relu|_relu|SUPPORTED|verdict semantics|status rules")
CLUSTERS: dict[str, list[tuple[str, str, str]]] = {
    "C1": [
        ("P2-gram-witness-polarity", "W.gram_needs_orth holds the wrong Gram-gap literal", r"gram_needs_orth|W\.gram"),
        _T4,
        ("P2-dimH-witness", "W.dimH_regularity exports only dimH = 2, not density or irregularity",
         r"dimH_regularity|W\.dimH|space.?filling|Peano"),
        ("P2-dense-vs-interior", "R.Tdim_diff / R.Tdim_lip: Lean proves the complement is dense, not that the image is "
         "not dense", r"Tdim_(diff|lip)\b|misses_dense|[Dd]ense|interior"),
        ("P2-Tdim-lip-dim", "R.Tdim_lip_dim cites a range lemma for an image claim", r"Tdim_lip_dim|dimH_image"),
        ("P2-gram-only", "R.T9 / statistic.gram_only: invariance shown only for a shared Q (cross-Grams detect "
         "rotation)", r"R\.T9|gram_only|cross.?[Gg]ram"),
        ("P2-T3n-class", "R.T3n: 'fewer parameters than sizes' is broader than low_degree_identifiable",
         r"T3n|class_fewer|low_degree|identifiab"),
        ("P2-T3b-premises", "R.T3b_none / minimax: negated premise, M > 0 and target != observed are missing",
         r"T3b|curvature_bound|minimax|error_floor"),
        _RG, _SI,
        ("P2-T8-decoder", "R.T8b cites a lemma that needs a colliding pair", r"T8|projection_decoder|decoder"),
        ("P2-T7a-donor-only", "R.T7a omits writer.donor_only", r"T7a|context.?blind|donor_only_pair"),
        ("P2-T2-cardinality", "R.T2 needs a finite donor set", r"R\.T2\b|infinite|cardinal|donor_only_distinct"),
        ("P2-T5-probe", "R.T5 / probe: in-sample fit vs held-out accuracy, readout class", r"R\.T5|probe"),
        _T1R, _AFF,
        ("P2-informal-steps", "informal rules (R.relu, R.T1_pad, R.T6c, R.T1_float, ...) sit beside proved rules",
         r"informal|R\.relu|ReLU|T1_pad|T6c|T1_float"),
        ("P2-gloss-faithfulness", "English glosses vs Lean statements are not machine-checked",
         r"gloss|faithful|English|natural.?language"),
    ],
    "C2": [
        ("P2-additive-context", "H.additive_context conflates write-site displacement with downstream effects",
         r"additive|displacement|downstream"),
        _RG, _SI,
        ("P2-span-chart-strawman", "H.span_lossless_chart is a strawman", r"span_lossless|outside_span"),
        ("P2-probe-strawman", "H.probe_accuracy_semantics: an unrestricted readout stands in for a linear probe",
         r"probe"),
        _T1R,
        ("P2-cka-identity", "H.cka_identity: identity vs up-to-rotation", r"cka_identity|CKA"),
        ("P2-msp-fill-readings", "H.msp_dimension_fill killed through the invalid non-density step",
         r"msp_dimension|written_states_dense"),
        _T4, _ENG,
    ],
    "C3": [
        ("P2-seal-timestamp", "seal provenance is self-attested; branch creation does not order training after it",
         r"K9-seal|timestamp|branch.?creat|self.?attest|tamper|provenance|publication order"),
        ("P2-zero-width", "seed intervals print as zero width; rounding hides the overlap test",
         r"zero.?width|identical seed|truncat|round|interval|overlap"),
        ("P2-comparator", "the power-law comparator is a pooled fit across the plateau (strawman)",
         r"comparator|pooled|strawman|power.?law"),
        ("P2-gating-estimator", "the gated forecast is the fitted functional form, not derived from the premises",
         r"functional form|gating estimator|fitted|post.?hoc"),
        ("P2-premise-drift", "premise constancy is only checked by a small slope", r"premise|constan"),
        ("P2-tolerance-band", "the x1.5 tolerance is loose", r"tolerance|x1\.5|×1\.5|loose"),
        ("P2-few-seeds", "three seeds, one task, toy setting", r"seed|toy|one task|Adam|generali"),
    ],
    "C4": [_ENG],
    "C5": [
        ("P2-forecast-uncertified", "T3b bands use an estimated M and read as certified",
         r"curvature|\bM\b|estimat|certif|T3b|error.?band"),
        ("P2-mds-non-euclidean", "classical MDS on non-Euclidean distances", r"MDS|Multidimensional|eigen"),
        ("P2-retrieval-adequacy", "retrieval and pipeline adequacy is not measured",
         r"retriev|BM25|recall|RAG|benchmark|K16-no-eval|pipeline-binding|hypergraph"),
        _AFF,
    ],
    "C6": [
        ("P2-dispositions-general", "several addressed/fixed panel-1 dispositions are asserted, not shown",
         r"[Aa]ddressed/fixed|disposition list|closure on objections"),
        ("P2-K8-balanced", "K8-balanced: balanced batches do not imply b = 0", r"K8-balanced|balanced batch"),
        ("P2-K9-batch-var", "K9-batch-var: seed spread is not batch-to-batch variance", r"K9-batch|batch"),
        ("P2-K16-descriptive", "K16-descriptive: instance verdicts do depend on geometric measurements",
         r"K16-descriptive|no verdict depends on geometry"),
        ("P2-K11-probe-count", "K11-probe-count: R.T6b does not cover the centred rank defect",
         r"K11|probe.?count|centr"),
        ("P2-K8-nondegenerate", "K8-nondegenerate: the gain kappa*c may vanish", r"K8-nondegen|nondegen"),
        ("P2-K8-norm", "K8-norm: a Fisher seminorm is not the inner-product norm", r"K8-norm|seminorm|Fisher"),
        ("P2-K8-chart", "K8-chart-premise / K8-constancy: predictive agreement is not the structural premise",
         r"K8-chart|K8-constan"),
        ("P2-K2-width", "K2-width: chart dimensions must match", r"K2-width"),
        ("P2-K2-reflection", "K2-reflection: 'rotation' should read orthogonal transform", r"K2-reflect|reflection"),
        ("P2-K2-eps", "K2-eps / float certificate: exact inequality does not certify the float computation",
         r"K2-eps|K1-float|float"),
        ("P2-K9-precision", "K9-precision: dtype and numerical error not stated", r"K9-precision|dtype"),
        ("P2-K16-retrieval", "K16-retrieval-candidates: retrieval prints stored verdicts", r"K16-retrieval|retriev"),
        ("P2-K15-joint-vacuity", "K15-joint-vacuity / K1-revival: the witness does not show the joint escape",
         r"K15-joint|K1-reviv|K1-joint|joint witness|vacu"),
        ("P2-K4-lipschitz", "K4-C1-vs-Lipschitz closure overstated", r"K4"),
        ("P2-K9-seal", "K9-seal-timestamp marked fixed", r"K9-seal|seal"),
    ],
}


def _earliest(claim: str, text: str) -> str | None:
    best: tuple[int, int, str] | None = None
    for order, (cid, _, pattern) in enumerate(CLUSTERS.get(claim, ())):
        m = re.search(pattern, text)
        if m and (best is None or (m.start(), order) < best[:2]):
            best = (m.start(), order, cid)
    return best[2] if best else None


def classify(claim: str, mechanism: str, counterexample: str) -> str:
    """Cluster whose pattern matches earliest in the mechanism (findings lead with the id they object to); the
    counterexample is consulted only when the mechanism matches nothing. Findings that list three or more panel-1
    objection ids are about the dispositions as a whole. A finding may cite several claims ("C1,C6"); each is tried
    in the order cited."""
    parts = [p.strip() for p in claim.split(",")]
    if "C6" in parts and len(set(re.findall(r"K\d+-[\w-]+", mechanism))) >= 3:
        return "P2-dispositions-general"
    for text in (mechanism, f"{mechanism} {counterexample}"):
        for part in parts:
            if cid := _earliest(part, text):
                return cid
    return f"{claim.replace(',', '+')}-other"


def main(raw_path: Path) -> None:
    raw = raw_path.read_bytes()
    review = json.loads(raw)
    members: dict[str, list[dict]] = defaultdict(list)
    assignment = []
    verdicts: dict[str, Counter] = defaultdict(Counter)
    models = []
    for r in review["reviews"]:
        model = r["requestedModel"]
        if r.get("status") != "review_returned":
            continue
        models.append(model)
        for c in r["result"].get("claims", []):
            verdicts[c["id"]][c["verdict"]] += 1
        for i, f in enumerate(r["result"].get("findings", [])):
            claim = f.get("claimId", "?")
            cid = classify(claim, f.get("mechanism", ""), f.get("counterexample", ""))
            members[cid].append({"model": model, **f})
            assignment.append({"model": model, "index": i, "claim": claim, "cluster": cid})
    shorts = {cid: short for spec in CLUSTERS.values() for cid, short, _ in spec}
    conf = {"high": 2, "medium": 1, "low": 0}
    clusters = []
    for cid, fs in members.items():
        distinct = sorted({f["model"] for f in fs})
        best = max(fs, key=lambda f: (conf.get(f.get("confidence"), -1), -models.index(f["model"])))
        clusters.append({
            "id": cid, "claim": ",".join(sorted({p.strip() for f in fs for p in f["claimId"].split(",")})), "models": distinct, "count": len(distinct), "findings": len(fs),
            "bucket": "AGREED" if len(distinct) >= 2 else "SINGLE",
            "mechanism": shorts.get(cid, "unclustered findings for this claim; each was read individually"),
            "example": {"model": best["model"], "mechanism": best.get("mechanism"), "counterexample": best.get("counterexample"),
                        "remedy": best.get("remedy"), "confidence": best.get("confidence")},
        })
    clusters.sort(key=lambda c: (c["claim"], -c["count"], c["id"]))
    agreed = [c["id"] for c in clusters if c["bucket"] == "AGREED"]
    doc = {
        "schema": SCHEMA, "run_id": review.get("runId"), "scope": review.get("scope"),
        "excluded_router_aliases": review.get("excludedRouterAliases"), "source_sha256": hashlib.sha256(raw).hexdigest(),
        "method": __doc__.split("Method: ", 1)[1].strip(),
        "models_returned": models, "per_claim_verdicts": {k: dict(sorted(v.items())) for k, v in sorted(verdicts.items())},
        "counts": {"findings": len(assignment), "clusters": len(clusters), "agreed": len(agreed),
                   "single": len(clusters) - len(agreed)},
        "agreed": agreed, "clusters": clusters, "assignment": assignment,
    }
    OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(OUT.relative_to(ROOT)), **doc["counts"]}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

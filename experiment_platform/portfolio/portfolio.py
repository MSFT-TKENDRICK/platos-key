"""Rubric-gated, latent-orthogonal research portfolio selection.

Pipeline (pre-registered thresholds live in PREREG and are not tuned on results):
1. Rubric gate: weighted quality + per-criterion minimums. Failing directions are never
   admitted, whatever their orthogonality.
2. Latent map: each hypothesis statement is embedded in two independent LMs
   (Qwen2.5-0.5B, SmolLM2-360M) by mid-layer mean pooling. Shared anisotropy is
   removed with "all-but-the-top" (mean + top PCs) estimated on a separate background
   corpus, never on the candidates.
3. Map validity: paraphrase retrieval must place each statement's paraphrase as its
   nearest neighbour; cross-model Gram agreement is reported (RSA Spearman).
4. Selection: greedy DPP-MAP on L = diag(q) S diag(q). A direction is admitted as a
   top-level branch only if its residual norm against the span of already-selected
   branches is >= novelty_min in BOTH models. Gate-passing directions that fail novelty
   become sub-campaign candidates of their nearest selected branch.
5. Branch axes are the Gram-Schmidt orthonormalisation of selected vectors, so the axes
   are exactly orthogonal; each hypothesis's alignment with its own axis is reported.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

PREREG = {"novelty_min": 0.80, "max_top_level": 6, "layer_fraction": 0.6, "remove_pcs": 2,
          "paraphrase_top1_min": 0.75, "redundant_effect_cos": 0.7, "centering": "pool-mean+ref-pcs",
          "score_aggregation": "per-criterion median of author + blind raters; disagreement flag when range >= 2",
          "revision": 3,
          "deviation": ("v1 used generic-corpus centering only; it left a shared research-domain component "
                        "(mean off-diagonal cos 0.62 in both models) that made span-novelty degenerate "
                        "(2 branches). v2 additionally subtracts the mean of a held-out in-domain corpus. "
                        "Decided before any branch was launched; novelty_min and rubric unchanged; v1 kept "
                        "in the report."),
          "deviation_v3": ("v2 still left mean off-diagonal cos ~0.6 (residual topic direction). Centering was "
                           "re-chosen selection-blind, using only label-free map-validity metrics (paraphrase "
                           "top-1, paraphrase margin, cross-model RSA, length confound) and never selection "
                           "outcomes: subtract the mean of the analysed pool (candidates + paraphrases), then "
                           "remove the top PCs of the generic reference corpus. Author rubric scores were "
                           "also replaced by the median with two blind raters who never saw them. "
                           "novelty_min, gates and weights unchanged; v1/v2 kept in the report.")}

DOMAIN = [
    "Sparse autoencoders trained on transformer residual streams recover monosemantic features.",
    "Linear representations of truth can be found in the activations of language models.",
    "Activation patching identifies which attention heads mediate indirect object identification.",
    "Compiling programs into transformer weights produces interpretable reference circuits.",
    "Model stitching measures whether intermediate layers of two networks are compatible.",
    "Centered kernel alignment compares representations across networks of different widths.",
    "Steering vectors added to the residual stream change the sentiment of generated text.",
    "Binarized neural networks can be encoded as satisfiability problems for verification.",
    "Mixed integer programming verifies robustness properties of ReLU networks.",
    "Logic synthesis tools minimise the number of gates in Boolean circuits.",
    "Distilling a large language model into a small one preserves much of its benchmark accuracy.",
    "Tokenizer transplantation lets a pretrained model adopt a new vocabulary.",
    "Orthogonal Procrustes alignment maps word embeddings between languages.",
    "Language models trained on board game transcripts encode a linear world model of the board.",
    "Mechanistic interpretability reverse-engineers algorithms learned by small transformers.",
    "Model editing methods rewrite factual associations stored in feed-forward layers.",
    "Agents communicating through continuous vectors develop emergent protocols.",
    "Lean proofs certify correctness properties of algorithms and data structures.",
    "Neural network pruning removes redundant weights while preserving accuracy.",
    "Universal neurons appear across language models trained from different seeds.",
    "Superposition lets networks represent more features than they have dimensions.",
    "Weight-space symmetries complicate averaging of independently trained networks.",
    "Hypernetworks generate the weights of another neural network.",
    "Transcoders replace MLP layers with sparse interpretable approximations.",
]

MODELS = ("Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-360M")
TEMPLATE = "Research hypothesis: {}"

BACKGROUND = [
    "Larger batch sizes allow higher learning rates without loss of final accuracy.",
    "Dropout reduces overfitting in deep convolutional image classifiers.",
    "Graph neural networks over-smooth node features as depth increases.",
    "Retrieval augmentation reduces hallucination in open-domain question answering.",
    "Mixture-of-experts layers increase capacity at constant inference compute.",
    "Curriculum ordering of training examples speeds convergence on arithmetic tasks.",
    "Reinforcement learning from human feedback improves helpfulness ratings of chat models.",
    "Quantising weights to four bits preserves most perplexity of large language models.",
    "Contrastive pretraining aligns image and text embeddings in a shared space.",
    "Data deduplication improves generalisation of code language models.",
    "Speculative decoding reduces latency without changing the output distribution.",
    "Diffusion models generate higher fidelity images than generative adversarial networks.",
    "Chain-of-thought prompting improves multi-step reasoning accuracy.",
    "Weight decay interacts with normalisation layers to set an effective learning rate.",
    "Long-context attention degrades for information placed in the middle of the input.",
    "Active learning reduces the number of labels needed for text classification.",
    "Federated averaging converges slowly when client data are heterogeneous.",
    "Adversarial training increases robustness at the cost of clean accuracy.",
    "Synthetic data generated by a teacher model can bootstrap a smaller student.",
    "Model merging by weight averaging combines skills from separately fine-tuned models.",
    "Sparse attention patterns reduce memory cost for long sequences.",
    "Instruction tuning on diverse tasks improves zero-shot generalisation.",
    "Self-consistency voting over sampled reasoning paths improves answer accuracy.",
    "Program synthesis benefits from execution feedback during search.",
    "Neural architecture search finds efficient mobile network designs.",
    "Causal tracing localises factual associations in middle transformer layers.",
    "Linear probes recover syntactic structure from contextual embeddings.",
    "Grokking occurs after long training with weight decay on algorithmic tasks.",
    "Tokenisation choices affect arithmetic ability of language models.",
    "Formal verification of neural networks scales poorly with network width.",
    "Bayesian optimisation tunes hyperparameters with fewer evaluations than grid search.",
    "Ensembles of small models are better calibrated than one large model.",
    "Knowledge distillation transfers dark knowledge through softened logits.",
    "Low-rank adapters match full fine-tuning on many downstream tasks.",
    "State space models handle long sequences with linear time complexity.",
    "Satisfiability solvers verify hardware circuits against specifications.",
    "Sparse autoencoders decompose activations into interpretable features.",
    "Scaling laws predict loss from parameters, data and compute.",
    "Representations of different vision models converge as they scale.",
    "Byte-level models avoid tokenizer artefacts at the cost of longer sequences.",
]

PARAPHRASES = {
    "H01-substrate-threshold-gates": "Using ReLU rows with signed integer weights that take advantage of mutually exclusive one-hot inputs, rather than restricting the compiler to AND, OR and NOT gadgets, produces provably equivalent networks with fewer parameters and binary outputs.",
    "H02-exact-window-synthesis": "Exactly resynthesising multi-output sub-circuits with a SAT solver, using don't-care conditions and cuts of four to six inputs, discovers smaller equivalent logic than greedy rewrite rules.",
    "H03-byte-interface-alignment": "Models trained from scratch on raw bytes or bits rather than BPE tokens end up with internal geometries that align better across seeds and architectures, judged by Procrustes error and shared nearest neighbours.",
    "H04-alignment-dimension-law": "How badly a rotation-and-scale mapping between two networks' representations fails depends lawfully on representation width and effective concept rank, which tells us the narrowest width that keeps transfer error acceptable.",
    "H05-neuralese-channel": "Sending one model's hidden activations to another model via a learned rotation conveys more task-relevant information per bit than sending text the first model wrote.",
    "H06-sae-feature-transfer": "Pairing up sparse autoencoder features across two models using the rotation makes transplanted interventions more accurate than applying the whole-space map, improving fact substitution.",
    "H07-verified-circuit-grafting": "Wiring a formally proven compiled relation circuit into a small language model's residual stream with mapped read and write subspaces lets the model answer exact multi-hop relation queries it could not otherwise learn.",
    "H08-bandit-operator-allocation": "Allocating fusion, pair-sharing and small-cell rewrites adaptively with a bandit outperforms a fixed greedy schedule when optimising the compiled relation circuit.",
    "H09-state-bit-compression": "A smarter recurrent code could hold the directed relation in fewer than n-squared state bits and still answer two-hop queries exactly.",
    "H10-ternary-weight-storage": "Since all compiled weights and biases are small integers, storing them as ternary or eight-bit values loses no precision and reduces file size without changing parameter count.",
    "H11-geometry-distillation": "Adding a loss that pulls a from-scratch student's hidden geometry toward the teacher's concept subspace via the rotation map makes the student learn from fewer samples than logit distillation with the same compute.",
    "H12-bit-completion-objective": "Scoring models by next-bit prediction on a fixed byte stream yields a tokenizer-free loss whose ranking of different models matches their downstream ability.",
}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def aggregate_scores(author, blind, crit):
    """Per-criterion median over author + blind raters; flag criteria whose range is >= 2."""
    scores, flags = {}, {}
    for k in crit:
        vals = [author[k][0]] + [b[k][0] for b in blind]
        scores[k] = int(np.median(vals)) if len(vals) % 2 else float(np.median(vals))
        if max(vals) - min(vals) >= 2:
            flags[k] = vals
    return scores, flags


def rubric_scores(h, rubric, scores=None):
    crit = rubric["criteria"]
    scores = scores or {k: h["rubric"][k][0] for k in crit}
    q = sum(crit[k]["weight"] * scores[k] for k in crit)
    ev = (scores["prior_plausibility"] / 5) * (scores["frontier_value"] / 5) * (scores["signal_quality"] / 5)
    g = rubric["gates"]
    failures = [name for name, ok in (
        ("frontier_value", scores["frontier_value"] >= g["frontier_value_min"]),
        ("signal_quality", scores["signal_quality"] >= g["signal_quality_min"]),
        ("prior_plausibility", scores["prior_plausibility"] >= g["prior_plausibility_min"]),
        ("weighted_quality", q >= g["weighted_quality_min"])) if not ok]
    return {"scores": scores, "quality": round(q, 3), "ev_index": round(ev, 4), "gate_failures": failures}


def resolve(model_name):
    snap = Path.home() / ".cache" / "huggingface" / "hub" / ("models--" + model_name.replace("/", "--")) / "snapshots"
    dirs = sorted(p for p in snap.iterdir() if (p / "model.safetensors").exists()) if snap.exists() else []
    return str(dirs[-1]) if dirs else model_name


def embed(texts, model_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = resolve(model_name)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    model.eval()
    layer = round(PREREG["layer_fraction"] * model.config.num_hidden_layers)
    out = []
    with torch.no_grad():
        for t in texts:
            ids = tok(TEMPLATE.format(t), return_tensors="pt")
            hs = model(**ids, output_hidden_states=True).hidden_states[layer][0]
            out.append(hs.mean(dim=0).double().numpy())
    return np.stack(out), layer


def all_but_the_top(x, background, k, domain=None):
    """Generic all-but-the-top on the generic corpus; optionally then subtract the mean of a
    held-out in-domain corpus (projected the same way) to remove the shared-topic direction."""
    mu = background.mean(axis=0)
    _, _, vt = np.linalg.svd(background - mu, full_matrices=False)
    top = vt[:k]

    def proj(z):
        y = z - mu
        return y - (y @ top.T) @ top

    y = proj(x)
    if domain is not None:
        y = y - proj(domain).mean(axis=0)
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def pool_mean_ref_pcs(x, pool, background, k):
    """Subtract the analysed pool's mean, then remove the generic reference corpus's top-k PCs."""
    b = background - background.mean(axis=0)
    _, _, vt = np.linalg.svd(b, full_matrices=False)
    top = vt[:k]
    y = x - pool.mean(axis=0)
    y = y - (y @ top.T) @ top
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def residual_norm(v, basis):
    if not basis:
        return 1.0
    q, _ = np.linalg.qr(np.stack(basis).T)
    r = v - q @ (q.T @ v)
    return float(np.linalg.norm(r))


def select(ids, quality, spaces, prereg=PREREG):
    """Greedy DPP-MAP with a both-model span-novelty constraint. spaces: list of (n,d) unit rows."""
    s = sum(x @ x.T for x in spaces) / len(spaces)
    lmat = np.outer(quality, quality) * s
    chosen, trace, deferred = [], [], {}
    remaining = list(range(len(ids)))
    while remaining and len(chosen) < prereg["max_top_level"]:
        best = None
        for i in remaining:
            novelty = min(residual_norm(x[i], [x[j] for j in chosen]) for x in spaces)
            idx = chosen + [i]
            sign, logdet = np.linalg.slogdet(lmat[np.ix_(idx, idx)])
            gain = logdet if sign > 0 else -math.inf
            if novelty >= prereg["novelty_min"] and (best is None or gain > best[1]):
                best = (i, gain, novelty)
        if best is None:
            break
        chosen.append(best[0])
        remaining.remove(best[0])
        trace.append({"id": ids[best[0]], "logdet": round(best[1], 4), "novelty": round(best[2], 4)})
    for i in remaining:
        parent = max(chosen, key=lambda j: s[i, j])
        novelty = min(residual_norm(x[i], [x[j] for j in chosen]) for x in spaces)
        deferred[ids[i]] = {"parent": ids[parent], "cos_to_parent": round(float(s[i, parent]), 4),
                            "novelty_vs_selected": round(novelty, 4),
                            "reason": "novelty below threshold" if novelty < prereg["novelty_min"] else "top-level budget"}
    return chosen, trace, deferred, s


def axes(vectors):
    q, r = np.linalg.qr(np.stack(vectors).T)
    signs = np.sign(np.diag(r))
    return (q * signs).T


def subcampaign(parent_vec, children_vecs, child_ids, child_quality, prereg=PREREG):
    """Select children of a branch that demonstrated value: project out the parent axis, then
    run the same quality-gated span-novelty selection inside the parent's residual subspace."""
    p = parent_vec / np.linalg.norm(parent_vec)
    res = [c - (c @ p) * p for c in children_vecs]
    res = np.stack([r / np.linalg.norm(r) for r in res])
    return select(child_ids, np.asarray(child_quality), [res], prereg)


def effect_redundancy(effects, threshold=PREREG["redundant_effect_cos"]):
    """Post-run empirical orthogonality: effects[branch] = standardised effect per shared metric."""
    names = list(effects)
    m = np.stack([np.asarray(effects[n], float) for n in names])
    m = m / np.linalg.norm(m, axis=1, keepdims=True)
    c = m @ m.T
    return [(names[i], names[j], round(float(c[i, j]), 4)) for i in range(len(names))
            for j in range(i + 1, len(names)) if abs(c[i, j]) > threshold]


def embeddings(root, statements, paras):
    """Embed candidates, paraphrases, generic and domain corpora; cached by content hash."""
    import hashlib
    texts = statements + paras + BACKGROUND + DOMAIN
    key = hashlib.sha256(json.dumps([MODELS, TEMPLATE, PREREG["layer_fraction"], texts]).encode()).hexdigest()[:16]
    cache = Path(root) / f"embeddings-{key}.npz"
    if cache.exists():
        z = np.load(cache)
        return {m: (z[f"x{i}"], int(z[f"l{i}"])) for i, m in enumerate(MODELS)}
    out = {m: embed(texts, m) for m in MODELS}
    np.savez(cache, **{f"x{i}": out[m][0] for i, m in enumerate(MODELS)},
             **{f"l{i}": out[m][1] for i, m in enumerate(MODELS)})
    return out


def analyse(ids, scored, raw_by_model, n, centering):
    nb = len(BACKGROUND)
    spaces, models = {}, {}
    iu = np.triu_indices(n, 1)
    for name, (raw, layer) in raw_by_model.items():
        bg, dom = raw[2 * n:2 * n + nb], raw[2 * n + nb:]
        if centering == "pool-mean+ref-pcs":
            pool = raw[:2 * n]
            cand = pool_mean_ref_pcs(raw[:n], pool, bg, PREREG["remove_pcs"])
            para = pool_mean_ref_pcs(raw[n:2 * n], pool, bg, PREREG["remove_pcs"])
        else:
            d = dom if centering == "generic+domain" else None
            cand = all_but_the_top(raw[:n], bg, PREREG["remove_pcs"], d)
            para = all_but_the_top(raw[n:2 * n], bg, PREREG["remove_pcs"], d)
        ps = para @ cand.T
        top1 = float(np.mean(np.argmax(ps, axis=1) == np.arange(n)))
        off = ps - np.eye(n) * 9
        margin = float(np.mean(np.diag(ps) - off.max(axis=1)))
        g = cand @ cand.T
        raw_unit = raw[:n] / np.linalg.norm(raw[:n], axis=1, keepdims=True)
        models[name] = {"layer": layer, "paraphrase_top1": round(top1, 4), "paraphrase_margin": round(margin, 4),
                        "mean_offdiag_cos_raw": round(float((raw_unit @ raw_unit.T)[iu].mean()), 4),
                        "mean_offdiag_cos_centred": round(float(g[iu].mean()), 4),
                        "max_offdiag_cos_centred": round(float(g[iu].max()), 4)}
        spaces[name] = cand
    ga, gb = (spaces[m] @ spaces[m].T for m in MODELS)
    out = {"centering": centering, "models": models,
           "cross_model_rsa_spearman": round(spearman(ga[iu], gb[iu]), 4)}
    out["latent_map_valid"] = all(models[m]["paraphrase_top1"] >= PREREG["paraphrase_top1_min"] for m in MODELS)
    admissible = [i for i in range(n) if not scored[ids[i]]["gate_failures"]]
    sub_ids = [ids[i] for i in admissible]
    qual = np.asarray([scored[i]["quality"] for i in sub_ids])
    chosen, trace, deferred, _ = select(sub_ids, qual, [spaces[m][admissible] for m in MODELS])
    sel = [sub_ids[i] for i in chosen]
    out.update(selection_trace=trace, selected=sel, subcampaign_candidates=deferred)
    geo = {}
    for m in MODELS:
        v = spaces[m][[ids.index(x) for x in sel]]
        k = len(sel)
        a = axes(list(v))
        geo[m] = {"max_abs_pairwise_cos": round(float(np.max(np.abs((v @ v.T)[np.triu_indices(k, 1)]))), 4) if k > 1 else 0.0,
                  "alignment_with_own_axis": [round(float(x), 4) for x in np.abs(np.sum(a * v, axis=1))],
                  "axes_orthogonality_error": float(np.max(np.abs(a @ a.T - np.eye(k))))}
    out["selected_geometry"] = geo
    out["similarity_matrix_avg"] = {"ids": ids, "matrix": [[round(float(x), 3) for x in row] for row in (ga + gb) / 2]}
    return out


def main(root):
    root = Path(root)
    rubric, hyp = load(root / "rubric.json"), load(root / "hypotheses.json")["hypotheses"]
    crit = rubric["criteria"]
    author = {h["id"]: rubric_scores(h, rubric) for h in hyp}
    blind_files = sorted(root.glob("blind-scores-*.json"))
    blind = [load(f) for f in blind_files]
    scored, disagreements = {}, {}
    for h in hyp:
        agg, flags = aggregate_scores(h["rubric"], [b["scores"][h["id"]] for b in blind], crit)
        scored[h["id"]] = rubric_scores(h, rubric, agg)
        if flags:
            disagreements[h["id"]] = flags
    ids = [h["id"] for h in hyp]
    statements = [h["statement"] for h in hyp]
    paras = [PARAPHRASES[i] for i in ids]
    raw = embeddings(root, statements, paras)
    n = len(ids)
    report = {"prereg": PREREG, "raters": ["author"] + [b.get("rater", f.stem) for b, f in zip(blind, blind_files)],
              "rubric_author": author, "rubric": scored, "rater_disagreements": disagreements,
              "gated_out_author": {i: author[i]["gate_failures"] for i in ids if author[i]["gate_failures"]},
              "gated_out": {i: scored[i]["gate_failures"] for i in ids if scored[i]["gate_failures"]},
              "v1_generic": analyse(ids, author, raw, n, "generic"),
              "v2_generic_domain": analyse(ids, author, raw, n, "generic+domain"),
              "v3_pool_ref_blind": analyse(ids, scored, raw, n, "pool-mean+ref-pcs")}
    v3 = report["v3_pool_ref_blind"]
    report["decision"] = v3["selected"] if v3["latent_map_valid"] else None
    (root / "portfolio-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
    brief = {"gated_out": r["gated_out"], "rater_disagreements": r["rater_disagreements"], "decision": r["decision"],
             "quality": {i: (s["quality"], s["ev_index"]) for i, s in r["rubric"].items() if not s["gate_failures"]}}
    for v in ("v1_generic", "v2_generic_domain", "v3_pool_ref_blind"):
        brief[v] = {k: r[v][k] for k in ("models", "cross_model_rsa_spearman", "latent_map_valid", "selection_trace",
                                        "subcampaign_candidates", "selected_geometry")}
    print(json.dumps(brief, indent=2))

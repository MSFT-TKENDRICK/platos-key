"""CPU-only H04 extraction and intervention. All outputs live under the supplied directory."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from .reproduction import pilot
from .width import basis, fit_point, row_metrics

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "evidence/h04-prereg.json").read_bytes())
EXTRA = {"company_hq": "The headquarters of {} are in",
         "food_from_country": "The dish {} comes from",
         "person_plays_instrument": "The musician {} plays the"}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n",
                    encoding="utf-8", newline="\n")


def model_for(name):
    repo, rev, layer = PLAN["models"][name]
    tok = AutoTokenizer.from_pretrained(repo, revision=rev, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=torch.float32,
                                                  use_safetensors=True, attn_implementation="eager",
                                                  trust_remote_code=False).eval()
    return model, tok, model.base_model.layers[layer-1]


@torch.inference_mode()
def prefill(model, layer, entries, vectors=None):
    """Teacher-forced exact-greedy-prefix test; predictions after a mismatch are conditional."""
    seqs = [ids+target[:-1] for ids, _, target in entries]
    ids = torch.zeros((len(entries), max(map(len, seqs))), dtype=torch.long)
    mask = torch.zeros_like(ids)
    positions, logit_rows, logit_cols = [], [], []
    for i, ((prompt, pos, answer), seq) in enumerate(zip(entries, seqs, strict=True)):
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, :len(seq)] = 1
        positions.append(pos)
        logit_rows.extend([i]*len(answer))
        logit_cols.extend(range(len(prompt)-1, len(seq)))
    captured = []

    def intervene(_, args, out):
        h = out[0] if isinstance(out, tuple) else out
        idx = (torch.arange(len(entries)), positions)
        captured.append(h[idx].numpy().copy())
        if vectors is not None:
            h = h.clone()
            h[idx] = torch.as_tensor(vectors, dtype=h.dtype)
            return (h, *out[1:]) if isinstance(out, tuple) else h

    handle = layer.register_forward_hook(intervene)
    try:
        hidden = model.base_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        predicted = model.get_output_embeddings()(hidden[logit_rows, logit_cols]).argmax(-1)
    finally:
        handle.remove()
    keys, = captured
    return [s.tolist() for s in predicted.split([len(e[2]) for e in entries])], keys


def extract(name, facts, out):
    start = time.perf_counter()
    model, tok, layer = model_for(name)
    encoded, records = {}, {}
    for i, f in enumerate(facts):
        e, why = pilot.encode(tok, f, f["answer"])
        if pilot.norm(f["answer"]) in pilot.norm(f["subject"]):
            why = "answer in subject"
        if why:
            records[i] = {"excluded": why}
        else:
            encoded[i] = e
    keys = np.zeros((len(facts), model.config.hidden_size), dtype=np.float32)
    order = sorted(encoded, key=lambda i: len(encoded[i][0])+len(encoded[i][2]))
    for k in range(0, len(order), 16):
        rows = order[k:k+16]
        preds, keys[rows] = prefill(model, layer, [encoded[i] for i in rows])
        for i, pred in zip(rows, preds, strict=True):
            records[i] = {"target": encoded[i][2], "argmax": pred}
    np.save(out / f"{name}.npy", keys)
    save(out / f"{name}.json", {"rows": [records[i] for i in range(len(facts))],
                                 "seconds": time.perf_counter()-start})
    print("extracted", name, len(order), flush=True)


def swap_outputs(model, layer, pairs, vecs):
    results = []
    for k in range(0, len(pairs), 16):
        batch = pairs[k:k+16]
        pred, _ = prefill(model, layer, [p[2] for p in batch],
                          None if vecs is None else vecs[k:k+len(batch)])
        results.extend(pred)
    return results


def measure(pair, facts, out):
    start = time.perf_counter()
    donor, recip = pair.split("-")
    x, y = [np.load(out / f"{role}.npy") for role in (donor, recip)]
    ra, rb = [json.loads((out / f"{role}.json").read_bytes())["rows"] for role in (donor, recip)]
    eligible = [i for i in range(len(facts)) if "target" in ra[i] and "target" in rb[i]]
    splits = pilot.split_subjects(facts, eligible)
    tr, te = splits["train"], splits["test"]
    xt, yt = x[tr], y[tr]
    mu = yt.mean(axis=0, dtype=float)
    lambdas = np.linalg.svd(yt-mu, compute_uv=False)**2
    model, tok, layer = model_for(recip)
    jointly = [i for i in te if all(r[i]["target"] == r[i]["argmax"] for r in (ra, rb))]
    pairs = pilot.swaps(facts, jointly, tok, 44)
    src = [p[0] for p in pairs]
    anchors = {name: swap_outputs(model, layer, pairs, v) for name, v in
               (("no_swap", None), ("identity", y[[p[1] for p in pairs]]), ("self", y[src]))}
    if anchors["identity"] != anchors["no_swap"]:
        raise ValueError("identity patch changed conditional greedy predictions")
    result = {"pair": pair, "splits": splits, "jointly_recalled_test": jointly,
              "swaps": [[i, j, entry[2]] for i, j, entry in pairs], "anchors": anchors,
              "lambda": lambdas.tolist(), "points": []}
    widths = sorted(PLAN["widths_fit"]+PLAN["widths_holdout"])
    for method in PLAN["methods"]:
        a = basis(xt, method, max(widths), 42)
        b = basis(yt, method, max(widths), 43)
        for d in widths:
            point = {"method": method, "d": d}
            for control in ("aligned", "shuffled", "random"):
                mapper = fit_point(xt, yt, a, b, d, control)
                pred = mapper(x[te])
                err, en, cos = row_metrics(pred, y[te], mu)
                point[control] = {"err2": err.tolist(), "energy": en.tolist(), "cos": cos.tolist(),
                                  "argmax": swap_outputs(model, layer, pairs, mapper(x[src]))}
            result["points"].append(point)
            print(pair, method, d, len(pairs), flush=True)
    result["seconds"] = time.perf_counter()-start
    save(out / f"{pair}.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("stages", nargs="+", choices=["facts", *PLAN["models"], *PLAN["pairs"], "seal"])
    args = p.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    pilot.TEMPLATES.update(EXTRA)
    for stage in args.stages:
        run_stage(out, stage)


def run_stage(out, stage):
    if stage == "facts":
        facts, sources = pilot.load_facts()
        save(out / "facts.json", {"facts": facts, "sources": sources, "templates": pilot.TEMPLATES})
    elif stage == "seal":
        names = ["facts.json", *(n+ext for n in PLAN["models"] for ext in (".json", ".npy")),
                 *(n+".json" for n in PLAN["pairs"])]
        save(out / "manifest.json", {"sha256": {n: hashlib.sha256((out/n).read_bytes()).hexdigest()
                                                for n in names}, "python": platform.python_version(),
                                     "machine": platform.machine(), "numpy": np.__version__,
                                     "torch": torch.__version__, "transformers": transformers.__version__,
                                     "device": "cpu", "threads": 2, "dtype": "float32"})
    else:
        facts = json.loads((out / "facts.json").read_bytes())["facts"]
        if stage in PLAN["models"]:
            extract(stage, facts, out)
        else:
            measure(stage, facts, out)


if __name__ == "__main__":
    main()

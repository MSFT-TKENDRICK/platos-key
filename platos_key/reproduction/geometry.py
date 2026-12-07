"""Post-hoc identifiability diagnostic; never used to fit a map or select layers."""

import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from pilot import BATCH, MODELS, decode_batch, encode, load_model, norm, peak_mib


def describe(train, test):
    mu = train.mean(0)
    x, y = train - mu, test - mu
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    tol = max(x.shape) * np.finfo(x.dtype).eps * s[0]
    rank = int(np.sum(s > tol))
    projection = (y @ vt[:rank].T) @ vt[:rank]
    denom = np.square(y).sum()
    if not denom:
        raise ValueError("Held-out keys have zero energy about the training mean")
    return {"train_rows": len(x), "width": x.shape[1], "centered_train_rank": rank,
            "rank_tolerance": float(tol), "test_rows": len(y),
            "test_centered_energy_outside_train_span": float(np.square(y - projection).sum() / denom)}


def main():
    t = time.perf_counter()
    torch.set_num_threads(4)
    path = Path("results") / "geography-pilot.json"
    raw = path.read_bytes()
    result = json.loads(raw)
    if result["status"] != "scored held-out swaps":
        raise ValueError("No validation-selected layers to diagnose")
    facts, splits = result["facts"], result["split_rows"]
    train, test = splits["train"], splits["test"]
    ids = train + test
    out = {"source_sha256": hashlib.sha256(raw).hexdigest(),
           "train_distinct_subjects": len({norm(facts[i]["subject"]) for i in train}),
           "test_distinct_subjects": len({norm(facts[i]["subject"]) for i in test}),
           "population": "all jointly recalled held-out test rows, weighted by centered squared energy",
           "tolerance": "max(train_rows,width) * eps(float64) * leading singular value"}
    for role, layer in zip(MODELS, result["selected_layers"]):
        if result["models"][role] != list(MODELS[role]):
            raise ValueError(f"{role} model in result does not match configured identity")
        model, tok = load_model(role)
        enc = {}
        for i in ids:
            entry, error = encode(tok, facts[i], facts[i]["answer"])
            if error or entry[1] != facts[i][role]["subject_token_index"]:
                raise ValueError(f"Cannot reproduce subject token for row {i}")
            enc[i] = entry
        order = sorted(ids, key=lambda i: len(enc[i][0]))
        keys = {}
        for b in range(0, len(order), BATCH):
            batch = order[b:b+BATCH]
            _, h = decode_batch(model, tok, [enc[i] for i in batch], capture=[layer], budget=1)
            keys.update(zip(batch, h[layer]))
        out[role] = describe(*(np.stack([keys[i] for i in group]).astype(np.float64) for group in (train, test)))
        out[role]["layer"] = layer
        del model, tok
        gc.collect()
    out.update(wall_seconds=time.perf_counter() - t, peak_process_mib=peak_mib())
    target = path.with_name("geography-geometry.json")
    target.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

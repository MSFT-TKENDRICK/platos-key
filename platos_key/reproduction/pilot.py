"""A bounded, subject-held-out Plato's Key experiment on two frozen base LMs."""

import gc
import hashlib
import json
import platform
import random
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import psutil
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


MODELS = {
    "donor": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", [6, 12]),
    "recipient": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49", [8, 16]),
}
DATA_REV = "1b9ec3cf2b8368e42bde7e80fcef384312a6ec07"
TEMPLATES = {
    "city_in_country": "The city of {} is in the country of",
    "country_capital_city": "The capital city of {} is",
    "country_currency": "The official currency of {} is the",
    "country_language": "People in {} speak",
    "country_largest_city": "The largest city in {} is",
    "landmark_in_country": "The landmark {} is in the country of",
    "landmark_on_continent": "The landmark {} is on the continent of",
}
SEED, RELATION_CAP, BATCH, MAX_TOKENS = 42, 128, 8, 6
MIN_SUBJECTS, MIN_SWAPS = (16, 6, 6), 6
SPLITS = ("train", "validation", "test")


def norm(text):
    return unicodedata.normalize("NFC", text.strip()).casefold()


def load_facts():
    facts, sources = [], {}
    for relation, template in TEMPLATES.items():
        url = f"https://raw.githubusercontent.com/evandez/relations/{DATA_REV}/data/factual/{relation}.json"
        with urlopen(url, timeout=30) as response:
            data = response.read()
        samples = json.loads(data)["samples"]
        rows = [(s["subject"], s["object"]) for s in samples]
        rows.sort(key=lambda r: hashlib.sha256(f"{SEED}|{relation}|{r[0]}|{r[1]}".encode()).digest())
        sources[relation] = {
            "url": url, "sha256": hashlib.sha256(data).hexdigest(),
            "source_rows": len(rows), "sampled_rows": min(len(rows), RELATION_CAP),
        }
        for subject, answer in rows[:RELATION_CAP]:
            facts.append({"relation": relation, "subject": subject, "answer": answer,
                          "prompt": template.format(subject)})
    return facts, sources


def encode(tok, fact, answer):
    prompt, subject = fact["prompt"], fact["subject"]
    start = len(TEMPLATES[fact["relation"]].split("{}")[0])
    end = start + len(subject)
    if prompt[start:end] != subject:
        raise ValueError(f"Incorrect subject span: {prompt}")
    encoded = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
    positions = [i for i, (a, b) in enumerate(encoded.offset_mapping) if a < end and b > start]
    if not positions or encoded.offset_mapping[positions[-1]][1] != end:
        return None, "subject boundary not a token boundary"
    ids, pos = encoded.input_ids, positions[-1]
    if pos == 0 or pos >= len(ids) - 1:
        return None, "subject at first or final prompt token"
    full = tok(prompt + " " + answer, add_special_tokens=True).input_ids
    expected = full[len(ids):]
    if full[:len(ids)] != ids or not expected:
        return None, "answer boundary not a token boundary"
    if len(expected) > MAX_TOKENS:
        return None, "answer exceeds generation budget"
    return (ids, pos, expected), None


def decode_batch(model, tok, entries, capture=(), patch=None, budget=MAX_TOKENS):
    """Capture/replace post-block residuals on the prompt pass, never on a decode step."""
    n = len(entries)
    width = max(len(ids) for ids, _, _ in entries)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((n, width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    positions = []
    for i, (tokens, pos, _) in enumerate(entries):
        offset = width - len(tokens)
        ids[i, offset:] = torch.tensor(tokens)
        mask[i, offset:] = 1
        positions.append(offset + pos)
    rows = torch.arange(n)
    captures, visited = {}, set()
    layers = set(capture) | ({patch[0]} if patch is not None else set())

    def hook(layer):
        def intervene(_module, _args, output):
            if layer in visited:
                return
            visited.add(layer)
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[:2] != ids.shape:
                raise RuntimeError(f"Expected prefill, got {h.shape} for {ids.shape}")
            if layer in capture:
                captures[layer] = h[rows, positions].float().cpu().numpy().copy()
            if patch is not None and layer == patch[0]:
                new = h.clone()
                new[rows, positions] = torch.as_tensor(patch[1], dtype=h.dtype, device=h.device)
                return (new, *output[1:]) if isinstance(output, tuple) else new
        return intervene

    config = GenerationConfig(max_new_tokens=budget, do_sample=False, num_beams=1,
                              use_cache=True, pad_token_id=pad, eos_token_id=tok.eos_token_id)
    with torch.inference_mode(), ExitStack() as stack:
        for layer in layers:
            handle = model.model.layers[layer - 1].register_forward_hook(hook(layer))
            stack.callback(handle.remove)
        generated = model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
    if visited != layers:
        raise RuntimeError(f"Missing residual hooks: {layers - visited}")
    return generated[:, width:].tolist(), captures


def baseline(model, tok, facts, role):
    layers = MODELS[role][2]
    dims = model.config.hidden_size
    keys = {l: np.full((len(facts), dims), np.nan, np.float32) for l in layers}
    encoded = {}
    records = []
    for i, f in enumerate(facts):
        record = {}
        if norm(f["answer"]) in norm(f["subject"]):
            record["excluded"] = "answer in subject"
        else:
            entry, error = encode(tok, f, f["answer"])
            if error is not None:
                record["excluded"] = error
            else:
                encoded[i] = entry
                record.update(subject_token_index=entry[1], answer_ids=entry[2])
        records.append(record)
    order = sorted(encoded, key=lambda i: len(encoded[i][0]))
    for b in range(0, len(order), BATCH):
        idx = order[b:b+BATCH]
        seqs, hs = decode_batch(model, tok, [encoded[i] for i in idx], capture=layers)
        for l in layers:
            keys[l][idx] = hs[l]
        for i, seq in zip(idx, seqs):
            target = encoded[i][2]
            records[i].update(correct=seq[:len(target)] == target,
                              generated=tok.decode(seq, skip_special_tokens=True))
    return records, keys


def split_subjects(facts, both):
    subjects = sorted({norm(facts[i]["subject"]) for i in both})
    random.Random(SEED).shuffle(subjects)
    a, b = int(.55 * len(subjects)), int(.75 * len(subjects))
    groups = [set(subjects[:a]), set(subjects[a:b]), set(subjects[b:])]
    return {k: [i for i in both if norm(facts[i]["subject"]) in g] for k, g in zip(SPLITS, groups)}


def swaps(facts, ids, tok, seed):
    rng = random.Random(seed)
    pairs = []
    for i in ids:
        f = facts[i]
        a = norm(f["answer"])
        possible = []
        for j in ids:
            g = facts[j]
            b = norm(g["answer"])
            if (f["relation"] != g["relation"] or norm(f["subject"]) == norm(g["subject"])
                    or a.startswith(b) or b.startswith(a)):
                continue
            entry, error = encode(tok, g, f["answer"])
            if error is None:
                possible.append((i, j, entry))
        if possible:
            pairs.append(rng.choice(possible))
    return pairs


def fit(a, b, control=None):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    mu_a, mu_b = a.mean(0), b.mean(0)
    x, y = a - mu_a, b - mu_b
    na, nb = np.linalg.norm(x), np.linalg.norm(y)
    if na == 0 or nb == 0:
        raise ValueError("Degenerate centered training keys")
    rng = np.random.default_rng(SEED)
    if control == "random":
        rows, cols = b.shape[1], a.shape[1]
        q, r = np.linalg.qr(rng.normal(size=(max(rows, cols), min(rows, cols))))
        q *= np.where(np.diag(r) >= 0, 1, -1)
        R = q if rows >= cols else q.T
    else:
        if control == "shuffled":
            y = y[rng.permutation(len(y))]
        u, _, vt = np.linalg.svd(y.T @ x, full_matrices=False)
        R = u @ vt
    scale = nb / na
    return lambda v: ((np.asarray(v, dtype=np.float64) - mu_a) @ R.T * scale + mu_b).astype(np.float32), float(scale)


def score(model, tok, facts, pairs, layer=None, vectors=None):
    outputs = []
    for start in range(0, len(pairs), BATCH):
        batch = pairs[start:start+BATCH]
        seqs, _ = decode_batch(model, tok, [p[2] for p in batch],
                               patch=None if vectors is None else (layer, vectors[start:start+BATCH]))
        for (i, j, (_, _, target)), seq in zip(batch, seqs):
            outputs.append({"donor_row": i, "recipient_row": j, "relation": facts[i]["relation"],
                            "hit": seq[:len(target)] == target,
                            "generated": tok.decode(seq, skip_special_tokens=True)})
    return outputs


def metrics(outputs):
    counts = defaultdict(lambda: [0, 0])
    for o in outputs:
        group = counts[o["relation"]]
        group[0] += o["hit"]
        group[1] += 1
    hits = sum(g[0] for g in counts.values())
    return {"hits": hits, "n": len(outputs), "micro": hits/len(outputs),
            "macro": sum(h/n for h, n in counts.values())/len(counts),
            "by_relation_hits_n": dict(counts)}


def experiment(model, tok, facts, both, keys, result):
    ids = split_subjects(facts, both)
    result["split_rows"] = ids
    ns = [len({norm(facts[i]["subject"]) for i in ids[k]}) for k in SPLITS]
    val, test = [swaps(facts, ids[k], tok, s) for k, s in (("validation", 43), ("test", 44))]
    result.update(split_subject_counts=dict(zip(SPLITS, ns)), validation_swaps=len(val), test_swaps=len(test))
    if any(n < m for n, m in zip(ns, MIN_SUBJECTS)) or min(len(val), len(test)) < MIN_SWAPS:
        result["status"] = "insufficient jointly recalled subjects or swaps; no map fitted"
        return
    train = ids["train"]
    ka, kb = keys["donor"], keys["recipient"]
    grid = []
    for a in MODELS["donor"][2]:
        for b in MODELS["recipient"][2]:
            mapper, scale = fit(ka[a][train], kb[b][train])
            output = score(model, tok, facts, val, b, mapper(ka[a][[p[0] for p in val]]))
            grid.append(dict(donor_layer=a, recipient_layer=b, scale=scale, **metrics(output)))
    best = max(grid, key=lambda g: g["hits"])
    a, b = best["donor_layer"], best["recipient_layer"]
    result.update(validation_grid=grid, selected_layers=[a, b], test={})
    src = [p[0] for p in test]
    same = [p[1] for p in test]
    for method in ("no_swap", "identity_patch", "self_swap", "rotation", "random", "shuffled"):
        if method == "no_swap":
            vectors = None
        elif method == "identity_patch":
            vectors = kb[b][same]
        elif method == "self_swap":
            vectors = kb[b][src]
        else:
            mapper, _ = fit(ka[a][train], kb[b][train], None if method == "rotation" else method)
            vectors = mapper(ka[a][src])
        outputs = score(model, tok, facts, test, b, vectors)
        result["test"][method] = dict(metrics(outputs), outputs=outputs)
        print(method, metrics(outputs), flush=True)
    if result["test"]["identity_patch"]["outputs"] != result["test"]["no_swap"]["outputs"]:
        raise RuntimeError("Replacing the recipient key with its own cached key changed greedy decoding")
    result["status"] = "scored held-out swaps"


def peak_mib():
    mem = psutil.Process().memory_info()
    if hasattr(mem, "peak_wset"):
        return mem.peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def load_model(role):
    name, rev, _ = MODELS[role]
    tok = AutoTokenizer.from_pretrained(name, revision=rev, use_fast=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=rev, dtype=torch.float32, use_safetensors=True,
        trust_remote_code=False, attn_implementation="eager",
    ).eval()
    return model, tok


def main():
    start = time.perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    facts, sources = load_facts()
    result = {
        "study": "Hazy Research Plato's Key; reduced one-direction geography pilot",
        "models": MODELS, "sources": sources, "templates": TEMPLATES, "seed": SEED,
        "relation_cap": RELATION_CAP, "batch_size": BATCH, "min_subjects": MIN_SUBJECTS,
        "min_swaps": MIN_SWAPS, "max_new_tokens": MAX_TOKENS, "decoding": "greedy, exact answer token prefix",
        "runtime": {"device": "cpu", "dtype": "float32", "threads": 4,
                    "platform": platform.platform(), "architecture": platform.machine(),
                    "python": platform.python_version(), "torch": torch.__version__,
                    "numpy": np.__version__, "transformers": transformers.__version__},
        "facts": facts, "eligibility": {}, "seconds_by_role": {},
    }
    keys = {}
    for role, (name, _, _) in MODELS.items():
        t = time.perf_counter()
        model, tok = load_model(role)
        print(f"Loaded {role}: {name}. Collecting greedy answers and residuals.", flush=True)
        records, keys[role] = baseline(model, tok, facts, role)
        for fact, record in zip(facts, records):
            fact[role] = record
        result["eligibility"][role] = dict(Counter(
            "correct" if r.get("correct") else r.get("excluded", "incorrect") for r in records))
        print(role, result["eligibility"][role], flush=True)
        result["seconds_by_role"][role] = time.perf_counter() - t
        if role == "donor":
            del model, tok
            gc.collect()
    both = [i for i, f in enumerate(facts) if all(f[r].get("correct") for r in MODELS)]
    result["joint_correct"] = len(both)
    experiment(model, tok, facts, both, keys, result)
    result.update(wall_seconds=time.perf_counter() - start, peak_process_mib=peak_mib())
    path = Path("results") / "geography-pilot.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["status"], path, f"joint={len(both)}", flush=True)


if __name__ == "__main__":
    main()

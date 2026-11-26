"""Task 2B associative-recall training and inference sweeps."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from course_data.scripts.mqar_generator import make_example
from pa4.common import DATA, RESULTS, ROOT, device_metadata, read_records, sync, timed_repetitions, write_json


WIDTH = 128
HEADS = 4
DIM = 32
BATCH = 32
UPDATES = 4500
CHECKPOINT_STEPS = (500, 1000, 1500, 2000, 3000, 4500)
LOADS = (4, 8, 16)
REGIMES = ("near", "far", "mixed")
SEEDS = (6304, 6305, 6306)
TRAIN = DATA / "mqar" / "train_arrays"
CONDITIONS = (
    *(("dense", k, "mixed") for k in LOADS), ("dense", 16, "near"),
    *(("window", k, "near") for k in LOADS), ("window", 16, "mixed"),
    *(("linear", k, "mixed") for k in LOADS), ("dilated", 4, "mixed"), ("dilated", 16, "mixed"),
    ("curriculum", 16, "mixed"),
)


def training_path(k, regime):
    return TRAIN / f"K{k}_{regime}.npz"


def materialize_stream(k, regime):
    path = training_path(k, regime)
    count = UPDATES * BATCH
    shapes = (("tokens", (count, 256)), ("queries", (count, k)), ("answers", (count, k)))
    if path.exists():
        with np.load(path) as existing:
            if all(existing[name].shape == shape for name, shape in shapes) and {"sources", "distances"} <= set(existing.files):
                return path.name
            arrays = {name: existing[name] for name, _ in shapes}
    else:
        arrays = {name: np.empty(shape, np.uint8) for name, shape in shapes}
        for index in range(count):
            row = make_example("train", k, regime, index)
            arrays["tokens"][index] = row["tokens"]
            arrays["queries"][index] = row["query_positions"]
            arrays["answers"][index] = row["answer_ids"]
    tokens, queries, answers = (arrays[key] for key in ("tokens", "queries", "answers"))
    matches = np.take_along_axis(tokens, queries, axis=1)[..., None] == tokens[:, None, :2 * k:2]
    if not (matches.sum(-1) == 1).all():
        raise ValueError(f"Invalid query-to-source alignment in {path.name}")
    sources = (2 * matches.argmax(-1)).astype(np.uint8)
    distances = queries.astype(np.int16) - sources
    maximum = 63 if regime == "near" else 250
    if not ((distances >= 1) & (distances <= maximum)).all() or not np.array_equal(
        np.take_along_axis(tokens, sources + 1, axis=1), answers,
    ):
        raise ValueError(f"Invalid source distances or answer labels in {path.name}")
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays, sources=sources, distances=distances.astype(np.uint8))
    temporary.replace(path)
    return path.name


def prepare(workers):
    TRAIN.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(materialize_stream, k, regime) for k, regime in product(LOADS, ("near", "mixed"))]
        for job in jobs:
            print(f"Prepared {job.result()}", flush=True)


def linear_attention(q, k, v):
    original_shape = q.shape
    length = original_shape[-2]
    chunk = 32
    padding = (-length) % chunk
    q = F.pad(F.elu(q.float()) + 1, (0, 0, 0, padding)).unflatten(-2, (-1, chunk))
    k = F.pad(F.elu(k.float()) + 1, (0, 0, 0, padding)).unflatten(-2, (-1, chunk))
    values = F.pad(v.float(), (0, 0, 0, padding)).unflatten(-2, (-1, chunk))
    keys_values = k.transpose(-1, -2) @ values
    keys_sum = k.sum(-2).unsqueeze(-1)
    prior_kv = F.pad(keys_values[..., :-1, :, :].cumsum(-3), (0, 0, 0, 0, 1, 0))
    prior_k = F.pad(keys_sum[..., :-1, :, :].cumsum(-3), (0, 0, 0, 0, 1, 0))
    within = (q @ k.transpose(-1, -2)).tril()
    output = (within @ values + q @ prior_kv) / (within.sum(-1, keepdim=True) + q @ prior_k).clamp_min(1e-6)
    return output.flatten(-3, -2)[..., :length, :].to(v.dtype)


def attention_mask(kind, length, device):
    if kind not in ("window", "dilated"):
        return None
    positions = torch.arange(length, device=device)
    offset = positions[:, None] - positions[None, :]
    window = (offset >= 0) & (offset < 64)
    if kind == "window":
        return window
    dilated = (offset >= 0) & (offset <= 252) & (offset.remainder(4) == 0)
    return torch.stack((window, window, dilated, dilated))


def attends(kind, q, k, v, mask=None):
    if kind == "linear":
        return linear_attention(q, k, v)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.projection = nn.Linear(WIDTH, WIDTH)
        self.mlp_norm = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, WIDTH * 4), nn.GELU(), nn.Linear(WIDTH * 4, WIDTH))

    def forward(self, x, kind, mask):
        q, k, v = self.qkv(self.attn_norm(x)).unflatten(-1, (3, HEADS, DIM)).unbind(-3)
        attended = attends(kind, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), mask)
        x = x + self.projection(attended.transpose(1, 2).flatten(-2))
        return x + self.mlp(self.mlp_norm(x))


class RecallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(2))
        p = torch.arange(256).float().unsqueeze(1)
        phase = p / (10000 ** (torch.arange(0, WIDTH, 2).float() / WIDTH))
        self.register_buffer("positional", torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1))
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 256)

    def forward(self, inputs, queries, kind, mask):
        x = self.embedding(inputs) + self.positional
        for block in self.blocks:
            x = block(x, kind, mask)
        selected = x.gather(1, queries.unsqueeze(-1).expand(-1, -1, WIDTH))
        return self.head(self.norm(selected))


def training_tensors(k, regime, device, smoke):
    if smoke:
        rows = [make_example("train", k, regime, i) for i in range(2 * BATCH)]
        arrays = {name: [row[field] for row in rows] for name, field in (
            ("tokens", "tokens"), ("queries", "query_positions"), ("answers", "answer_ids"),
        )}
        return tuple(torch.tensor(arrays[name], dtype=torch.uint8, device=device) for name in ("tokens", "queries", "answers"))
    with np.load(training_path(k, regime)) as arrays:
        return tuple(torch.from_numpy(arrays[name]).to(device) for name in ("tokens", "queries", "answers"))


def evaluation_data(split, device, smoke):
    data = read_records(DATA / "mqar" / f"mqar_{split}.jsonl.gz")
    prepared = {}
    for k, regime in product(LOADS, REGIMES):
        group = [row for row in data if row["K"] == k and row["regime"] == regime]
        group = group[:BATCH] if smoke else group
        prepared[k, regime] = (
            [row["id"] for row in group],
            *(torch.tensor([row[field] for row in group], device=device)
              for field in ("tokens", "query_positions", "answer_ids", "distances")),
        )
    return prepared


def training_precision(device):
    if device.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def evaluate(model, data, kind, mask, device, precision, save_examples=False):
    summary = []
    model.eval()
    with torch.inference_mode(), torch.autocast(device.type, dtype=precision, enabled=device.type == "cuda"):
        for (k, regime), (ids, tokens, queries, answers, distances) in data.items():
            correct = []
            loss_sum = 0.0
            for start in range(0, len(ids), BATCH):
                selection = slice(start, start + BATCH)
                logits = model(tokens[selection], queries[selection], kind, mask)
                targets = answers[selection]
                loss_sum += F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum").item()
                correct.append(logits.argmax(-1).eq(targets))
            correct = torch.cat(correct)
            bins = []
            for lo, hi in ((0, 32), (32, 64), (64, 128), (128, 256)):
                selected = (distances >= lo) & (distances < hi)
                bins.append({"lower": lo, "upper_exclusive": hi, "count": selected.sum().item(),
                             "correct": (correct & selected).sum().item()})
            row = {"K": k, "regime": regime, "count": correct.numel(), "correct": correct.sum().item(),
                   "mean_loss": loss_sum / correct.numel(), "label_space_chance": 1 / 64,
                   "present_values_chance": 1 / k, "distance_bins": bins}
            if save_examples:
                row.update(ids=ids, query_correct=correct.cpu().tolist())
            summary.append(row)
    model.train()
    return summary


def curriculum_plan(folder, smoke):
    plan = {"comparator": "dense K16 mixed", "extra_state_bytes": 0,
            "attention_pairs_all_heads": HEADS * 256 * 257 // 2,
            "prediction": "Faster acquisition of near recall, with possible delay in far recall"}
    if smoke:
        return plan | {"near_updates": 1500, "mixed_updates": 3000}
    candidates = (500, 1000, 1500)
    candidate_scores = dict.fromkeys(candidates, 0.0)
    evidence = []
    for seed in SEEDS:
        accuracies = {}
        for training_regime in ("near", "mixed"):
            path = folder / f"dense_K16_{training_regime}_{seed}.json"
            rows = json.loads(path.read_text(encoding="utf-8"))["development"]
            for row in rows:
                if row["step"] in candidates:
                    score = next(x for x in row["evaluation"] if x["K"] == 16 and x["regime"] == "near")
                    accuracies[training_regime, row["step"]] = score["correct"] / score["count"]
        for step in candidates:
            near_only = accuracies["near", step]
            mixed = accuracies["mixed", step]
            candidate_scores[step] += (near_only - mixed) / len(SEEDS)
            evidence.append({"seed": seed, "step": step, "near_only_accuracy": near_only, "mixed_accuracy": mixed})
    near = max(candidates, key=candidate_scores.__getitem__)
    return plan | {"near_updates": near, "mixed_updates": UPDATES - near,
                   "rule": "Maximize the near-development advantage of the dense near-only control over the dense mixed model across matched seeds. Break ties with the earlier checkpoint.",
                   "candidate_mean_advantages": candidate_scores, "baseline_development": evidence}


def train_one(kind, k, regime, seed, device, smoke, development, test):
    folder = RESULTS / "task2" / ("mqar_smoke" if smoke else "mqar")
    name = f"{kind}_K{k}_{regime}_{seed}"
    path = folder / f"{name}.json"
    if path.exists():
        return
    intervention = None
    if kind == "curriculum":
        saved_plan = folder.parent / ("mqar_intervention_smoke.json" if smoke else "mqar_intervention_plan.json")
        if saved_plan.exists():
            intervention = json.loads(saved_plan.read_text(encoding="utf-8"))
        else:
            intervention = curriculum_plan(folder, smoke)
            write_json(saved_plan, intervention)
    torch.manual_seed(seed)
    model = RecallModel().to(device)
    implementation = "dense" if kind == "curriculum" else kind
    mask = attention_mask(implementation, 256, device)
    stream = training_tensors(k, regime, device, smoke)
    near = training_tensors(k, "near", device, smoke) if kind == "curriculum" else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=.01, fused=device.type == "cuda")
    precision = training_precision(device)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096, enabled=precision == torch.float16)
    overflows = []
    updates = 2 if smoke else UPDATES
    curve, dev_curve = [], []
    train_seconds = 0.0
    sync(device)
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(1, updates + 1):
        lr_factor = step / 200 if step <= 200 else 1 - .85 * (step - 200) / (UPDATES - 200)
        optimizer.param_groups[0]["lr"] = 8e-4 * lr_factor
        batch = slice((step - 1) * BATCH, step * BATCH)
        dataset = near if near is not None and step <= intervention["near_updates"] else stream
        tokens, queries, targets = (array[batch].long() for array in dataset)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=precision, enabled=device.type == "cuda"):
            logits = model(tokens, queries, implementation, mask)
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            overflows.append(step)
        curve.append(loss.detach())
        if step in CHECKPOINT_STEPS or step == updates:
            sync(device)
            train_seconds += time.perf_counter() - start
            dev_curve.append({"step": step, "evaluation": evaluate(model, development, implementation, mask, device, precision)})
            sync(device)
            start = time.perf_counter()
            print(f"{name}: {step}/{updates}", flush=True)
    train_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    test_result = evaluate(model, test, implementation, mask, device, precision, save_examples=True)
    mask_control = evaluate(model, test, "window", attention_mask("window", 256, device), device, precision, True) if kind == "dense" else None
    checkpoint = ROOT / "checkpoints" / ("mqar_smoke" if smoke else "mqar") / f"{name}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(checkpoint)
    result = {"smoke": smoke, "kind": kind, "K": k, "training_regime": regime, "seed": seed,
              "steps": updates, "training_seconds": train_seconds, "peak_allocated_bytes": train_peak,
              "compute_precision": str(precision), "overflowed_updates": overflows,
              "trainable_parameters": sum(x.numel() for x in model.parameters()),
              "loss_by_update": torch.stack(curve).tolist(), "development": dev_curve,
              "final_test": test_result, "test_time_mask_control": mask_control,
              "checkpoint": str(checkpoint.relative_to(ROOT)), "environment": device_metadata(device)}
    if intervention is not None:
        result["intervention"] = intervention
    write_json(path, result)


def inference_sweep(device, smoke):
    rng = torch.Generator(device=device).manual_seed(SEEDS[0])
    output = []
    for length in ((256,) if smoke else (256, 1024, 4096, 8192)):
        qkv = [torch.randn((2, HEADS, length, DIM), device=device, dtype=torch.float16, generator=rng) for _ in range(3)]
        for kind in ("dense", "window", "dilated", "linear"):
            mask = None
            try:
                mask = attention_mask(kind, length, device)
                timing = {"status": "ok", **timed_repetitions(lambda: attends(kind, *qkv, mask), device, 2 if smoke else 10)}
            except torch.cuda.OutOfMemoryError as exc:
                timing = {"status": "out_of_memory", "error_message": str(exc)}
            pairs = 4 * length * (length + 1) // 2 if kind == "dense" else None
            if mask is not None:
                pairs = mask.sum().item() * (4 if kind == "window" else 1)
            output.append({"length": length, "kind": kind, "attention_pairs_all_heads": pairs,
                           "mask_bytes": 0 if mask is None else mask.numel() * mask.element_size(),
                           "recurrent_state_bytes_per_layer_per_sequence": 4 * HEADS * (DIM * DIM + DIM) if kind == "linear" else 0,
                           "full_chunk_intermediates_materialized": kind == "linear", **timing})
    write_json(RESULTS / "task2" / ("mqar_sweep_smoke.json" if smoke else "mqar_sweep.json"), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train", "sweep"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.workers)
        return
    device = torch.device(args.device)
    if args.action == "sweep":
        inference_sweep(device, args.smoke)
        return
    development = evaluation_data("development", device, args.smoke)
    test = evaluation_data("test", device, args.smoke)
    conditions = [(method, 16 if method == "curriculum" else 4, "mixed") for method in (
        "dense", "window", "linear", "dilated", "curriculum",
    )] if args.smoke else CONDITIONS
    for kind, k, regime in conditions:
        for seed in SEEDS[:1] if args.smoke else SEEDS:
            train_one(kind, k, regime, seed, device, args.smoke, development, test)


if __name__ == "__main__":
    main()

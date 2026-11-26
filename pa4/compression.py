"""Task 1 pruning, weight quantization, and paired evaluation."""

import argparse
import heapq
import json
import math
import re
import time
from itertools import product

import numpy as np
import torch
from torch.nn import functional as F

from pa4.common import DATA, MODELS, RESULTS, SEED, device_metadata, load_model, read_records, sync, timed_repetitions, write_json, write_records


PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
GROUP = 128
GRID = (0.0, .25, .5, .75, 1.0)
BITS = (2, 3, 4, 8)
SUITES = ("wikitext2_test", "c4_validation")


def eligible(model):
    layers = {name: module for name, module in model.named_modules()
              if name.startswith("model.layers.") and name.rsplit(".", 1)[-1] in PROJECTIONS
              and isinstance(module, torch.nn.Linear)}
    assert len(layers) == model.config.num_hidden_layers * len(PROJECTIONS)
    assert len({id(layer.weight) for layer in layers.values()}) == len(layers)
    return layers


def quantize(weight, bits):
    width = weight.shape[1]
    groups = F.pad(weight.float(), (0, (-width) % GROUP)).unflatten(1, (-1, GROUP))
    low, high = groups.amin(-1, keepdim=True).clamp_max(0), groups.amax(-1, keepdim=True).clamp_min(0)
    limit = (1 << bits) - 1
    scale = ((high - low) / limit).clamp_min(2 ** -24).half().float()
    zero = (-low / scale).round().clamp(0, limit)
    integer = (groups / scale).round().add_(zero).clamp_(0, limit)
    return ((integer - zero) * scale).flatten(1)[:, :width]


def packed_bytes(weight, bits, scaled):
    rows, columns = weight.shape
    groups = rows * math.ceil(columns / GROUP)
    return groups * (GROUP * bits // 8 + 3) + (2 * columns if scaled else 0)


def scale_for(inputs, exponent):
    scales = inputs.float().abs().mean(0).clamp_min(1e-6).pow(exponent)
    return (scales / (scales.max() * scales.min()).sqrt()).half().float()


def relative_error(actual, reference):
    return (actual - reference).square().mean().div(reference.square().mean().clamp_min(1e-12)).item()


@torch.inference_mode()
def collect_activations(model, layers, rows, device):
    stats = {name: {"squared": torch.zeros(layer.in_features, device=device), "samples": []}
             for name, layer in layers.items()}
    hooks = []
    sample_positions = None

    def save(name, inputs):
        activations = inputs[0].flatten(0, 1)
        state = stats[name]
        state["squared"] += activations.float().square().sum(0)
        batch = inputs[0]
        state["samples"].append(batch[torch.arange(batch.shape[0], device=device), sample_positions].clone())

    for name, layer in layers.items():
        hooks.append(layer.register_forward_pre_hook(lambda module, inputs, name=name: save(name, inputs)))
    try:
        for start in range(0, len(rows), 4):
            batch = torch.tensor([row["token_ids"] for row in rows[start:start + 4]], device=device)
            sample_positions = ((start + torch.arange(batch.shape[0], device=device)) * 97 + 31).remainder(batch.shape[1])
            model.model(input_ids=batch, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {name: (value["squared"].sqrt(), torch.cat(value["samples"])) for name, value in stats.items()}


def prune(weight, score, zeros, structured=False):
    rows, columns = weight.shape
    if structured:
        groups = score.unflatten(1, (-1, 4))
        drop = groups.topk(2, largest=False, dim=-1).indices
        return weight.clone().unflatten(1, (-1, 4)).scatter_(2, drop, 0).flatten(1)
    per_row, remainder = divmod(zeros, rows)
    locations = score.topk(per_row + int(remainder > 0), largest=False, dim=1).indices
    result = weight.clone()
    result.scatter_(1, locations[:, :per_row], 0)
    if remainder:
        result[:remainder].scatter_(1, locations[:remainder, per_row:per_row + 1], 0)
    return result


def rounding_allocation(costs, sizes, fraction):
    target = round(sum(sizes.values()) * fraction)
    lower = {name: math.ceil(.10 * size) for name, size in sizes.items()}
    upper = {name: math.floor(.85 * size) for name, size in sizes.items()}
    penalty = {name: max(cost, 1e-9) for name, cost in costs.items()}

    def proposal(threshold):
        return {name: min(upper[name], max(lower[name], size * threshold / penalty[name]))
                for name, size in sizes.items()}

    lo, hi = 0, max(penalty.values())
    for _ in range(64):
        mid = (lo + hi) / 2
        if sum(proposal(mid).values()) < target:
            lo = mid
        else:
            hi = mid
    raw = proposal(lo)
    allocation = {name: math.floor(value) for name, value in raw.items()}
    for name in sorted(raw, key=lambda name: raw[name] - allocation[name], reverse=True):
        if sum(allocation.values()) == target:
            break
        if allocation[name] < upper[name]:
            allocation[name] += 1
    assert sum(allocation.values()) == target
    return allocation


def mixed_allocation(probes, modules, budget):
    allocations = dict.fromkeys(probes, 2)
    spent = sum(packed_bytes(modules[name].weight, 2, True) for name in allocations)
    if spent > budget:
        raise ValueError("Budget cannot fit the minimum mixed-precision representation")
    queue = []

    def add_candidates(name, initial):
        for new in BITS:
            gain = probes[name][initial]["error"] - probes[name][new]["error"]
            if new > initial and gain > 0:
                cost = packed_bytes(modules[name].weight, new, True) - packed_bytes(modules[name].weight, initial, True)
                heapq.heappush(queue, (-gain / cost, name, initial, new, cost))

    for name in allocations:
        add_candidates(name, 2)
    while queue:
        _, name, initial, new, cost = heapq.heappop(queue)
        if allocations[name] == initial and spent + cost <= budget:
            spent += cost
            allocations[name] = new
            add_candidates(name, new)
    return allocations


@torch.inference_mode()
def sensitivity(layers, activations):
    probes = {}
    for name, layer in layers.items():
        weights = layer.weight.float()
        norms, inputs = activations[name]
        inputs = inputs.float()
        baseline = inputs @ weights.T
        rank = weights.abs() * norms
        pruning = {str(level): relative_error(inputs @ prune(weights, rank, round(weights.numel() * level)).T, baseline)
                   for level in (.5, .75)}
        quantization = {}
        scales_on_grid = {exp: scale_for(inputs, exp) for exp in GRID}
        for bits in BITS:
            candidates = []
            for exponent, scales in scales_on_grid.items():
                reconstructed = quantize(weights * scales, bits) / scales
                candidates.append({"exponent": exponent, "error": relative_error(inputs @ reconstructed.T, baseline)})
            quantization[bits] = {**min(candidates, key=lambda x: x["error"]), "candidates": candidates}
        equivalent = max(relative_error((inputs / scale) @ (weights * scale).T, baseline)
                         for scale in scales_on_grid.values())
        if equivalent > 1e-8:
            raise ValueError(f"Reciprocal scaling failed FP32 output equivalence for {name}: {equivalent}")
        probes[name] = {"pruning": pruning, "quantization": quantization, "scale_equivalence_mse": equivalent,
                        "wanda_score_quantiles": torch.quantile(rank.flatten()[::max(1, rank.numel() // 4096)],
                            torch.tensor([0, .25, .5, .75, .99, 1], device=rank.device)).tolist()}
    return probes


def preprocess(text):
    # Matches EleutherAI lm-evaluation-harness v0.4.9, HellaSwag task v1.0.
    return re.sub(r"\[.*?\]", "", text.strip().replace(" [title]", ". ")).replace("  ", " ")


def format_choices(rows, tokenizer):
    formatted = []
    for row in rows:
        x = row["example"]
        context = preprocess(f"{x['activity_label']}: {x['ctx_a']} {x['ctx_b'].capitalize()}")
        choices = [preprocess(ending) for ending in x["endings"]]
        sequences = []
        for choice in choices:
            # Match the harness's context/continuation boundary (one separating space).
            prefix = context.rstrip()
            continuation = context[len(prefix):] + " " + choice
            leading = tokenizer.encode(prefix, add_special_tokens=False)
            full = tokenizer.encode(prefix + continuation, add_special_tokens=False)
            if full[:len(leading)] != leading:
                raise ValueError("HellaSwag tokenization changed the context at the choice boundary")
            sequences.append((full, len(leading)))
        formatted.append({"id": row["source_row_index"], "gold": int(x["label"]),
                          "context": context, "choices": choices, "sequences": sequences})
    return formatted


@torch.inference_mode()
def score_sequences(model, sequences, device, batch_size):
    output = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        length = max(len(ids) for ids, _ in batch)
        tokens = torch.tensor([ids + [0] * (length - len(ids)) for ids, _ in batch], device=device)
        hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state
        windows = [hidden[i, score_from - 1:len(ids) - 1] for i, (ids, score_from) in enumerate(batch)]
        targets = [tokens[i, score_from:len(ids)] for i, (ids, score_from) in enumerate(batch)]
        nlls = []
        for h, target in zip(torch.cat(windows).split(256), torch.cat(targets).split(256)):
            nlls.append(F.cross_entropy(model.lm_head(h).float(), target, reduction="none"))
        output.extend((scores.numel(), scores.sum().item())
                      for scores in torch.cat(nlls).split([len(target) for target in targets]))
    return output


def quality(model, corpora, choices, device, batch_size):
    summaries, sample_scores = {}, {}
    for name, windows in corpora.items():
        scores = score_sequences(model, [(row["token_ids"], 1) for row in windows], device, batch_size)
        count = sum(n for n, _ in scores)
        mean = sum(nll for _, nll in scores) / count
        summaries[name] = {"N": count, "mean_nll": mean, "perplexity": math.exp(mean)}
        sample_scores[name] = [{"source_row": row["source_row"], "token_offset": row["token_offset"],
                                "N": n, "nll": nll} for row, (n, nll) in zip(windows, scores)]
    scores = score_sequences(model, [seq for item in choices for seq in item["sequences"]], device, batch_size)
    rows = []
    for index, item in enumerate(choices):
        logp = [-nll for _, nll in scores[index * 4:index * 4 + 4]]
        normalized = [ll / len(text) for ll, text in zip(logp, item["choices"])]
        rows.append({k: item[k] for k in ("id", "gold", "context", "choices")} | {
            "candidate_loglikelihood": logp, "character_normalized_loglikelihood": normalized,
            "acc": int(int(np.argmax(logp)) == item["gold"]), "acc_norm": int(int(np.argmax(normalized)) == item["gold"]),
        })
    sample_scores["hellaswag"] = rows
    summaries["hellaswag"] = {metric: sum(row[metric] for row in rows) / len(rows) for metric in ("acc", "acc_norm")}
    summaries["hellaswag"]["N"] = len(rows)
    return summaries, sample_scores


@torch.inference_mode()
def resource_timing(model, device, smoke):
    rng = torch.Generator(device=device).manual_seed(SEED)
    inputs = {length: torch.randint(256, 10000, (1, length), device=device, generator=rng) for length in (512, 2048)}

    def decode():
        cache = model(input_ids=inputs[512], use_cache=True, logits_to_keep=1)
        sync(device)
        start = time.perf_counter()
        for _ in range(4 if smoke else 64):
            ids = cache.logits[:, -1:].argmax(-1)
            cache = model(input_ids=ids, past_key_values=cache.past_key_values, use_cache=True, logits_to_keep=1)
        sync(device)
        return (time.perf_counter() - start) * 1000

    repetitions = 2 if smoke else 5
    prefill = {str(length): timed_repetitions(
        lambda ids=ids: model(input_ids=ids, use_cache=True, logits_to_keep=1), device, repetitions,
    ) for length, ids in inputs.items()}
    decode()
    torch.cuda.reset_peak_memory_stats(device)
    times = [decode() for _ in range(repetitions)]
    return {"prefill": prefill, "decode_start_context_tokens": 512, "decode_tokens": 4 if smoke else 64,
            "decode_samples_ms": times, "decode_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "execution": "dense FP16 reconstruction, logical sparse or packed estimate reported separately"}


def conditions():
    return [("fp16", None), *((x, level) for x, level in product(("P1", "P2"), (.25, .5, .75))),
            ("P3", .5), ("P3", .75), ("P2_2to4", .5),
            *((x, bits) for x, bits in product(("Q1", "Q2"), (8, 4, 3))), ("Q3", 4), ("Q3", 3)]


def full_hellaswag(method, level):
    return method == "fp16" or (method in {"P1", "P2", "P3"} and level == .5) or (method.startswith("Q") and level in (3, 4))


def paired_intervals(root):
    rng = np.random.default_rng(SEED)
    summaries = []
    for adaptive, reference in (("P3_0.5", "P2_0.5"), ("P3_0.75", "P2_0.75"), ("Q3_3", "Q2_3"), ("Q3_4", "Q2_4")):
        for suite in (*SUITES, "hellaswag"):
            first = root / adaptive / f"{suite}.jsonl.gz"
            second = root / reference / f"{suite}.jsonl.gz"
            if not first.is_file() or not second.is_file():
                continue
            a, b = read_records(first), read_records(second)
            if suite == "hellaswag":
                assert [x["id"] for x in a] == [x["id"] for x in b]
            else:
                key = lambda x: (x["source_row"], x["token_offset"], x["N"])
                assert [key(x) for x in a] == [key(x) for x in b]
            indices = rng.integers(0, len(a), size=(2000, len(a)))
            if suite == "hellaswag":
                samples = {name: np.array([x[name] - y[name] for x, y in zip(a, b)])[indices].mean(1)
                           for name in ("acc", "acc_norm")}
            else:
                counts = np.array([x["N"] for x in a])[indices].sum(1)
                first_nll = np.array([x["nll"] for x in a])[indices].sum(1) / counts
                second_nll = np.array([x["nll"] for x in b])[indices].sum(1) / counts
                samples = {"perplexity": np.exp(first_nll) - np.exp(second_nll)}
            summaries.append({"adaptive": adaptive, "reference": reference, "suite": suite,
                              "n_paired_units": len(a), "resamples": len(indices),
                              "intervals95": {key: np.quantile(rows, [.025, .975]).tolist() for key, rows in samples.items()}})
    if summaries:
        write_json(root / "paired_bootstrap.json", summaries)


def calibrate(model, layers, rows, device):
    sync(device)
    start = time.perf_counter()
    activations = collect_activations(model, layers, rows, device)
    probes = sensitivity(layers, activations)
    sync(device)
    return activations, probes, time.perf_counter() - start


@torch.inference_mode()
def transform(layers, originals, activations, probes, method, level, device):
    sizes = {name: layer.weight.numel() for name, layer in layers.items()}
    if method == "P3":
        zeros = rounding_allocation({name: p["pruning"][str(level)] for name, p in probes.items()}, sizes, level)
    elif method.startswith("P"):
        zeros = {name: round(size * level) for name, size in sizes.items()}
    else:
        zeros = {}
    if method == "Q3":
        budget = sum(packed_bytes(layer.weight, level, True) for layer in layers.values())
        bits = mixed_allocation({name: p["quantization"] for name, p in probes.items()}, layers, budget)
    else:
        bits = dict.fromkeys(layers, level) if method.startswith("Q") else {}
    sync(device)
    start = time.perf_counter()
    packed = 0
    details = []
    for name, layer in layers.items():
        weight = originals[name].to(device)
        norms, inputs = activations[name]
        if name in zeros:
            scores = weight.float().abs()
            if method != "P1":
                scores *= norms
            chosen = prune(weight, scores, zeros[name], method == "P2_2to4")
            packed += math.ceil(weight.numel() / 8) + 2 * (weight.numel() - zeros[name])
        elif name in bits:
            bit = bits[name]
            scales = scale_for(inputs, probes[name]["quantization"][bit]["exponent"]) if method != "Q1" else 1
            chosen = quantize(weight.float() * scales, bit) / scales
            packed += packed_bytes(weight, bit, method != "Q1")
        else:
            chosen = weight
            packed += 2 * weight.numel()
        layer.weight.copy_(chosen)
        nonzero = torch.count_nonzero(layer.weight).item()
        details.append({"projection": name, "numel": weight.numel(), "nonzeros": nonzero,
                        "assigned_zeros": zeros.get(name), "assigned_bits": bits.get(name),
                        "calibration_relative_mse": relative_error(inputs.float() @ layer.weight.float().T,
                                                                    inputs.float() @ weight.float().T)})
    sync(device)
    return packed, details, time.perf_counter() - start


def run(device, smoke, selected):
    model, tokenizer = load_model("model_base", device)
    layers = eligible(model)
    originals = {name: layer.weight.detach().cpu().clone() for name, layer in layers.items()}
    eligible_count = sum(x.numel() for x in originals.values())
    total_weights = sum(x.numel() for x in model.parameters())  # Torch deduplicates tied parameters.
    data = DATA / "public_locked"
    corpora = {name: read_records(data / f"{name}_windows_locked.jsonl.gz")[:4 if smoke else None] for name in SUITES}
    choices = format_choices(read_records(data / "hellaswag_val_locked.jsonl.gz")[:4 if smoke else None], tokenizer)
    calibration = read_records(data / "c4_calibration_locked.jsonl.gz")[:4 if smoke else None]
    root = RESULTS / "task1" / ("smoke" if smoke else "full")
    activations, probes, calibration_seconds = calibrate(model, layers, calibration, device)
    revisions = json.loads((MODELS / "revisions.json").read_text(encoding="utf-8"))
    write_json(root / "calibration.json", {"seconds": calibration_seconds, "probes": probes,
               "source_rows": [x["source_row"] for x in calibration],
               "sample_positions": [(97 * index + 31) % 512 for index in range(len(calibration))]})
    for method, level in conditions():
        name = method if level is None else f"{method}_{level}"
        if selected and name not in selected:
            continue
        out = root / name
        if (out / "summary.json").exists():
            continue
        try:
            bytes_, projections, compression_time = transform(layers, originals, activations, probes, method, level, device)
            summary, scores = quality(model, corpora, choices if full_hellaswag(method, level) else choices[:512], device, 4 if smoke else 16)
            timings = resource_timing(model, device, smoke)
        except torch.cuda.OutOfMemoryError as exc:
            write_json(out / "failure.json", {"name": name, "status": "out_of_memory", "message": str(exc),
                                              "environment": device_metadata(device)})
            print(f"{name}: out of memory", flush=True)
            continue
        for suite, rows in scores.items():
            write_records(out / f"{suite}.jsonl.gz", rows)
        write_json(out / "summary.json", {"environment": device_metadata(device), "sdpa_requested": True,
                   "seed": SEED, "smoke": smoke, "name": name, "model": revisions["model_base"],
                   "quality": summary, "resources": timings, "eligible_weights": eligible_count,
                   "total_weights": total_weights, "packed_model_bytes_estimate": bytes_ + 2 * (total_weights - eligible_count),
                   "effective_projection_nonzeros": sum(x["nonzeros"] for x in projections),
                   "nominal_bits_per_eligible_weight": sum(x["numel"] * (x["assigned_bits"] or 16) for x in projections) / eligible_count,
                   "mask_representation": "1 bitmap bit per eligible weight and 16 bits per retained value" if method.startswith("P") else None,
                   "projections": projections, "compression_seconds": compression_time,
                   "quant_group": GROUP, "quant_scale": "fp16, ties to even", "quant_zero_point": "uint8",
                   "hellaswag_task": "lm-evaluation-harness v0.4.9 / HellaSwag task v1.0"})
        print(f"Saved {name}", flush=True)
    paired_intervals(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--condition", action="append")
    args = parser.parse_args()
    valid = {method if level is None else f"{method}_{level}" for method, level in conditions()}
    if args.condition and not set(args.condition) <= valid:
        parser.error(f"Unknown condition, choose from {', '.join(sorted(valid))}")
    run(torch.device("cuda"), args.smoke, args.condition)


if __name__ == "__main__":
    main()

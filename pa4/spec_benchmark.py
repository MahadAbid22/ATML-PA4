"""Task 3 measuring speculative execution and probability agreement."""

import argparse
import random
import re
import statistics
import time
from collections import defaultdict

import numpy as np
import torch

from pa4.common import DATA, RESULTS, ROOT, SEED, device_metadata, load_model, read_records, sync, write_json, write_records
from pa4.distillation import METHODS, SEEDS, batch_rollout, load_adapters
from pa4.speculative import Policy, check_cache, encode_prompt, eos_ids, generate, heldout_prompts, prefix_rows, speculative


def workloads():
    short = read_records(DATA / "short_form" / "short_test.jsonl")
    math = read_records(DATA / "public_locked" / "gsm8k_test_locked.jsonl.gz")
    gold = {f"GSM8K-{row['order']:04d}": row["example"]["answer"].rsplit("####", 1)[-1].strip() for row in math}
    gold.update({row["id"]: row["answer"] for row in short})
    domains = {row["id"]: row["split"] for row in short}
    return [(prompt_id, text, domains.get(prompt_id, domain), gold[prompt_id]) for prompt_id, text, domain in heldout_prompts()]


def model_keys(smoke):
    return ["original"] + [f"{method}_{seed}" for method in METHODS for seed in (SEEDS[:1] if smoke else SEEDS)]


def open_draft(name, device, smoke, unmerged=False):
    if name == "original" or unmerged:
        model, tokenizer = load_model("model_draft", device)
        if unmerged:
            method, seed = name.split("_")
            load_adapters(model, method, int(seed), smoke)
        return model, tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from pa4.common import model_path

    path = ROOT / "checkpoints" / ("draft_smoke" if smoke else "draft") / f"{name}_merged"
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, attn_implementation="sdpa",
                                                 local_files_only=True).to(device).eval()
    return model, AutoTokenizer.from_pretrained(model_path("model_draft"), local_files_only=True)


@torch.inference_mode()
def cache_checks(target, draft, prompt):
    output = {"target": check_cache(target, prompt), "draft": check_cache(draft, prompt)}
    original_dtype = draft.dtype
    draft.float()
    try:
        output["draft_fp32_control"] = check_cache(draft, prompt)
    finally:
        draft.to(original_dtype)
    rng = torch.Generator(device=prompt.device).manual_seed(SEED)
    result, report = speculative(target, target, prompt, 4, 2, rng)
    assert len(result) == 4 and [row["accepted"] for row in report["rounds"]] == [2, 1]
    assert [row["target_passes"] for row in report["rounds"]] == [1, 1]
    assert [row["advanced_pending_token"] for row in report["rounds"]] == [False, True]
    first, _ = speculative(target, target, prompt, 1, 4, torch.Generator(device=prompt.device).manual_seed(SEED))
    stopped, report = speculative(target, target, prompt, 4, 4,
                                   torch.Generator(device=prompt.device).manual_seed(SEED), eos=(first[0],))
    assert stopped == first and report["rounds"][0]["accepted"] == 1
    padded = torch.cat((torch.zeros(3, device=prompt.device, dtype=prompt.dtype), prompt))
    mask = torch.arange(padded.numel(), device=prompt.device) >= 3
    replay, _ = speculative(target, target, padded, 4, 2, torch.Generator(device=prompt.device).manual_seed(SEED),
                            attention_mask=mask)
    assert replay == result
    output.update(full_acceptance_bonus=True, one_token_round=True, eos=True, padding=True)
    return output


@torch.inference_mode()
def isolated_costs(model, device):
    rng = torch.Generator(device=device).manual_seed(SEED)
    result = {}
    for length in (32, 128, 512):
        ids = torch.randint(100, 10000, (length + 5,), generator=rng, device=device)
        for count in (1, 2, 3, 4, 5):
            samples = []
            for repeat in range(8):
                policy = Policy(model, ids[:length])
                sync(device)
                start = time.perf_counter()
                policy.append(ids[length:length + count])
                sync(device)
                elapsed = (time.perf_counter() - start) * 1000
                if repeat >= 3:
                    samples.append(elapsed)
            result[f"{length}_{count}"] = {"prompt_length": length, "forward_tokens": count,
                                           "median_ms": statistics.median(samples), "samples_ms": samples}
    return result


def timed(system, *args, eos, device):
    torch.cuda.reset_peak_memory_stats(device)
    resident_memory = torch.cuda.memory_allocated(device)
    sync(device)
    start = time.perf_counter()
    emitted, detail = system(*args, eos=eos, profile=True)
    sync(device)
    total_ms = (time.perf_counter() - start) * 1000
    components = detail.get("rounds", [])
    return {"total_ms": total_ms, "new_tokens": len(emitted), "token_ids": emitted,
            "tokens_per_second": 1000 * len(emitted) / total_ms, "eos": bool(emitted and emitted[-1] in eos),
            "resident_base_bytes": resident_memory,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "host_unattributed_ms": total_ms - detail["prefill_ms"] - (
                sum(sum(row[key] for key in ("draft_ms", "verification_ms", "sampling_ms", "cache_ms")) for row in components)
                if components else detail.get("decode_ms", 0)
            ), **detail}


def extract(text, domain, gold):
    text = text.strip()
    if domain == "math":
        if "####" in text:
            text = text.rsplit("####", 1)[-1]
        numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
        extracted = numbers[-1].replace(",", "") if numbers else None
        return extracted == gold.replace(",", ""), extracted
    return text.casefold() == gold.casefold(), text


def answer_quality(model, tokenizer, prompts, device, smoke):
    rows = []
    for domain in {row[2] for row in prompts}:
        group = [row for row in prompts if row[2] == domain]
        cap = 12 if smoke else 512 if domain == "math" else 32
        for start in range(0, len(group), 8):
            batch = group[start:start + 8]
            ids = [encode_prompt(tokenizer, text, device) for _, text, _, _ in batch]
            seeds = [SEED + start + i + (0 if domain == "math" else 10_000) for i in range(len(batch))]
            responses = batch_rollout(model, ids, cap, seeds)
            for (prompt_id, _, _, gold), response, seed in zip(batch, responses, seeds):
                text = tokenizer.decode(response, skip_special_tokens=True)
                correct, extraction = extract(text, domain, gold)
                rows.append({"id": prompt_id, "domain": domain, "gold": gold, "response": text,
                             "correct": bool(correct), "extracted": extraction, "seed": seed,
                             "eos": response[-1] in eos_ids(model), "truncated": len(response) == cap and response[-1] not in eos_ids(model),
                             "format_compliant": None if domain == "math" else bool(re.fullmatch(
                                 r"-?\d+" if gold.isnumeric() else r"[A-Za-z]+", text.strip())), "tokens": response})
    return rows


def build_extra_banks(target, tokenizer, prompts, root, smoke, device):
    bank_dir = root / "prefix_banks"
    for name in model_keys(smoke):
        bank = "exact_spec_original_gamma4" if name == "original" else name
        path = bank_dir / f"{bank}.jsonl.gz"
        if path.is_file():
            existing = read_records(path)
            if name != "original" or (existing and existing[0].get("sampler") == "pending_token"):
                continue
        draft, _ = open_draft(name, device, smoke)
        rows = []
        for start in range(0, len(prompts), 8):
            group = prompts[start:start + 8]
            inputs = [encode_prompt(tokenizer, text, device) for _, text, _, _ in group]
            seeds = [SEED + 10007 * (start + j) + 513 for j in range(len(group))]
            if name == "original":
                responses = [speculative(target, draft, ids, 24 if smoke else 192, 4,
                                          torch.Generator(device=device).manual_seed(seed), eos_ids(target))[0]
                             for ids, seed in zip(inputs, seeds)]
            else:
                responses = batch_rollout(draft, inputs, 24 if smoke else 192, seeds)
            for (prompt_id, text, domain, _), response, seed in zip(group, responses, seeds):
                generated = prefix_rows(prompt_id, text, domain, bank, response, seed)
                rows.extend(record | {"sampler": "pending_token"} if name == "original" else record for record in generated)
        write_records(path, rows)
        del draft
        torch.cuda.empty_cache()
        print(f"Saved prefix bank {bank}", flush=True)


@torch.inference_mode()
def agreement(target, draft, tokenizer, bank_rows, device):
    output = []
    groups = defaultdict(list)
    for row in bank_rows:
        groups[row["bank"], row["prompt_id"]].append(row)
    for group in groups.values():
        longest = max(group, key=lambda x: x["position"])
        prompt = encode_prompt(tokenizer, longest["prompt"], device)
        prefix = longest["response_prefix_token_ids"]
        ids = torch.cat((prompt, torch.tensor(prefix, dtype=torch.long, device=device)))[None, :]
        relative = [row["position"] - 1 for row in group]
        for row, offset in zip(group, relative):
            assert row["response_prefix_token_ids"] == prefix[:offset]
        positions = torch.tensor(relative, device=device) + prompt.numel() - 1
        teacher = target(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0].float().log_softmax(-1)
        student = draft(input_ids=ids, use_cache=False, logits_to_keep=positions).logits[0].float().log_softmax(-1)
        p, q = teacher.exp(), student.exp()
        tv = (p - q).abs().sum(-1) * .5
        metrics = torch.stack(((p * (teacher - student)).sum(-1), (q * (student - teacher)).sum(-1), tv,
                               p.argmax(-1).eq(q.argmax(-1)).float(), 1 - tv), dim=1).tolist()
        for row, values in zip(group, metrics):
            output.append({k: row[k] for k in ("bank", "prompt_id", "domain", "position")} | dict(zip(
                ("forward_kl", "reverse_kl", "tv", "greedy_agreement", "expected_acceptance"), values,
            )))
    return output


def analytic(c, v, gamma, alpha):
    numerator = lambda probability: 1 + sum(probability ** x for x in range(1, gamma + 1))
    cost = gamma * c + v
    if numerator(1) <= cost:
        threshold = None
    elif numerator(0) > cost:
        threshold = 0.0
    else:
        low, high = 0.0, 1.0
        for _ in range(50):
            mid = (low + high) / 2
            if numerator(mid) > cost:
                high = mid
            else:
                low = mid
        threshold = high
    return {"c": c, "v_gamma": v, "projected_speedup": numerator(alpha) / cost, "break_even_acceptance": threshold}


def summarize(rows, target_cost, draft_cost):
    groups = defaultdict(list)
    for row in rows:
        groups[row["gamma"], row["domain"], row["diagnostic"]].append(row)
    result = []
    for (gamma, domain, diagnostic), group in groups.items():
        prompt_rows = defaultdict(list)
        for row in group:
            prompt_rows[row["id"]].append(row)
        ratios, accepted = [], []
        for repetitions in prompt_rows.values():
            ratios.append(statistics.mean(row["spec"]["tokens_per_second"] / row["target"]["tokens_per_second"] for row in repetitions))
            rounds = [round_ for row in repetitions for round_ in row["spec"]["rounds"]]
            accepted.append(sum(x["accepted"] for x in rounds) / sum(x["examined"] for x in rounds))
        rounds = [x for row in group for x in row["spec"]["rounds"]]
        output_tokens = sum(row["spec"]["new_tokens"] for row in group)
        alpha = sum(x["accepted"] for x in rounds) / sum(x["examined"] for x in rounds)
        rng = np.random.default_rng(SEED)
        sample = rng.integers(0, len(prompt_rows), size=(2000, len(prompt_rows)))
        target_single = target_cost["128_1"]["median_ms"]
        draft_single = draft_cost["128_1"]["median_ms"]
        verification = target_cost[f"128_{gamma}"]["median_ms"]
        result.append({"gamma": gamma, "domain": domain, "diagnostic": diagnostic, "paired_prompts": len(prompt_rows),
                       "measured_speedup": statistics.mean(ratios), "acceptance_examined": alpha,
                       "acceptance_proposed": sum(x["accepted"] for x in rounds) / sum(x["proposed"] for x in rounds),
                       "accept_prefix_per_round": sum(x["accepted"] for x in rounds) / len(rounds),
                       "target_decode_passes_per_output_token": sum(x["target_passes"] for x in rounds) / output_tokens,
                       "draft_passes_per_output_token": sum(x["draft_passes"] for x in rounds) / output_tokens,
                       "throughput_paired_ci95": np.quantile(np.array(ratios)[sample].mean(1), [.025, .975]).tolist(),
                       "acceptance_paired_prompt_ci95": np.quantile(np.array(accepted)[sample].mean(1), [.025, .975]).tolist(),
                       "mean_savings_seconds_per_request": statistics.mean((row["target"]["total_ms"] - row["spec"]["total_ms"]) / 1000 for row in group),
                       **analytic(draft_single / target_single, verification / target_single, gamma, alpha)})
    return result


def agreement_summaries(scores):
    buckets = defaultdict(list)
    for row in scores:
        position = row["position"]
        span = "1-16" if position <= 16 else "17-32" if position <= 32 else "33-64" if position <= 64 else "65-192"
        buckets[(row["bank"], row["domain"], span)].append(row)
    return [{"bank": bank, "domain": domain, "position_bin": span, "prefixes": len(rows),
             **{key: statistics.mean(row[key] for row in rows) for key in (
                 "forward_kl", "reverse_kl", "tv", "greedy_agreement", "expected_acceptance",
             )}} for (bank, domain, span), rows in sorted(buckets.items())]


def teacher_prefix_control(scores):
    reference = {(x["prompt_id"], x["position"]): x for x in scores if x["bank"] == "teacher"}
    groups = defaultdict(lambda: defaultdict(list))
    metrics = ("forward_kl", "reverse_kl", "tv", "greedy_agreement", "expected_acceptance")
    for row in scores:
        if row["bank"] != "exact_spec_original_gamma4":
            continue
        old = reference.get((row["prompt_id"], row["position"]))
        if old is None:
            continue
        stratum = "1-64" if row["position"] <= 64 else "65-192"
        groups[(row["domain"], stratum)][row["prompt_id"]].append([row[name] - old[name] for name in metrics])
    output = []
    rng = np.random.default_rng(SEED)
    for (domain, stratum), prompt_rows in sorted(groups.items()):
        sums = np.array([np.sum(values, axis=0) for values in prompt_rows.values()])
        counts = np.array([len(values) for values in prompt_rows.values()])
        sample = rng.integers(0, len(counts), size=(2000, len(counts)))
        differences = sums[sample].sum(1) / counts[sample].sum(1)[:, None]
        output.append({"domain": domain, "position_bin": stratum, "paired_prompts": len(counts),
                       "common_prompt_positions": int(counts.sum()),
                       "exact_spec_minus_teacher": dict(zip(metrics, (sums.sum(0) / counts.sum()).tolist())),
                       "prompt_bootstrap_ci95": dict(zip(metrics, np.quantile(differences, [.025, .975], axis=0).T.tolist()))})
    return {"comparison": "independent histories at common prompt IDs and response positions", "rows": output}


def by_length(rows):
    buckets = defaultdict(list)
    for row in rows:
        if row["diagnostic"]:
            continue
        count = row["spec"]["new_tokens"]
        span = "1-16" if count <= 16 else "17-32" if count <= 32 else "33-64"
        buckets[(row["gamma"], row["domain"], span)].append(row)
    return [{"gamma": gamma, "domain": domain, "output_length_bin": span, "runs": len(group),
             "mean_throughput_ratio": statistics.mean(x["spec"]["tokens_per_second"] / x["target"]["tokens_per_second"] for x in group),
             "spec_eos_rate": statistics.mean(x["spec"]["eos"] for x in group),
             "spec_truncation_rate": statistics.mean(x["spec"]["truncated"] for x in group)}
            for (gamma, domain, span), group in sorted(buckets.items())]


def speed(target, draft, tokenizer, prompts, destination, device, smoke):
    all_rows = []
    maths = [row[0] for row in prompts if row[2] == "math"]
    subset = set(random.Random(SEED).sample(maths, min(24, len(maths))))
    for index, (prompt_id, text, domain, _) in enumerate(prompts):
        path = destination / "speed" / f"{prompt_id}.jsonl.gz"
        if path.is_file():
            existing = read_records(path)
            if existing and existing[0].get("sampler") == "pending_token":
                all_rows.extend(existing)
                continue
        ids = encode_prompt(tokenizer, text, device)
        rows = []
        for gamma in (2, 4):
            for repetition in range(1 if smoke else 2):
                for diagnostic in ((False, True) if prompt_id in subset and not smoke else (False,)):
                    seed = SEED + index * 100 + repetition
                    cap = 8 if smoke else 64
                    eos = () if diagnostic else eos_ids(target)
                    target_call = lambda: timed(generate, target, ids, cap, torch.Generator(device=device).manual_seed(seed), eos=eos, device=device)
                    spec_call = lambda: timed(speculative, target, draft, ids, cap, gamma,
                                              torch.Generator(device=device).manual_seed(seed), eos=eos, device=device)
                    if (index + repetition + gamma // 2) % 2:
                        baseline, proposal = target_call(), spec_call()
                        order = "target_first"
                    else:
                        proposal, baseline = spec_call(), target_call()
                        order = "spec_first"
                    for record in (proposal, baseline):
                        record["truncated"] = record["new_tokens"] == cap and not record["eos"]
                        record["response"] = tokenizer.decode(record["token_ids"], skip_special_tokens=True)
                    rows.append({"id": prompt_id, "domain": domain, "gamma": gamma, "repetition": repetition,
                                 "seed": seed, "diagnostic": diagnostic, "prompt_tokens": ids.numel(),
                                 "order": order, "sampler": "pending_token", "spec": proposal, "target": baseline})
        write_records(path, rows)
        all_rows.extend(rows)
        if (index + 1) % 20 == 0:
            print(f"{destination.name}: {index + 1}/{len(prompts)}", flush=True)
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    root = RESULTS / "task3" / ("smoke" if args.smoke else "full")
    target, tokenizer = load_model("model_target", device)
    prompts = workloads()
    if args.smoke:
        prompts = [prompts[0], prompts[-1]]
    draft, _ = open_draft("original", device, args.smoke)
    fixed_prompt = encode_prompt(tokenizer, prompts[0][1], device)
    warm_start = time.perf_counter()
    cache_validation = cache_checks(target, draft, fixed_prompt)
    sync(device)
    write_json(root / "cache_validation.json", cache_validation | {"warm_setup_seconds": time.perf_counter() - warm_start})
    del draft
    torch.cuda.empty_cache()
    build_extra_banks(target, tokenizer, prompts, root, args.smoke, device)
    original_bank = DATA / "prefix_banks" / "prefix_banks_locked.jsonl.gz"
    if args.smoke and not original_bank.exists():
        original_bank = RESULTS / "task3" / "prefix_smoke" / "prefix_banks_locked.jsonl.gz"
    active_ids = {row[0] for row in prompts}
    banks = [row for row in read_records(original_bank) if row["prompt_id"] in active_ids]
    if not args.smoke:
        write_records(root / "reference_prefix_banks.jsonl.gz", banks)
    for path in sorted((root / "prefix_banks").glob("*.jsonl.gz")):
        banks += read_records(path)
    domain_by_id = {prompt_id: domain for prompt_id, _, domain, _ in workloads()}
    for row in banks:
        row["domain"] = domain_by_id[row["prompt_id"]]
    target_cost = isolated_costs(target, device)
    write_json(root / "isolated_target_costs.json", target_cost)
    for name in model_keys(args.smoke):
        destination = root / name
        draft, _ = open_draft(name, device, args.smoke)
        warm_start = time.perf_counter()
        for _ in range(2):
            rng = torch.Generator(device=device).manual_seed(SEED)
            speculative(target, draft, fixed_prompt, 8, 4, rng)
            generate(target, fixed_prompt, 8, rng)
        sync(device)
        warm_seconds = time.perf_counter() - warm_start
        measured = speed(target, draft, tokenizer, prompts, destination, device, args.smoke)
        draft_cost = isolated_costs(draft, device)
        scores = agreement(target, draft, tokenizer, banks, device)
        write_records(destination / "agreement.jsonl.gz", scores)
        write_json(destination / "agreement_summary.json", agreement_summaries(scores))
        write_json(destination / "target_vs_exact_prefix_control.json", teacher_prefix_control(scores))
        write_records(destination / "answer_quality.jsonl.gz", answer_quality(draft, tokenizer, prompts, device, args.smoke))
        summary = summarize(measured, target_cost, draft_cost)
        if name != "original":
            import json

            training = json.loads((destination / "training.json").read_text(encoding="utf-8"))
            upfront = training["training_seconds"] + training["merge_seconds"]
            if name.startswith("off_"):
                pool = json.loads((root / "teacher_pool_cost.json").read_text(encoding="utf-8"))
                upfront += sum(pool["generation_seconds_by_domain"].values())
            for row in summary:
                savings = row["mean_savings_seconds_per_request"]
                row["upfront_seconds"] = upfront
                row["requests_to_cover_upfront_vs_target"] = int(upfront / savings) + 1 if savings > 0 else None
        write_json(destination / "speed_summary.json", {"environment": device_metadata(device),
                   "warm_setup_seconds": warm_seconds, "isolated_draft_costs": draft_cost,
                   "rows": summary, "by_output_length": by_length(measured)})
        del draft
        torch.cuda.empty_cache()
    unmerged, _ = open_draft("off_6304", device, args.smoke, unmerged=True)
    measured = speed(target, unmerged, tokenizer, prompts[:2 if args.smoke else 24], root / "off_6304_unmerged", device, args.smoke)
    write_json(root / "off_6304_unmerged" / "speed_summary.json", summarize(measured, target_cost, isolated_costs(unmerged, device)))


if __name__ == "__main__":
    main()

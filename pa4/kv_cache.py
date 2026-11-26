"""Task 2C packed KV caches and Qwen2 retrieval evaluation."""

import argparse
import json
import math
import re
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from pa4.common import DATA, RESULTS, SEED, device_metadata, load_model, read_records, sync, timed_repetitions, write_json
from pa4.speculative import encode_prompt


GROUP = 64
POLICIES = ("fp16", "sink_recent", "question", "int4_token", "int4_channel", "hybrid")


def nbytes(tensor):
    return tensor.numel() * tensor.element_size()


@dataclass
class Quantized:
    payload: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor
    bits: int
    transpose: bool

    @classmethod
    def encode(cls, tensor, bits, transpose=False):
        original = tensor.transpose(-1, -2) if transpose else tensor
        groups = original.float().unflatten(-1, (-1, GROUP))
        low = groups.amin(-1, keepdim=True).half()
        high = groups.amax(-1, keepdim=True)
        max_code = (1 << bits) - 1
        scale = ((high - low.float()) / max_code).clamp_min(2 ** -24).half()
        codes = ((groups - low.float()) / scale.float()).round().clamp_(0, max_code).to(torch.uint8)
        per_byte = 8 // bits
        codes = codes.unflatten(-1, (-1, per_byte))
        packed = codes[..., 0].clone()
        for position in range(1, per_byte):
            packed |= codes[..., position] << (position * bits)
        return cls(packed, scale, low, bits, transpose)

    def decode(self):
        mask = (1 << self.bits) - 1
        codes = [(self.payload >> shift) & mask for shift in range(0, 8, self.bits)]
        integer = torch.stack(codes, dim=-1).flatten(-2).float()
        restored = (integer * self.scale.float() + self.offset.float()).half().flatten(-2)
        return restored.transpose(-1, -2).contiguous() if self.transpose else restored

    @property
    def size(self):
        return nbytes(self.payload) + nbytes(self.scale) + nbytes(self.offset)


class CacheStore:
    def __init__(self, cache, policy, selection=None):
        self.policy = policy
        self.selection = selection.to(torch.int32) if selection is not None else None
        self.layers = []
        for keys, values in cache:
            if policy in ("sink_recent", "question"):
                keys = keys.index_select(-2, selection)
                values = values.index_select(-2, selection)
            if policy == "hybrid":
                mask = torch.ones(keys.shape[-2], device=keys.device, dtype=torch.bool)
                mask[selection] = False
                high = (keys.index_select(-2, selection), values.index_select(-2, selection))
                low = (keys[..., mask, :], values[..., mask, :])
            else:
                high = (keys[..., :0, :].clone(), values[..., :0, :].clone())
                low = (keys, values)
            self.layers.append({"high": high, "blocks": [], "tail": self.encode_blocks(low)})

    def encode_blocks(self, kv):
        if self.policy not in ("int4_token", "int4_channel", "hybrid"):
            return ([], kv)
        length = kv[0].shape[-2]
        complete = length // GROUP * GROUP
        blocks = []
        if complete:
            bits = 2 if self.policy == "hybrid" else 4
            blocks.append((Quantized.encode(kv[0][..., :complete, :], bits, self.policy != "int4_token"),
                           Quantized.encode(kv[1][..., :complete, :], bits)))
        return blocks, tuple(x[..., complete:, :].clone() for x in kv)

    def cache(self):
        from transformers.cache_utils import DynamicCache

        layers = []
        for layer in self.layers:
            blocks, tail = layer["tail"]
            if not blocks and not layer["blocks"] and layer["high"][0].shape[-2] == 0:
                layers.append(tail)
                continue
            parts = [layer["high"], *(tuple(x.decode() for x in pair) for pair in blocks + layer["blocks"]), tail]
            keys, values = [torch.cat(tensors, dim=-2) for tensors in zip(*parts)]
            layers.append((keys, values))
        return DynamicCache(layers)

    def append(self, cache, count):
        for layer, (keys, values) in zip(self.layers, cache):
            if self.policy in ("fp16", "sink_recent", "question"):
                layer["tail"] = ([], (keys, values))
                continue
            packed, raw = layer["tail"]
            layer["blocks"].extend(packed)
            tail = (torch.cat((raw[0], keys[..., -count:, :]), -2), torch.cat((raw[1], values[..., -count:, :]), -2))
            layer["tail"] = self.encode_blocks(tail)

    @property
    def size(self):
        size = nbytes(self.selection) if self.selection is not None else 0
        for layer in self.layers:
            packed, raw = layer["tail"]
            size += sum(nbytes(x) for x in (*layer["high"], *raw))
            size += sum(x.size for pair in layer["blocks"] + packed for x in pair)
        return size


def reference_budget(length, channels, bits=4):
    return channels * (length // GROUP * (GROUP * bits // 8 + 4) + 2 * (length % GROUP))


def choose_positions(length, channels, scores, policy):
    budget = reference_budget(length, channels)
    positions = torch.arange(length, device=scores.device)
    protected = (positions < 8) | (positions >= length - 64)
    if policy == "hybrid":
        legal = [size for size in range(int(protected.sum()), length + 1)
                 if 4 * size + 2 * size * channels + reference_budget(length - size, channels, 2) <= budget]
        if not legal:
            raise ValueError("INT4 budget cannot fit the required FP16 safeguards and INT2 residual")
        count = max(legal)
    else:
        count = budget // (channels * 2 + 4)
    if count < int(protected.sum()):
        raise ValueError("INT4 budget cannot cover the required sink and recent positions")
    priority = positions.float() if policy == "sink_recent" else scores
    priority = priority.masked_fill(protected, torch.inf)
    return priority.topk(count).indices.sort().values


def split_input(row, tokenizer, device):
    text = row["user_text"]
    marker = text.index("QUESTION_BEGIN\n")
    messages = [{"role": "user", "content": text}]
    template = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    start = template.index(text)
    encoding = tokenizer(template, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoding["offset_mapping"]
    split = next(i for i, (_, end) in enumerate(offsets) if end > start + marker)
    gold_start = start + row["evidence_char_start"]
    gold_end = start + row["evidence_char_end"]
    evidence = [i for i, (lo, hi) in enumerate(offsets) if hi > gold_start and lo < gold_end]
    ids = torch.tensor(encoding["input_ids"], device=device)
    torch.testing.assert_close(ids, encode_prompt(tokenizer, text, device))
    return ids[:split], ids[split:], evidence


def forward(model, ids, cache=None, absolute=0):
    physical = cache.get_seq_length() if cache is not None else 0
    length = ids.shape[-1]
    return model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1,
                 position_ids=torch.arange(absolute, absolute + length, device=ids.device)[None, :],
                 cache_position=torch.arange(physical, physical + length, device=ids.device))


def question_scores(model, suffix, cache, ctx_len):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

    query = []
    hooks = [layer.self_attn.q_proj.register_forward_hook(lambda module, args, output: query.append(output))
             for layer in model.model.layers]
    try:
        result = forward(model, suffix[None, :], cache, ctx_len)
    finally:
        for hook in hooks:
            hook.remove()
    positions = torch.arange(ctx_len, ctx_len + suffix.numel(), device=suffix.device)
    absolute = torch.arange(ctx_len + suffix.numel(), device=suffix.device)
    causal = positions[:, None] < absolute[None, :]
    scores = torch.zeros(ctx_len, device=suffix.device)
    for i, (keys, _) in enumerate(result.past_key_values):
        dim = keys.shape[-1]
        q = query[i].unflatten(-1, (-1, dim)).transpose(1, 2)
        cos, sin = model.model.rotary_emb(q, positions[None, :])
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        expanded_k = repeat_kv(keys, q.shape[1] // keys.shape[1])
        attention = (q.float() @ expanded_k.float().transpose(-2, -1)) / math.sqrt(dim)
        scores += attention.masked_fill(causal, -torch.inf).softmax(-1)[..., :ctx_len].mean((0, 1, 2))
    result.past_key_values.crop(ctx_len)
    return scores / len(query), result.logits[0, -1].float()


def packed_step(model, ids, state, absolute):
    output = forward(model, ids, state.cache(), absolute)
    state.append(output.past_key_values, ids.shape[-1])
    return output.logits[:, -1].float()


def verify_full_retention(model, ids, eos):
    ordinary = forward(model, ids[None, :])
    cache = CacheStore(ordinary.past_key_values, "fp16")
    compare = ordinary.logits[:, -1].float()
    tokens = []
    errors = []
    for step in range(4):
        reference = ordinary.logits[:, -1].float()
        torch.testing.assert_close(compare, reference, rtol=.01, atol=.05)
        token = reference.argmax(-1)
        torch.testing.assert_close(compare.argmax(-1), token)
        tokens.append(int(token.item()))
        errors.append((compare - reference).abs().max().item())
        if tokens[-1] in eos or step == 3:
            break
        absolute = ids.numel() + step
        ordinary = forward(model, token[:, None], ordinary.past_key_values, absolute)
        compare = packed_step(model, token[:, None], cache, absolute)
    return {"ordinary_and_retained_token_ids": tokens, "max_logit_error": max(errors)}


@torch.inference_mode()
def evaluate(model, tokenizer, row, device, smoke):
    context, suffix, evidence = split_input(row, tokenizer, device)
    n = context.numel()
    torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    start = time.perf_counter()
    original = forward(model, context[None, :]).past_key_values
    sync(device)
    prefill_ms = (time.perf_counter() - start) * 1000
    prefill_peak = torch.cuda.max_memory_allocated(device)
    start = time.perf_counter()
    scores, split_logits = question_scores(model, suffix, original, n)
    sync(device)
    scoring_ms = (time.perf_counter() - start) * 1000
    direct = forward(model, torch.cat((context, suffix))[None, :]).logits[0, -1].float()
    torch.testing.assert_close(split_logits, direct, rtol=.03, atol=.18)
    assert split_logits.isfinite().all()
    baseline = split_logits.log_softmax(-1)
    eos = model.generation_config.eos_token_id
    eos = (eos,) if isinstance(eos, int) else tuple(eos)
    answer_tokens = tokenizer.encode(str(row["code"]), add_special_tokens=False)
    results = []
    reference_answer_logprobs = []
    channels = sum(keys.shape[0] * keys.shape[1] * keys.shape[-1] * 2 for keys, _ in original)
    budget = reference_budget(n, channels)
    for policy in POLICIES:
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        selection = choose_positions(n, channels, scores, policy) if policy in ("sink_recent", "question", "hybrid") else None
        state = CacheStore(original, policy, selection)
        stored = state.size
        if policy != "fp16":
            assert stored <= budget and (policy not in ("int4_token", "int4_channel") or stored == budget)
        sync(device)
        encode_ms = (time.perf_counter() - start) * 1000
        reconstruction = None
        if policy.startswith("int4"):
            dequantized = state.cache()
            reconstruction = {name: sum((a[index].float() - b[index].float()).square().mean().item()
                                        for a, b in zip(original, dequantized)) / len(original)
                              for name, index in (("K_mse", 0), ("V_mse", 1))}
            del dequantized
        start = time.perf_counter()
        logits = packed_step(model, suffix[None, :], state, n)[0]
        sync(device)
        suffix_ms = (time.perf_counter() - start) * 1000
        log_q = logits.log_softmax(-1)
        if policy == "fp16":
            torch.testing.assert_close(logits, split_logits, rtol=.03, atol=.18)
        divergence = F.kl_div(log_q, baseline, reduction="sum", log_target=True).item()
        absolute = n + suffix.numel()
        start = time.perf_counter()
        generated = []
        current = logits
        for offset in range(4 if smoke else 16):
            token = current.argmax()
            generated.append(int(token))
            if generated[-1] in eos or offset == (3 if smoke else 15):
                break
            current = packed_step(model, token.view(1, 1), state, absolute + offset)[0]
        sync(device)
        decode_ms = (time.perf_counter() - start) * 1000
        live = state.size
        continuation = tokenizer.decode(generated, skip_special_tokens=True)
        match = re.search(r"(?<!\d)\d{5}(?!\d)", continuation)
        extracted = match.group() if match else None
        nll = 0.0
        teacher_forced_kl = []
        teacher = CacheStore(original, policy, selection)
        current = packed_step(model, suffix[None, :], teacher, n)[0]
        for offset, token in enumerate(answer_tokens):
            log_probs = current.log_softmax(-1)
            nll -= log_probs[token].item()
            if policy == "fp16":
                reference_answer_logprobs.append(log_probs)
            teacher_forced_kl.append(F.kl_div(log_probs, reference_answer_logprobs[offset], reduction="sum", log_target=True).item())
            if offset + 1 < len(answer_tokens):
                next_id = torch.tensor([[token]], device=device)
                current = packed_step(model, next_id, teacher, absolute + offset)[0]
        ids = selection.tolist() if selection is not None else None
        results.append({"id": row["id"], "policy": policy, "gold": str(row["code"]), "answer": extracted,
                        "correct": int(extracted == str(row["code"])), "generation": continuation,
                        "generation_tokens": generated, "answer_nll": nll, "answer_tokens": len(answer_tokens),
                        "teacher_forced_logit_kl_by_token": teacher_forced_kl,
                        "post_suffix_logit_kl": divergence, "split_prefill_max_logit_error": (split_logits - direct).abs().max().item(),
                        "ctx_tokens": n, "suffix_tokens": suffix.numel(), "target_context_tokens": row["target_tokens"],
                        "evidence_location": row["position"], "distractors": row["distractors"], "evidence_token_ids": evidence,
                        "evidence_text": row["evidence_text"], "selected_positions": ids,
                        "evidence_fraction_retained": len(set(evidence) & set(ids)) / len(evidence) if ids is not None else None,
                        "fp16_context_bytes": 2 * channels * n, "context_budget_bytes": budget, "stored_context_bytes": stored,
                        "stored_fraction_of_fp16": stored / (2 * channels * n),
                        "shared_fp16_suffix_payload_bytes": 2 * channels * suffix.numel(), "stored_end_of_decode_bytes": live,
                        "prefill_ms": prefill_ms, "question_scoring_ms": scoring_ms if policy in ("question", "hybrid") else 0,
                        "packing_selection_ms": encode_ms, "suffix_ms": suffix_ms, "decode_ms": decode_ms,
                        "resident_full_prefill_for_paired_evaluation": True,
                        "peak_allocated_bytes": max(prefill_peak, torch.cuda.max_memory_allocated(device)), "reconstruction": reconstruction})
        del state, teacher
    if smoke or row["id"].endswith("-00"):
        results[0]["full_retention_control"] = verify_full_retention(model, torch.cat((context, suffix)), eos)
    return results


@torch.inference_mode()
def systems(model, device, smoke):
    lengths = (2048,) if smoke else (2048, 4096)
    batches = (1,) if smoke else (1, 8)
    rng = torch.Generator(device=device).manual_seed(SEED)
    rows = []
    for batch in batches:
        for length in lengths:
            seq = torch.randint(100, 10000, (batch, length + 1), device=device, generator=rng)
            prefill = forward(model, seq[:, :-1]).past_key_values
            shape = tuple(prefill[0][0].shape)
            channels = 2 * len(prefill) * shape[0] * shape[1] * shape[-1]
            for policy in POLICIES:
                scores = torch.linspace(0, 1, length, device=device)
                selection = choose_positions(length, channels, scores, policy) if policy in ("sink_recent", "question", "hybrid") else None
                state = CacheStore(prefill, policy, selection)
                repetitions = 2 if smoke else 10
                timings = {"pack": timed_repetitions(lambda: CacheStore(prefill, policy, selection), device, repetitions),
                           "unpack": timed_repetitions(state.cache, device, repetitions),
                           "decode_step_including_unpack": timed_repetitions(lambda: forward(model, seq[:, -1:], state.cache(), length), device, repetitions)}
                rows.append({"batch": batch, "length": length, "policy": policy, "stored_bytes": state.size, **timings})
            del prefill, state
    return rows


def policy_metrics(group, baseline):
    correct = [row["correct"] for row in group if baseline[row["id"]]]
    retained = [row["evidence_fraction_retained"] for row in group if row["evidence_fraction_retained"] is not None]
    answer_count = sum(row["answer_tokens"] for row in group)
    return {"prompts": len(group), "accuracy": float(np.mean([row["correct"] for row in group])),
            "reference_correct_count": len(correct), "conditional_accuracy": float(np.mean(correct)) if correct else None,
            "answer_nll_per_token": sum(row["answer_nll"] for row in group) / answer_count,
            "post_suffix_logit_kl_mean": float(np.mean([row["post_suffix_logit_kl"] for row in group])),
            "teacher_forced_kl_per_token": sum(sum(row["teacher_forced_logit_kl_by_token"]) for row in group) / answer_count,
            "evidence_fraction_retained_mean": float(np.mean(retained)) if retained else None,
            "stored_context_bytes_mean": float(np.mean([row["stored_context_bytes"] for row in group])),
            "stored_fraction_of_fp16_mean": float(np.mean([row["stored_fraction_of_fp16"] for row in group]))}


def summarize(rows):
    baseline = {row["id"]: row["correct"] for row in rows if row["policy"] == "fp16"}
    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, len(baseline), size=(2000, len(baseline)))
    summary = []
    for policy in POLICIES:
        group = [row for row in rows if row["policy"] == policy]
        different = np.array([row["correct"] - baseline[row["id"]] for row in group])
        summary.append({"policy": policy, **policy_metrics(group, baseline),
                        "paired_delta_95_interval": np.quantile(different[sample].mean(1), [.025, .975]).tolist()})
    return summary


def cell_breakdown(rows):
    baseline = {row["id"]: row["correct"] for row in rows if row["policy"] == "fp16"}
    dimensions = ("target_context_tokens", "evidence_location", "distractors")
    groups = {}
    for row in rows:
        key = (row["policy"], *(row[name] for name in dimensions))
        groups.setdefault(key, []).append(row)
    return [{"policy": key[0], **dict(zip(dimensions, key[1:])), **policy_metrics(group, baseline)}
            for key, group in sorted(groups.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda")
    model, tokenizer = load_model("model_target", device)
    cases = read_records(DATA / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz")
    out = RESULTS / "task2" / ("kv_smoke" if args.smoke else "kv")
    results = []
    for i, row in enumerate(cases[:1 if args.smoke else None], 1):
        path = out / "prompts" / f"{row['id']}.json"
        rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        if not rows or "teacher_forced_logit_kl_by_token" not in rows[0]:
            rows = evaluate(model, tokenizer, row, device, args.smoke)
            write_json(path, rows)
        results.extend(rows)
        print(f"Retrieval {i}/{1 if args.smoke else len(cases)}", flush=True)
    write_json(out / "summary.json", {"seed": SEED, "environment": device_metadata(device), "results": summarize(results),
                                     "cells": cell_breakdown(results)})
    write_json(out / "systems.json", systems(model, device, args.smoke))


if __name__ == "__main__":
    main()

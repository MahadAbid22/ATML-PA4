"""Exact speculative sampler, joint-law validation, and fixed prefix bank preparation."""

import argparse
import itertools
import random
import time

import torch

from pa4.common import DATA, RESULTS, SEED, load_model, read_records, sync, write_json, write_records


def sample(probs, rng):
    return torch.multinomial(probs, 1, generator=rng).squeeze(-1)


def verify_proposal(p, q, proposed, rng, *, use_residual=True):
    indices = proposed.unsqueeze(-1)
    p_value = p.gather(-1, indices).squeeze(-1)
    q_value = q.gather(-1, indices).squeeze(-1)
    uniform = torch.rand(proposed.shape, device=p.device, generator=rng)
    accepted = uniform * q_value < p_value
    residual = (p - q).clamp_min(0)
    if use_residual:
        residual = torch.where(residual.sum(-1, keepdim=True) > 0, residual, p)
    else:
        residual = p
    return accepted, torch.where(accepted, proposed, sample(residual, rng))


def markov_validation(trials=100_000):
    from scipy.stats import chisquare

    p = torch.tensor([[.48, .33, .19], [.23, .49, .28], [.33, .20, .47]], dtype=torch.float64)
    q = torch.tensor([[.15, .65, .20], [.64, .12, .24], [.10, .33, .57]], dtype=torch.float64)
    sequences = list(itertools.product(range(3), repeat=3))
    probabilities = [float(p[0, a] * p[a, b] * p[b, c]) for a, b, c in sequences]
    expected = torch.tensor(probabilities, dtype=torch.float64) * trials
    assert expected.min() >= 10
    result = {"trials": trials, "seed": SEED, "target": p.tolist(), "draft": q.tolist(),
              "sequences": sequences, "target_joint_probabilities": probabilities}
    for use_residual in (True, False):
        rng = torch.Generator().manual_seed(SEED)
        output = torch.zeros((trials, 3), dtype=torch.long)
        cursor = torch.zeros(trials, dtype=torch.long)
        state = torch.zeros_like(cursor)
        # Two proposals per round, with a target bonus if both fit and are accepted.
        for _ in range(3):
            first = sample(q[state], rng)
            second = sample(q[first], rng)
            a1, token1 = verify_proposal(p[state], q[state], first, rng, use_residual=use_residual)
            a2, token2 = verify_proposal(p[first], q[first], second, rng, use_residual=use_residual)
            bonus = sample(p[second], rng)
            first_mask = cursor < 3
            second_mask = a1 & (cursor < 2)
            bonus_mask = a1 & a2 & (cursor < 1)
            output[first_mask, cursor[first_mask]] = token1[first_mask]
            output[second_mask, cursor[second_mask] + 1] = token2[second_mask]
            output[bonus_mask, cursor[bonus_mask] + 2] = bonus[bonus_mask]
            state = torch.where(bonus_mask, bonus, torch.where(second_mask, token2, token1))
            cursor += first_mask.long() + second_mask.long() + bonus_mask.long()
        counts = torch.bincount(output @ torch.tensor([9, 3, 1]), minlength=27).tolist()
        statistic, p_value = chisquare(counts, expected.tolist())
        result["exact" if use_residual else "wrong_rejection_distribution"] = {
            "counts": counts, "chi_square": float(statistic), "p_value": float(p_value),
        }
    assert result["exact"]["p_value"] >= .01
    assert result["wrong_rejection_distribution"]["p_value"] < .01
    return result


class Policy:
    def __init__(self, model, prompt):
        self.model = model
        self.device = prompt.device
        self.cache = None
        self.next_probs = self.append(prompt, last_only=True)[-1]

    def append(self, ids, last_only=False):
        output = self.model(
            input_ids=ids.reshape(1, -1), past_key_values=self.cache, use_cache=True,
            logits_to_keep=1 if last_only else 0,
        )
        self.cache = output.past_key_values
        probs = output.logits[0].float().softmax(-1)
        self.next_probs = probs[-1]
        return probs

    @property
    def length(self):
        return self.cache.get_seq_length()

    def crop(self, length):
        self.cache.crop(length)


def check_cache(model, prompt):
    cut = prompt.numel() // 2
    full = model(input_ids=prompt.reshape(1, -1), use_cache=False).logits[0].float()
    policy = Policy(model, prompt[:cut])
    split = policy.append(prompt[cut:])
    reference = full[cut:].softmax(-1)
    difference = (split - reference).abs()
    max_tv = (difference.sum(-1) / 2).max().item()
    tolerance = 1e-4 if model.dtype == torch.float32 else .03
    if max_tv > tolerance:
        raise AssertionError(f"Split prefill changed the next-token distribution by TV={max_tv:.6g}")
    policy.crop(cut)
    assert policy.length == cut
    replay = policy.append(prompt[cut:])
    torch.testing.assert_close(replay, split, rtol=.002, atol=1e-4)
    assert policy.length == prompt.numel() and replay.isfinite().all()
    return {"dtype": str(model.dtype), "prefill_max_abs_probability_error": difference.max().item(),
            "prefill_max_tv": max_tv, "prefill_tv_tolerance": tolerance,
            "crop_replay_max_abs_probability_error": (replay - split).abs().max().item()}


@torch.inference_mode()
def generate(model, prompt, cap, rng, eos=(), profile=False):
    if profile:
        sync(prompt.device)
    start = time.perf_counter()
    policy = Policy(model, prompt)
    if profile:
        sync(prompt.device)
    decode_start = time.perf_counter()
    emitted = []
    while len(emitted) < cap:
        token = sample(policy.next_probs, rng)
        emitted.append(int(token))
        if emitted[-1] in eos or len(emitted) == cap:
            break
        policy.append(token)
    if profile:
        sync(prompt.device)
        return emitted, {"prefill_ms": (decode_start - start) * 1000,
                         "decode_ms": (time.perf_counter() - decode_start) * 1000,
                         "decode_passes": max(0, len(emitted) - 1)}
    return emitted


@torch.inference_mode()
def speculative(target, draft, prompt, cap, gamma, rng, eos=(), profile=False, attention_mask=None):
    if gamma < 1 or cap < 0:
        raise ValueError("Proposal length must be positive and token cap nonnegative")
    if attention_mask is not None:
        if attention_mask.shape != prompt.shape:
            raise ValueError("A prompt and its padding mask must have the same shape")
        prompt = prompt[attention_mask.bool()]
    if prompt.ndim != 1 or not prompt.numel():
        raise ValueError("A speculative prompt must be a nonempty one-dimensional sequence")
    device = prompt.device

    def timestamp():
        if profile:
            sync(device)
        return time.perf_counter()

    start = timestamp()
    p, q = Policy(target, prompt), Policy(draft, prompt)
    prefill_ms = (timestamp() - start) * 1000
    output, rounds = [], []
    pending = None
    while len(output) < cap and (not output or output[-1] not in eos):
        cached_length = p.length
        assert q.length == cached_length
        initial_p = p.next_probs
        proposals, q_vectors = [], []
        start = timestamp()
        # Consume a residual or bonus token on the draft. The target consumes
        # it in this round's verification, avoiding a separate target pass.
        advances = int(pending is not None)
        if pending is not None:
            q.append(pending)
        proposal_start = timestamp()
        for _ in range(min(gamma, cap - len(output))):
            q_vectors.append(q.next_probs)
            proposed = sample(q.next_probs, rng)
            proposals.append(proposed)
            q.append(proposed)
            if int(proposed) in eos:
                break
        proposal_end = timestamp()
        verify_inputs = [pending, *proposals] if advances else proposals
        verified = p.append(torch.stack(verify_inputs))
        target_vectors = verified[:-1] if advances else (initial_p, *verified[:-1])
        verification_end = timestamp()
        accepted = examined = 0
        replacement = None
        for proposal, target_probs, draft_probs in zip(proposals, target_vectors, q_vectors):
            examined += 1
            keep, token = verify_proposal(target_probs, draft_probs, proposal, rng)
            output.append(int(token))
            if not bool(keep):
                replacement = token
                break
            accepted += 1
        if accepted == len(proposals) and len(output) < cap and output[-1] not in eos:
            replacement = sample(p.next_probs, rng)
            output.append(int(replacement))
        sampling_end = timestamp()
        if accepted < len(proposals):
            p.crop(cached_length + advances + accepted)
            q.crop(cached_length + advances + accepted)
        pending = replacement
        cache_end = timestamp()
        assert p.length == q.length == prompt.numel() + len(output) - int(pending is not None)
        rounds.append({
            "proposed": len(proposals), "examined": examined, "accepted": accepted,
            "target_passes": 1,
            "target_verification_tokens": len(verify_inputs),
            "draft_passes": len(proposals) + advances,
            "advanced_pending_token": bool(advances),
            "draft_ms": 1e3 * (proposal_end - proposal_start) if profile else None,
            "verification_ms": 1e3 * (verification_end - proposal_end) if profile else None,
            "sampling_ms": 1e3 * (sampling_end - verification_end) if profile else None,
            "cache_ms": 1e3 * (proposal_start - start + cache_end - sampling_end) if profile else None,
        })
    return output, {"prefill_ms": prefill_ms if profile else None, "rounds": rounds}


def heldout_prompts():
    math = read_records(DATA / "public_locked" / "gsm8k_test_locked.jsonl.gz")
    short = read_records(DATA / "short_form" / "short_test.jsonl")
    return [(f"GSM8K-{row['order']:04d}", row["example"]["question"], "math") for row in math] + [
        (row["id"], row["input"], "short") for row in short
    ]


def encode_prompt(tokenizer, text, device):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
        return_tensors="pt",
    )[0].to(device)


def eos_ids(model):
    value = model.generation_config.eos_token_id
    return (value,) if isinstance(value, int) else tuple(value or ())


def prefix_rows(prompt_id, text, domain, bank, sequence, seed):
    selection = random.Random(f"PA4-banks-v1:6304:{prompt_id}:{bank}")
    for lo, hi, count in ((1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)):
        options = range(lo, min(hi, len(sequence)) + 1)
        for position in sorted(selection.sample(options, min(count, len(options)))):
            yield {"prompt_id": prompt_id, "prompt": text, "domain": domain, "bank": bank,
                   "position": position, "response_prefix_token_ids": sequence[:position - 1],
                   "source_length": len(sequence), "source_generation_seed": seed}


def build_banks(device, limit=None):
    from pa4.distillation import batch_rollout

    prompts = heldout_prompts()[:limit]
    destination = DATA / "prefix_banks" if limit is None else RESULTS / "task3" / "prefix_smoke"
    for model_key, bank, offset in (("model_target", "teacher", 0), ("model_draft", "original_draft", 123)):
        path = destination / f"{bank}.jsonl.gz"
        if path.is_file():
            continue
        model, tokenizer = load_model(model_key, device)
        eos = eos_ids(model)
        rows = []
        for start in range(0, len(prompts), 8):
            group = prompts[start:start + 8]
            seeds = [SEED + 10007 * (start + j) + offset for j in range(len(group))]
            inputs = [encode_prompt(tokenizer, text, device) for _, text, _ in group]
            responses = batch_rollout(model, inputs, 192, seeds)
            for (prompt_id, text, domain), sequence, seed in zip(group, responses, seeds):
                rows.extend(prefix_rows(prompt_id, text, domain, bank, sequence, seed))
            print(f"{bank}: {min(start + 8, len(prompts))}/{len(prompts)}", flush=True)
        write_records(path, rows)
        del model
        torch.cuda.empty_cache()
    rows = read_records(destination / "teacher.jsonl.gz") + read_records(destination / "original_draft.jsonl.gz")
    write_records(destination / "prefix_banks_locked.jsonl.gz", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("markov", "prefix-banks"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "markov":
        torch.set_num_threads(min(4, torch.get_num_threads()))
        write_json(RESULTS / "task3" / "markov_validation.json", markov_validation())
        print("Exact sampler and negative control passed.")
    else:
        build_banks(torch.device("cuda"), args.limit)


if __name__ == "__main__":
    main()

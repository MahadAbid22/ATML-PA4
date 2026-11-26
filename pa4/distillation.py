"""Task 3 off-policy and on-policy full-vocabulary distillation."""

import argparse
import json
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from pa4.common import DATA, MODELS, RESULTS, ROOT, SEED, device_metadata, load_model, read_records, sync, write_json, write_records
from pa4.speculative import encode_prompt, eos_ids, generate, heldout_prompts


SHAPES = {"math": (192, 30_000), "short": (32, 10_000)}
SEEDS = (6304, 6305)
METHODS = ("off", "on")
RANK = 8
ALPHA = 16
PER_UPDATE = 256
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


class Adapter(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(RANK, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, RANK, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        delta = F.linear(F.linear(x.float(), self.a), self.b) * (ALPHA / RANK)
        return self.base(x) + delta.to(x.dtype)


def inject_adapters(model):
    model.requires_grad_(False)
    adapters = {}
    for i, layer in enumerate(model.model.layers):
        for projection in PROJECTIONS:
            adapter = Adapter(getattr(layer.self_attn, projection))
            setattr(layer.self_attn, projection, adapter)
            adapters[f"{i}.{projection}"] = adapter
    return adapters


def load_adapters(model, method, seed, smoke):
    path = ROOT / "checkpoints" / ("draft_smoke" if smoke else "draft") / f"{method}_{seed}.pt"
    values = torch.load(path, weights_only=True, map_location="cpu")
    adapters = inject_adapters(model)
    for key, adapter in adapters.items():
        adapter.a.data.copy_(values[key]["a"])
        adapter.b.data.copy_(values[key]["b"])
    return adapters


@torch.no_grad()
def merge_adapters(model, adapters):
    for key, adapter in adapters.items():
        index, projection = key.split(".")
        matrix = adapter.base.weight.float() + (adapter.b @ adapter.a) * (ALPHA / RANK)
        adapter.base.weight.copy_(matrix)
        setattr(model.model.layers[int(index)].self_attn, projection, adapter.base)


def training_prompts():
    public = read_records(DATA / "public_locked" / "gsm8k_train_locked.jsonl.gz")
    short = read_records(DATA / "short_form" / "short_train.jsonl")
    return {"math": [(str(row["source_row_index"]), row["example"]["question"]) for row in public],
            "short": [(row["id"], row["input"]) for row in short]}


def encoding_check(target_tokenizer, draft_tokenizer, prompts, device):
    for text in prompts:
        a = encode_prompt(target_tokenizer, text, device)
        b = encode_prompt(draft_tokenizer, text, device)
        torch.testing.assert_close(a, b)


@torch.inference_mode()
def batch_rollout(model, prompts, cap, seeds):
    """Left padding, independent generators, and explicit EOS per sequence."""
    device = prompts[0].device
    maximum = max(len(prompt) for prompt in prompts)
    ids = torch.stack([F.pad(prompt, (maximum - len(prompt), 0)) for prompt in prompts])
    attention = torch.stack([F.pad(torch.ones_like(prompt), (maximum - len(prompt), 0)) for prompt in prompts])
    positions = (attention.cumsum(-1) - 1).clamp_min(0)
    output = model(input_ids=ids, attention_mask=attention, position_ids=positions, use_cache=True, logits_to_keep=1)
    rngs = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    responses = [[] for _ in prompts]
    ended = [False for _ in prompts]
    eos = eos_ids(model)
    for step in range(cap):
        probabilities = output.logits[:, -1].float().softmax(-1)
        tokens = torch.stack([torch.multinomial(probs, 1, generator=rng) for probs, rng in zip(probabilities, rngs)])
        for index, token in enumerate(tokens.flatten().tolist()):
            if not ended[index]:
                responses[index].append(token)
                ended[index] = token in eos
        if all(ended) or step + 1 == cap:
            break
        attention = F.pad(attention, (0, 1), value=1)
        output = model(input_ids=tokens, position_ids=positions[:, -1:] + step + 1,
                       attention_mask=attention, past_key_values=output.past_key_values,
                       use_cache=True, logits_to_keep=1)
    return responses


def teacher_pool(teacher, tokenizer, prompts, smoke, device):
    folder = RESULTS / "task3" / ("smoke" if smoke else "full")
    path = folder / "teacher_pool.jsonl.gz"
    timing_path = folder / "teacher_pool_cost.json"
    if path.is_file() and timing_path.is_file():
        return {row["domain"] + ":" + row["source_id"]: row for row in read_records(path)}
    rows = []
    times = {}
    for domain, group in prompts.items():
        start = time.perf_counter()
        for offset in range(0, len(group), 8):
            batch = group[offset:offset + 8]
            seeds = [SEED + offset + i + (0 if domain == "math" else 10000) for i in range(len(batch))]
            ids = [encode_prompt(tokenizer, text, device) for _, text in batch]
            cap = 16 if smoke else SHAPES[domain][0]
            answers = batch_rollout(teacher, ids, cap, seeds)
            for (source, _), response, seed in zip(batch, answers, seeds):
                rows.append({"source_id": source, "domain": domain, "response": response, "seed": seed,
                             "stop": "eos" if response[-1] in eos_ids(teacher) else "cap"})
            if (offset + 8) % 80 == 0:
                print(f"Teacher pool {domain}: {min(offset + 8, len(group))}/{len(group)}", flush=True)
        sync(device)
        times[domain] = time.perf_counter() - start
    write_records(path, rows)
    write_json(timing_path, {"generation_seconds_by_domain": times, "count": len(rows),
                             "generated_tokens": sum(len(row["response"]) for row in rows),
                             "environment": device_metadata(device)})
    return {row["domain"] + ":" + row["source_id"]: row for row in rows}


def hidden_for_response(model, prompt, response):
    ids = torch.cat((prompt, torch.tensor(response, device=prompt.device)))[:-1]
    return model.model(input_ids=ids[None, :], use_cache=False).last_hidden_state[0, len(prompt) - 1:]


def train_one(teacher, student, tokenizer, prompts, pool, method, seed, device, smoke, rerun=False):
    from random import Random

    folder = RESULTS / "task3" / ("smoke" if smoke else "full")
    name = f"{method}_{seed}"
    summary = folder / name / "training.json"
    if summary.exists() and not rerun:
        return
    torch.manual_seed(seed)
    adapters = inject_adapters(student)
    params = [x for adapter in adapters.values() for x in (adapter.a, adapter.b)]
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=.01, fused=True)
    initial_scale = 4096.0
    scaler = torch.amp.GradScaler("cuda", init_scale=initial_scale)
    model_counts = {"teacher": sum(x.numel() for x in teacher.parameters()),
                    "student_frozen": sum(x.numel() for x in student.parameters() if not x.requires_grad),
                    "trainable_adapter": sum(x.numel() for x in params)}
    optimizer.zero_grad(set_to_none=True)
    times = {"student_rollout": 0.0, "teacher_scoring": 0.0, "backward": 0.0, "optimizer": 0.0}
    logs, rollouts = [], []
    used = pending = 0
    pending_loss = torch.zeros((), device=device)
    goal = 16 if smoke else sum(count for _, count in SHAPES.values())
    normalizer = min(goal, PER_UPDATE)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()

    def clock():
        sync(device)
        return time.perf_counter()

    def update():
        nonlocal pending, pending_loss
        begin = clock()
        scale = scaler.get_scale()
        scaler.unscale_(optimizer)
        for param in params:
            if param.grad is not None:
                param.grad.mul_(normalizer / pending)
        norm = nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        finished = clock()
        times["optimizer"] += finished - begin
        logs.append({"teacher_scored_tokens_total": used, "tokens_this_update": pending,
                     "loss": pending_loss.item() / pending, "lr": 3e-4,
                     "unclipped_gradient_norm": norm.item() if norm.isfinite().item() else None,
                     "skipped_overflow": scaler.get_scale() < scale})
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        pending_loss = torch.zeros((), device=device)

    for domain, (cap, quota) in SHAPES.items():
        quota = 8 if smoke else quota
        ordered = list(prompts[domain])
        Random(f"PA4:{SEED}:{domain}").shuffle(ordered)
        domain_used = presentation = 0
        while domain_used < quota:
            source, text = ordered[presentation % len(ordered)]
            prompt = encode_prompt(tokenizer, text, device)
            if method == "on":
                rollout_seed = seed + (0 if domain == "math" else 200000) + presentation
                begin = clock()
                with torch.autocast("cuda", dtype=torch.float16):
                    response = generate(student, prompt, min(cap, 16) if smoke else cap,
                                        torch.Generator(device=device).manual_seed(rollout_seed), eos_ids(student))
                times["student_rollout"] += clock() - begin
                termination = "eos" if response[-1] in eos_ids(student) else "cap"
            else:
                item = pool[domain + ":" + source]
                response, rollout_seed, termination = item["response"], item["seed"], item["stop"]
            allowed = min(len(response), quota - domain_used)
            rollouts.append({"source_id": source, "domain": domain, "presentation": presentation,
                             "rollout_seed": rollout_seed, "response_ids": response,
                             "termination": "quota" if allowed < len(response) else termination,
                             "teacher_scored_tokens": allowed})
            scored = 0
            while scored < allowed:
                count = min(allowed - scored, PER_UPDATE - pending, 64)
                context_response = response[:scored + count]
                begin = clock()
                with torch.no_grad():
                    target_h = hidden_for_response(teacher, prompt, context_response)[scored:]
                    target_logp = teacher.lm_head(target_h).float().log_softmax(-1)
                times["teacher_scoring"] += clock() - begin
                begin = clock()
                with torch.autocast("cuda", dtype=torch.float16):
                    student_h = hidden_for_response(student, prompt, context_response)[scored:]
                    student_logp = student.lm_head(student_h).float().log_softmax(-1)
                    loss = F.kl_div(student_logp, target_logp, reduction="sum", log_target=True)
                scaler.scale(loss / normalizer).backward()
                pending_loss += loss.detach()
                times["backward"] += clock() - begin
                domain_used += count
                scored += count
                pending += count
                used += count
                if pending == PER_UPDATE or used == goal:
                    update()
                    if len(logs) % 20 == 0:
                        print(f"{name}: {used}/{goal} teacher-scored tokens", flush=True)
            presentation += 1
    assert used == goal and pending == 0
    elapsed = clock() - start
    peak = torch.cuda.max_memory_allocated(device)
    checkpoint = ROOT / "checkpoints" / ("draft_smoke" if smoke else "draft") / f"{name}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    temporary = checkpoint.with_suffix(".pt.tmp")
    torch.save({key: {"a": x.a.detach().cpu(), "b": x.b.detach().cpu()} for key, x in adapters.items()}, temporary)
    temporary.replace(checkpoint)
    verify = encode_prompt(tokenizer, "Extract the year from 23 March 2009.", device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        unmerged = student(input_ids=verify[None, :], use_cache=False).logits.float()
    begin = clock()
    merge_adapters(student, adapters)
    merge_seconds = clock() - begin
    with torch.no_grad():
        merged = student(input_ids=verify[None, :], use_cache=False).logits.float()
    difference = merged - unmerged
    assert difference.isfinite().all()
    merged_path = checkpoint.with_name(f"{name}_merged")
    student.save_pretrained(merged_path, safe_serialization=True)
    write_records(folder / name / "rollouts.jsonl.gz", rollouts)
    write_json(summary, {"method": method, "seed": seed, "smoke": smoke, "quotas": {"math": 8, "short": 8} if smoke else {k: v[1] for k, v in SHAPES.items()},
                         "updates": logs, "seconds_by_stage": times, "training_seconds": elapsed,
                         "merge_seconds": merge_seconds, "merge_max_abs": difference.abs().max().item(),
                         "merge_rmse": difference.square().mean().sqrt().item(), "peak_allocated_bytes": peak,
                         "model_counts": model_counts, "initial_gradient_scale": initial_scale,
                         "lora": {"rank": RANK, "alpha": ALPHA, "dropout": 0, "projections": PROJECTIONS},
                         "environment": device_metadata(device), "revisions": json.loads((MODELS / "revisions.json").read_text(encoding="utf-8"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepare-pool", action="store_true", help="Generate frozen teacher responses without training")
    parser.add_argument("--rerun", action="store_true", help="Replace saved training results for the selected run mode")
    args = parser.parse_args()
    device = torch.device("cuda")
    teacher, tokenizer = load_model("model_target", device)
    teacher.requires_grad_(False)
    prompts = training_prompts()
    if args.smoke:
        prompts = {domain: group[:2] for domain, group in prompts.items()}
    pool = teacher_pool(teacher, tokenizer, prompts, args.smoke, device)
    if args.prepare_pool:
        return
    for method in METHODS:
        for seed in SEEDS[:1] if args.smoke else SEEDS:
            student, draft_tok = load_model("model_draft", device)
            encoding_check(tokenizer, draft_tok, [text for _, text, _ in heldout_prompts()[::30]], device)
            train_one(teacher, student, draft_tok, prompts, pool, method, seed, device, args.smoke, args.rerun)
            del student
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

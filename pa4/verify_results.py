"""Check the saved full-run records against the required experiment counts."""

import json
import random

from pa4.common import DATA, RESULTS, SEED, read_records, write_json
from pa4.compression import conditions, full_hellaswag
from pa4.kv_cache import POLICIES
from pa4.mqar import CHECKPOINT_STEPS, CONDITIONS, SEEDS as MQAR_SEEDS
from pa4.spec_benchmark import model_keys, workloads


def main():
    checked = []
    missing = []
    unexpected_counts = []
    recorded_failures = []

    def check(path):
        target = RESULTS / path
        if not target.is_file():
            missing.append(path)
            return None
        checked.append(path)
        if path.endswith(".jsonl.gz"):
            return read_records(target)
        return json.loads(target.read_text(encoding="utf-8"))

    def expect(path, got, expected):
        if got != expected:
            unexpected_counts.append({"path": path, "expected": expected, "actual": got})

    def check_speed(folder, prompts):
        primary = [(gamma, repetition, False) for gamma in (2, 4) for repetition in (0, 1)]
        math_ids = [prompt_id for prompt_id, _, domain, _ in prompts if domain == "math"]
        diagnostic_ids = set(random.Random(SEED).sample(math_ids, min(24, len(math_ids))))
        for prompt_id, _, domain, _ in prompts:
            path = f"{folder}/speed/{prompt_id}.jsonl.gz"
            rows = check(path)
            if rows is None:
                continue
            expected = primary.copy()
            if prompt_id in diagnostic_ids:
                expected += [(gamma, repetition, True) for gamma, repetition, _ in primary]
            actual = [(row["gamma"], row["repetition"], row["diagnostic"]) for row in rows]
            expect(path + " paired conditions", [list(pair) for pair in sorted(actual)],
                   [list(pair) for pair in sorted(expected)])
            expect(path + " prompt identity", all(row["id"] == prompt_id and row["domain"] == domain for row in rows), True)
            expect(path + " paired generation caps", all(
                (x["new_tokens"] == 64 and not x["eos"]) if row["diagnostic"] else 1 <= x["new_tokens"] <= 64
                for row in rows for x in (row["spec"], row["target"])
            ), True)

    task1 = "task1/full"
    check(f"{task1}/calibration.json")
    check(f"{task1}/paired_bootstrap.json")
    for method, level in conditions():
        name = method if level is None else f"{method}_{level}"
        folder = f"{task1}/{name}"
        record = check(f"{folder}/summary.json")
        if record and method.startswith("P"):
            expect(folder + " assigned pruned weights", sum(row["assigned_zeros"] for row in record["projections"]),
                   round(level * record["eligible_weights"]))
        if record and method == "Q3":
            budget_path = RESULTS / task1 / f"Q2_{level}" / "summary.json"
            if budget_path.is_file():
                budget = json.loads(budget_path.read_text(encoding="utf-8"))["packed_model_bytes_estimate"]
                expect(folder + " matched packed budget", record["packed_model_bytes_estimate"] <= budget, True)
        failure = RESULTS / folder / "failure.json"
        if failure.is_file() and record is None:
            recorded_failures.append(check(f"{folder}/failure.json"))
        for suite in ("wikitext2_test", "c4_validation", "hellaswag"):
            scores = check(f"{folder}/{suite}.jsonl.gz")
            if scores is not None:
                if suite == "hellaswag":
                    expect(f"{folder}/{suite}", len(scores), 2000 if full_hellaswag(method, level) else 512)
                else:
                    expect(f"{folder}/{suite}", sum(item["N"] for item in scores), 50_000)

    attention = check("task2/attention.json")
    if attention:
        expect("task2/attention.json rows", len(attention["rows"]), 6 * 2 * 4)
        recorded_failures.extend({"task": "task2a", "condition": row} for row in attention["rows"] if row["status"] != "ok")
    sweep = check("task2/mqar_sweep.json")
    if sweep is not None:
        expect("task2/mqar_sweep.json rows", len(sweep), 16)
    check("task2/mqar_intervention_plan.json")
    for method, k, regime in CONDITIONS:
        for seed in MQAR_SEEDS:
            path = f"task2/mqar/{method}_K{k}_{regime}_{seed}.json"
            row = check(path)
            if row:
                expect(path + " updates", row["steps"], 4500)
                expect(path + " development checkpoints", [x["step"] for x in row["development"]], list(CHECKPOINT_STEPS))
    kv = check("task2/kv/summary.json")
    if kv:
        expect("task2/kv/summary.json factorial rows", len(kv.get("cells", [])), 18 * len(POLICIES))
    systems = check("task2/kv/systems.json")
    if systems is not None:
        expect("task2/kv/systems.json rows", len(systems), 2 * 2 * len(POLICIES))
    for case in read_records(DATA / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz"):
        path = f"task2/kv/prompts/{case['id']}.json"
        cases = check(path)
        if cases is not None:
            expect(path + " policies", sorted(row["policy"] for row in cases), sorted(POLICIES))
            for row in cases:
                expect(path + " teacher-forced KL length", len(row["teacher_forced_logit_kl_by_token"]), row["answer_tokens"])
                if row["policy"].startswith("int4_"):
                    expect(path + " INT4 bytes", row["stored_context_bytes"], row["context_budget_bytes"])
                elif row["policy"] != "fp16":
                    expect(path + " compressed-cache budget", row["stored_context_bytes"] <= row["context_budget_bytes"], True)
                elif case["id"].endswith("-00"):
                    expect(path + " full-retention control", "full_retention_control" in row, True)

    task3 = "task3/full"
    trial = check("task3/markov_validation.json")
    if trial:
        expect("task3/markov_validation.json trials", trial["trials"], 100_000)
        expect("task3/markov_validation.json test decisions", trial["exact"]["p_value"] >= .01 > trial["wrong_rejection_distribution"]["p_value"], True)
    check(f"{task3}/cache_validation.json")
    check(f"{task3}/teacher_pool_cost.json")
    comparisons = check(f"{task3}/paired_comparisons.json")
    if comparisons:
        expect(f"{task3}/paired_comparisons.json within-draft strata", len(comparisons["within_draft"]), 44)
        expect(f"{task3}/paired_comparisons.json between-draft strata", len(comparisons["between_drafts"]), 50)
    prompts = workloads()
    unmerged = f"{task3}/off_6304_unmerged"
    check(f"{unmerged}/speed_summary.json")
    check_speed(unmerged, prompts[:24])
    prompt_ids = {row[0] for row in prompts}
    references = check(f"{task3}/reference_prefix_banks.jsonl.gz")
    if references is not None:
        for bank in ("teacher", "original_draft"):
            expect(f"{task3}/reference_prefix_banks.jsonl.gz {bank} prompts",
                   sorted({row["prompt_id"] for row in references if row["bank"] == bank}), sorted(prompt_ids))
    drafts = model_keys(False)
    banks = {"teacher", "original_draft", "exact_spec_original_gamma4", *drafts[1:]}
    original_keys = None
    for model in drafts:
        folder = f"{task3}/{model}"
        if model != "original":
            train = check(f"{folder}/training.json")
            if train:
                expect(folder + " quotas", train["quotas"], {"math": 30_000, "short": 10_000})
                expect(folder + " teacher-scored tokens", sum(x["tokens_this_update"] for x in train["updates"]), 40_000)
            rollouts = check(f"{folder}/rollouts.jsonl.gz")
            if rollouts is not None:
                for domain, tokens in (("math", 30_000), ("short", 10_000)):
                    expect(folder + f" {domain} rollout quota", sum(row["teacher_scored_tokens"] for row in rollouts if row["domain"] == domain), tokens)
        check(f"{folder}/speed_summary.json")
        check(f"{folder}/target_vs_exact_prefix_control.json")
        agreement = check(f"{folder}/agreement.jsonl.gz")
        if agreement is not None:
            keys = {(row["bank"], row["prompt_id"], row["position"]) for row in agreement}
            expect(folder + " unique prefix positions", len(keys), len(agreement))
            expect(folder + " evaluated prefix banks", sorted({key[0] for key in keys}), sorted(banks))
            if model == "original":
                original_keys = keys
            elif original_keys is not None:
                expect(folder + " identical frozen prefix IDs", keys == original_keys, True)
        answers = check(f"{folder}/answer_quality.jsonl.gz")
        if answers is not None:
            expect(folder + " answer-quality prompts", len(answers), 120)
            expect(folder + " answer-quality prompt IDs", sorted({row["id"] for row in answers}), sorted(prompt_ids))
        check_speed(folder, prompts)

    status = "incomplete" if missing or unexpected_counts else "complete"
    write_json(RESULTS / "setup" / "experiment_inventory.json", {
        "status": status, "verified_files": len(checked), "missing": missing,
        "unexpected_counts": unexpected_counts, "recorded_failed_or_unsupported_conditions": recorded_failures,
    })
    print(f"Experiment inventory {status}: {len(checked)} files, {len(missing)} missing, {len(unexpected_counts)} count mismatches")
    return int(status != "complete")


if __name__ == "__main__":
    raise SystemExit(main())

"""Check the saved full-run records against the required experiment counts."""

import json

from pa4.common import DATA, RESULTS, read_records, write_json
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

    task1 = "task1/full"
    check(f"{task1}/calibration.json")
    check(f"{task1}/paired_bootstrap.json")
    for method, level in conditions():
        name = method if level is None else f"{method}_{level}"
        folder = f"{task1}/{name}"
        record = check(f"{folder}/summary.json")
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

    task3 = "task3/full"
    trial = check("task3/markov_validation.json")
    if trial:
        expect("task3 Markov trials", trial["trials"], 100_000)
        expect("task3 Markov test decisions", trial["exact"]["p_value"] >= .01 > trial["wrong_rejection_distribution"]["p_value"], True)
    check(f"{task3}/cache_validation.json")
    check(f"{task3}/teacher_pool_cost.json")
    check(f"{task3}/off_6304_unmerged/speed_summary.json")
    required = {(g, r) for g in (2, 4) for r in (0, 1)}
    for model in model_keys(False):
        folder = f"{task3}/{model}"
        if model != "original":
            train = check(f"{folder}/training.json")
            if train:
                expect(folder + " quotas", train["quotas"], {"math": 30_000, "short": 10_000})
                expect(folder + " teacher-scored tokens", sum(x["tokens_this_update"] for x in train["updates"]), 40_000)
        check(f"{folder}/speed_summary.json")
        check(f"{folder}/target_vs_exact_prefix_control.json")
        check(f"{folder}/agreement.jsonl.gz")
        answers = check(f"{folder}/answer_quality.jsonl.gz")
        if answers is not None:
            expect(folder + " answer-quality prompts", len(answers), 120)
        diagnostic = 0
        prompt_files = 0
        for prompt_id, _, _, _ in workloads():
            path = f"{folder}/speed/{prompt_id}.jsonl.gz"
            rows = check(path)
            if rows is not None:
                prompt_files += 1
                primary = sorted((row["gamma"], row["repetition"]) for row in rows if not row["diagnostic"])
                expect(path + " primary conditions", [list(pair) for pair in primary], [list(pair) for pair in sorted(required)])
                diagnostic += sum(row["diagnostic"] for row in rows)
        if prompt_files == 120:
            expect(folder + " fixed-64 timing records", diagnostic, 24 * len(required))

    status = "incomplete" if missing or unexpected_counts else "complete"
    write_json(RESULTS / "setup" / "experiment_inventory.json", {
        "status": status, "verified_files": len(checked), "missing": missing,
        "unexpected_counts": unexpected_counts, "recorded_failed_or_unsupported_conditions": recorded_failures,
    })
    print(f"Experiment inventory {status}: {len(checked)} files, {len(missing)} missing, {len(unexpected_counts)} count mismatches")
    return int(status != "complete")


if __name__ == "__main__":
    raise SystemExit(main())

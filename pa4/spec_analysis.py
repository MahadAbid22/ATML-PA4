"""Recompute matched-prompt Task 3 comparisons from saved timing records."""

import statistics
from collections import defaultdict

import numpy as np

from pa4.common import RESULTS, SEED, read_records, write_json
from pa4.spec_benchmark import model_keys


def prompt_observations(folder):
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted((folder / "speed").glob("*.jsonl.gz")):
        for row in read_records(path):
            key = (row["gamma"], row["domain"], row["diagnostic"])
            groups[key][row["id"]].append(row)

    observations = {}
    for key, prompts in groups.items():
        observations[key] = {}
        for prompt_id, repetitions in prompts.items():
            rounds = [round_ for row in repetitions for round_ in row["spec"]["rounds"]]
            observations[key][prompt_id] = (
                statistics.mean(row["spec"]["tokens_per_second"] / row["target"]["tokens_per_second"]
                                for row in repetitions),
                sum(row["accepted"] for row in rounds),
                sum(row["examined"] for row in rounds),
                statistics.mean(row["spec"]["total_ms"] for row in repetitions),
            )
    return observations


def estimates(rows):
    speed_ratio, accepted, examined, latency = np.moveaxis(rows, -1, 0)
    return np.stack((speed_ratio.mean(-1), accepted.sum(-1) / examined.sum(-1), latency.mean(-1)), axis=-1)


def interval(point, draws):
    labels = ("throughput_ratio", "acceptance_examined", "speculative_latency_ms")
    bounds = np.quantile(draws, [.025, .975], axis=0).T
    return {label: {"estimate": float(estimate), "ci95": limits.tolist()}
            for label, estimate, limits in zip(labels, point, bounds)}


def main():
    root = RESULTS / "task3" / "full"
    names = (*model_keys(False), "off_6304_unmerged")
    observations = {name: prompt_observations(root / name) for name in names}
    empty = [name for name, groups in observations.items() if not groups]
    if empty:
        raise ValueError(f"Missing Task 3 timing records for {', '.join(empty)}")

    within_draft = []
    for name, groups in observations.items():
        for (gamma, domain, diagnostic), prompts in sorted(groups.items()):
            rows = np.array([prompts[prompt_id] for prompt_id in sorted(prompts)])
            rng = np.random.default_rng(SEED)
            sample = rng.integers(0, len(rows), size=(2000, len(rows)))
            within_draft.append({"draft": name, "gamma": gamma, "domain": domain,
                                 "diagnostic": diagnostic, "prompts": len(rows),
                                 **interval(estimates(rows), estimates(rows[sample]))})

    draft_pairs = [
        *((name, "original") for name in names[1:-1]),
        ("on_6304", "off_6304"),
        ("on_6305", "off_6305"),
        ("off_6304_unmerged", "off_6304"),
    ]
    between_drafts = []
    for draft, reference in draft_pairs:
        left, right = observations[draft], observations[reference]
        for group in sorted(left.keys() & right.keys()):
            gamma, domain, diagnostic = group
            if draft.endswith("_unmerged") and diagnostic:
                continue
            prompt_ids = sorted(left[group].keys() & right[group].keys())
            if not prompt_ids:
                continue
            rows = np.array([left[group][prompt_id] for prompt_id in prompt_ids])
            control = np.array([right[group][prompt_id] for prompt_id in prompt_ids])
            rng = np.random.default_rng(SEED)
            sample = rng.integers(0, len(rows), size=(2000, len(rows)))
            between_drafts.append({
                "draft": draft, "reference": reference, "gamma": gamma, "domain": domain,
                "diagnostic": diagnostic, "prompts": len(prompt_ids), "prompt_ids": prompt_ids,
                **interval(estimates(rows) - estimates(control), estimates(rows[sample]) - estimates(control[sample])),
            })
    write_json(root / "paired_comparisons.json", {
        "bootstrap": {"unit": "prompt", "draws": 2000, "seed": SEED},
        "metrics": {
            "throughput_ratio": "mean per-prompt ratio to its adjacent target-only run",
            "acceptance_examined": "pooled accepted proposals divided by examined proposals",
            "speculative_latency_ms": "mean per-prompt speculative request time",
        },
        "between_drafts_order": "draft minus reference on identical prompt IDs",
        "within_draft": within_draft,
        "between_drafts": between_drafts,
    })


if __name__ == "__main__":
    main()

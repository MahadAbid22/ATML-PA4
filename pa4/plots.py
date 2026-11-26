"""Render numerical plots from the recorded PA4 files."""

import argparse
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pa4.common import RESULTS


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(figure, directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def compression(root, out):
    rows = [load(path) for path in sorted(root.glob("*/summary.json"))]
    if not rows:
        return
    baseline = next((row for row in rows if row["name"] == "fp16"), None)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for panel, prefixes in enumerate((("P1", "P2", "P3", "P2_2to4"), ("Q1", "Q2", "Q3"))):
        axis = axes[panel]
        for method in prefixes:
            series = [row for row in rows if row["name"].rsplit("_", 1)[0] == method]
            if not series:
                continue
            def point(row):
                size = row["packed_model_bytes_estimate"] / 1e9
                sparse = (1 - row["effective_projection_nonzeros"] / row["eligible_weights"]) * 100
                return sparse if panel == 0 else size, row["quality"]["wikitext2_test"]["perplexity"]
            x, y = zip(*sorted(map(point, series)))
            axis.plot(x, y, marker="o", label=method)
        if baseline:
            axis.axhline(baseline["quality"]["wikitext2_test"]["perplexity"], color="gray", linestyle="--", label="FP16")
        axis.set(xlabel="Eligible sparsity (%)" if not panel else "Estimated packed model size (GB)", ylabel="WikiText-2 perplexity")
        axis.set_yscale("log")
        if axis.lines:
            axis.legend()
    save(fig, out, "compression_quality")
    for row in rows:
        name = row["name"]
        if not name.startswith(("P3", "Q3")):
            continue
        projections = row["projections"]
        components = sorted({entry["projection"].split(".")[-1] for entry in projections})
        blocks = sorted({int(entry["projection"].split(".")[2]) for entry in projections})
        assignment = np.zeros((len(components), len(blocks)))
        errors = assignment.copy()
        for entry in projections:
            fields = entry["projection"].split(".")
            cell = (components.index(fields[-1]), blocks.index(int(fields[2])))
            assignment[cell] = 100 * entry["assigned_zeros"] / entry["numel"] if name.startswith("P") else entry["assigned_bits"]
            errors[cell] = entry["calibration_relative_mse"]
        fig, axes = plt.subplots(2, 1, figsize=(10, 4.8), layout="constrained")
        for axis, values, unit in zip(axes, (assignment, errors), ("Sparsity (%)" if name.startswith("P") else "Bits per weight", "Relative calibration MSE")):
            color = axis.imshow(values, aspect="auto")
            axis.set(yticks=range(len(components)), yticklabels=components, xlabel="Transformer block")
            fig.colorbar(color, ax=axis, label=unit)
        save(fig, out, f"{name}_allocation")


def attention(path, out):
    if not path.exists():
        return
    rows = load(path)["rows"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for index, precision in enumerate(("torch.float16", "torch.float32")):
        for method in sorted({x["method"] for x in rows}):
            runs = [x for x in rows if x["method"] == method and x["dtype"] == precision]
            for axis, phase, measure in zip(axes[index], ("forward", "forward_backward", "forward_backward"), (
                "median_ms", "median_ms", "peak_allocated_bytes",
            )):
                points = [(row["length"], row[phase][measure]) for row in runs if phase in row and row[phase][measure] is not None]
                if points:
                    x, y = zip(*points)
                    axis.loglog(x, [v / 2**20 for v in y] if measure.endswith("bytes") else y, marker="o", label=method)
                unit = "Peak allocated (MiB)" if measure.endswith("bytes") else f"{phase.replace('_', ' ').capitalize()} (ms)"
                axis.set(xlabel="Sequence length", ylabel=unit, title=precision.replace("torch.", ""))
    if axes[0, 0].lines:
        axes[0, 0].legend(fontsize=7)
    save(fig, out, "exact_attention")


def recall(root, out):
    data = [load(path) for path in sorted(root.glob("*.json"))]
    if not data:
        return
    groups = defaultdict(list)
    for row in data:
        groups[(row["kind"], row["K"], row["training_regime"])].append(row)
    fig, axis = plt.subplots(figsize=(11, max(3, .39 * len(groups))), layout="constrained")
    values = []
    for group in groups.values():
        bins = np.zeros((3, 4, 2))
        for run in group:
            for evaluation in run["final_test"]:
                k = (4, 8, 16).index(evaluation["K"])
                for j, bucket in enumerate(evaluation["distance_bins"]):
                    bins[k, j] += (bucket["correct"], bucket["count"])
        correct, total = bins.reshape(12, 2).T
        values.append(np.divide(correct, total, where=total > 0, out=np.full_like(correct, np.nan)) * 100)
    color = axis.imshow(values, aspect="auto", vmin=0, vmax=100)
    axis.set(xticks=range(12), xticklabels=[f"K={k}\n{span}" for k in (4, 8, 16)
                                           for span in ("0–31", "32–63", "64–127", "128+ ")],
             yticks=range(len(groups)), yticklabels=[f"{kind} K={k} {regime}" for kind, k, regime in groups],
             xlabel="Test associative load and source–query distance", ylabel="Training condition")
    fig.colorbar(color, ax=axis, label="Accuracy (%)")
    save(fig, out, "recall_distance_load")

    fig, axes = plt.subplots((len(groups) + 3) // 4, 4, figsize=(13, 2.5 * ((len(groups) + 3) // 4)),
                             squeeze=False, layout="constrained")
    for axis, ((kind, k, training_regime), group) in zip(axes.flat, groups.items()):
        steps = [row["step"] for row in group[0]["development"]]
        for regime, color in zip(("near", "mixed", "far"), ("tab:blue", "tab:orange", "tab:green")):
            accuracy = []
            for run in group:
                selected = [next(cell for cell in row["evaluation"] if cell["K"] == k and cell["regime"] == regime)
                            for row in run["development"]]
                accuracy.append([100 * cell["correct"] / cell["count"] for cell in selected])
            mean, spread = np.mean(accuracy, axis=0), np.std(accuracy, axis=0)
            axis.plot(steps, mean, color=color, marker=".", label=regime)
            axis.fill_between(steps, np.clip(mean - spread, 0, 100), np.clip(mean + spread, 0, 100), color=color, alpha=.15)
        axis.set(title=f"{kind} K={k} {training_regime}", xlabel="Optimizer updates", ylabel="Dev accuracy (%)", ylim=(0, 100))
    for axis in list(axes.flat)[len(groups):]:
        axis.axis("off")
    axes[0, 0].legend(fontsize=8)
    save(fig, out, "recall_learning_curves")


def training(root, out):
    records = [load(path) for path in sorted(root.glob("*/training.json"))]
    if not records:
        return
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    for row in records:
        curve = row["updates"]
        axis.plot([x["teacher_scored_tokens_total"] for x in curve], [x["loss"] for x in curve],
                  marker="." if len(curve) == 1 else None, label=f"{row['method']} {row['seed']}")
    axis.set(xlabel="Teacher-scored response tokens", ylabel="Forward KL per token")
    axis.legend()
    save(fig, out, "draft_distillation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    split = "smoke" if args.smoke else "full"
    out = RESULTS / "figures" / split
    compression(RESULTS / "task1" / split, out)
    attention(RESULTS / "task2" / ("attention_smoke.json" if args.smoke else "attention.json"), out)
    recall(RESULTS / "task2" / ("mqar_smoke" if args.smoke else "mqar"), out)
    training(RESULTS / "task3" / split, out)


if __name__ == "__main__":
    main()

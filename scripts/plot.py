"""Rebuild the capture maps and learning curves from the small CSV files."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(file):
    with (ROOT / file).open() as stream:
        return list(csv.DictReader(stream))


def regions():
    centres = read("data/regions.csv")
    spots = read("data/spots.csv")
    samples = list(dict.fromkeys(r["sample"] for r in centres))
    assert len(samples) == 10 and len(centres) == 20 and len(spots) == 8116
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.1), sharex=True, sharey=True, layout="constrained")
    for ax, sample in zip(axes.flat, samples, strict=True):
        grid = {(int(s["x"]), int(s["y"])): s["region"] for s in spots if s["sample"] == sample}
        ax.scatter(*zip(*grid), color="C7", s=4, alpha=.42, linewidths=0)
        pair = [r for r in centres if r["sample"] == sample]
        assert len(pair) == 2
        for j, r in enumerate(pair):
            x, y = int(r["x"]), int(r["y"])
            xy = [p for p, region in grid.items() if region == r["region"]]
            assert len(xy) == 13 and (x, y) in xy
            ax.scatter(*zip(*xy), color=f"C{j}", s=10, linewidths=0)
            dx = 9 if x < 34 else -9
            ax.annotate(r["region"], (x, y), xytext=(dx, 0), textcoords="offset points",
                        va="center", ha="left" if dx > 0 else "right",
                        bbox=dict(facecolor="white", edgecolor="none", pad=.5))
        ax.set(title=sample, xlim=(-2, 69), ylim=(66, -2), aspect="equal",
               xticks=[0, 20, 40, 60], yticks=[0, 20, 40, 60])
    fig.savefig(ROOT / "figures/regions.png", dpi=150)


def curves():
    loss = read("results/loss.csv")
    summary = read("results/checkpoints.csv")
    epochs = [int(r["epoch"]) for r in summary]
    assert epochs == [0, 1, 3, 5, 10, 15, 20, 30] and len(loss) == 31
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.35), layout="constrained")
    left.semilogy(range(1, 31), [float(r["train"]) for r in loss[1:]], label="Training")
    left.semilogy(range(31), [float(r["fitted"]) for r in loss], label="Dropout off")
    left.set(title="Loss on 14 training answers", ylabel="Cross-entropy")
    left.legend(frameon=False)
    for k, label, denom, marker in [
        ("exact", "Exact recall (3 training regions)", 3, "o"),
        ("biology", "Biology score (2 validation regions)", 6, "s"),
    ]:
        right.plot(epochs, np.array([float(r[k]) for r in summary]) / denom * 100,
                   marker=marker, label=label)
    right.set(title="Answers generated from the prompt", ylabel="Percent of maximum",
              ylim=(-5, 106), xticks=[0, 1, 3, 5, 10, 15, 20, 30])
    right.legend(frameon=False, fontsize=9, loc="lower right")
    for ax in (left, right):
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.25)
    fig.savefig(ROOT / "figures/learning.png", dpi=160)


if __name__ == "__main__":
    plt.style.use("default")
    regions()
    curves()

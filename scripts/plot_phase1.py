"""Render publishable Phase 1 evaluation and throughput figures."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from chrome_dino.agents import AGENTS
from chrome_dino.evaluation import read_episodes

LABELS = ["No-op", "Random", "Random hold", "Rule v1", "Rule v2"]
COLORS = ["#546b84", "#099974", "#287fa7", "#cb6c30", "#9a487d"]


def figure(title, ylabel, xlabel=None):
    fig, ax = plt.subplots(figsize=(8.8, 4.7), layout="constrained")
    fig.set_facecolor("#f7f9fc")
    ax.set(title=title, ylabel=ylabel, xlabel=xlabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d6e1e9", linewidth=0.65)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def write(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=135)
    plt.close(fig)


def plot_eval(root, folder):
    rows = read_episodes(root, "validation")
    groups = [[row for row in rows if row["agent"]["id"] == name] for name in AGENTS]
    aggregate = json.loads((root / "validation/summary.json").read_text())["agents"]
    scores = [[row["score"] for row in group] for group in groups]
    fig, ax = figure("Validation score distribution", "Browser game score")
    boxes = ax.boxplot(
        scores,
        tick_labels=LABELS,
        patch_artist=True,
        medianprops={"color": "#172b3c", "linewidth": 1.5},
    )
    for box, color in zip(boxes["boxes"], COLORS):
        box.set_facecolor(color)
        box.set_alpha(0.65)
    write(fig, folder, "score-boxplot")
    fig, ax = figure("Validation score cumulative distribution", "Share of episodes", "Score")
    for sample, label, color in zip(scores, LABELS, COLORS):
        array = sorted(sample)
        ax.step(
            array, np.arange(1, len(array) + 1) / len(array), where="post", label=label, color=color
        )
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    write(fig, folder, "score-cdf")
    fig, ax = figure("Validation survival time", "Seconds per episode")
    boxes = ax.boxplot(
        [[row["steps"] / 60 for row in group] for group in groups],
        tick_labels=LABELS,
        patch_artist=True,
        medianprops={"color": "#172b3c"},
    )
    for box, color in zip(boxes["boxes"], COLORS):
        box.set_facecolor(color)
        box.set_alpha(0.65)
    write(fig, folder, "survival")
    fig, ax = figure("Validation collision estimates", "Episodes")
    bottom = np.zeros(len(LABELS))
    for key, label, color in zip(
        ("cactusSmall", "cactusLarge", "pterodactyl", "unknown"),
        ("Small cactus", "Large cactus", "Pterodactyl", "Unknown"),
        COLORS,
    ):
        values = np.array([aggregate[name]["collisions"][key] for name in AGENTS])
        ax.bar(LABELS, values, bottom=bottom, label=label, color=color)
        bottom += values
    ax.legend()
    write(fig, folder, "collisions")
    fig, ax = figure("Validation action selection", "Share of steps")
    bottom = np.zeros(len(LABELS))
    for i, (action, color) in enumerate(zip(("No-op", "Jump", "Duck"), COLORS)):
        values = np.array([aggregate[name]["action_ratios"][i] for name in AGENTS])
        ax.bar(LABELS, values, bottom=bottom, label=action, color=color)
        bottom += values
    ax.legend()
    write(fig, folder, "action-share")


def plot_parallel(root, folder):
    data = json.loads((root / "parallel.json").read_text())
    for metric, label, name in (
        ("steps_per_s", "Combined steps / second", "parallel-throughput"),
        ("peak_tree_rss_mib", "Process tree RSS (MiB)", "parallel-memory"),
    ):
        fig, ax = figure(
            "Windows spawn benchmark (median)", label, "Independent Chrome environments"
        )
        for index, row in enumerate(data.values()):
            if metric in row:
                ax.bar(index, row[metric], color="#287fa7", width=0.57)
            else:
                ax.text(
                    index,
                    0,
                    "Skipped" if "skipped" in row else "Unavailable",
                    ha="center",
                    va="bottom",
                    color="#42546b",
                )
        ax.set_xticks(range(len(data)), list(data))
        ax.set_xlim(-0.5, len(data) - 0.5)
        ax.set_ylim(bottom=0)
        write(fig, folder, name)


def compare_courses(root, split):
    rows = read_episodes(root, split)
    by_agent = {
        name: {row["episode"]: row["course_entries"] for row in rows if row["agent"]["id"] == name}
        for name in AGENTS
    }
    result = []
    for left, right in combinations(AGENTS, 2):
        compared = first_differences = longest = 0
        for i, a in by_agent[left].items():
            b = by_agent[right][i]
            pairs = list(zip(a, b))
            compared += len(pairs)
            longest = max(longest, len(pairs))
            first_differences += any(x != y for x, y in pairs)
        result.append(
            {
                "agents": [left, right],
                "seed_pairs": len(by_agent[left]),
                "entries_compared": compared,
                "longest_shared_depth": longest,
                "seed_pairs_with_difference": first_differences,
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("figures", type=Path)
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    plot_eval(args.root, args.figures)
    plot_parallel(args.root, args.figures)
    (args.root / "course-pairs.json").write_text(
        json.dumps(
            {split: compare_courses(args.root, split) for split in ("development", "validation")},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

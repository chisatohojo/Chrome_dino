"""Render paired learning curves and stopped-policy diagnostics from saved Phase 3 data."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import pyplot as plt
from plot_phase2 import events, smooth

matplotlib.use("Agg")

LETTERS = "ABC"
NAMES = [f"{algo}-{letter}" for letter in LETTERS for algo in ("DQN", "DDQN")]
COLORS = ("#3e617d", "#c05329")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def figure(title, *, panels=1, height=4, share_y=False):
    fig, axes = plt.subplots(
        1, panels, figsize=(10, height), layout="constrained", squeeze=False, sharey=share_y
    )
    fig.patch.set_facecolor("#f8fafc")
    fig.suptitle(title)
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.21)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes[0]


def save(fig, path):
    fig.savefig(path, dpi=135)
    plt.close(fig)


def curves(base, root, output, metrics):
    for group, title in (
        ("training", "Exploratory scores · 50-episode rolling mean"),
        ("development", "Greedy evaluation · eight fixed development seeds"),
        ("speed", "Cumulative training throughput"),
    ):
        fig, axes = figure(title, panels=3, share_y=True)
        for i, ax in enumerate(axes):
            for j, algorithm in enumerate(("DQN", "DDQN")):
                name = f"{algorithm}-{LETTERS[i]}"
                color = COLORS[j]
                if group == "development":
                    rows = metrics[name]["splits"]["development8"]
                    x = [r["step"] / 1e6 for r in rows]
                    ax.plot(
                        x,
                        [r["summary"]["median"] for r in rows],
                        "o-",
                        ms=3,
                        color=color,
                        label=name,
                    )
                    ax.fill_between(
                        x,
                        [r["summary"]["q1"] for r in rows],
                        [r["summary"]["q3"] for r in rows],
                        color=color,
                        alpha=0.14,
                    )
                else:
                    rows = events((base if j == 0 else root) / name)
                    if group == "training":
                        rows = [r for r in rows if r["kind"] == "episode"]
                        x, y = (
                            np.array([r["step"] / 1e6 for r in rows]),
                            np.array([r["score"] for r in rows]),
                        )
                        ax.plot(x, y, alpha=0.15, lw=0.5, color=color)
                        ax.plot(*smooth(x, y), color=color, label=name)
                    else:
                        rows = [r for r in rows if r["kind"] == "progress" and r["seconds"] > 0]
                        ax.plot(
                            [r["step"] / 1e6 for r in rows],
                            [r["step"] / r["seconds"] for r in rows],
                            color=color,
                            label=name,
                        )
            ax.set(
                xlabel="Transitions (millions)", ylabel="Steps/s" if group == "speed" else "Score"
            )
            ax.legend(loc="best")
        save(fig, output / f"{group}.png")


def model_comparison(output, runs):
    labels = [label for label in NAMES]
    fig, (ax,) = figure("Validation scores on 64 paired seeds")
    y = np.arange(len(labels))
    for j, stage in enumerate(("selected_step", "end_step")):
        rows = [
            next(
                r["summary"]
                for r in runs[name]["splits"]["validation64"]
                if r["step"] == runs[name]["decision"][stage]
            )
            for name in labels
        ]
        med = np.array([r["median"] for r in rows])
        lower, upper = np.array([r["q1"] for r in rows]), np.array([r["q3"] for r in rows])
        ax.errorbar(
            med,
            y + (j - 0.5) * 0.26,
            xerr=[med - lower, upper - med],
            fmt="o",
            capsize=3,
            color=COLORS[j],
            label=("Development selection", "Final checkpoint")[j],
        )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Median and interquartile range")
    ax.legend()
    save(fig, output / "validation.png")

    fig, axes = figure("Learning stability by paired run", panels=2)
    for ax, key, title in zip(
        axes,
        ("drawdown", "retention"),
        ("Maximum development drawdown", "Final validation retention"),
        strict=True,
    ):
        ax.bar(
            labels,
            [100 * runs[name]["stability"][key] for name in labels],
            color=[COLORS[i % 2] for i in range(len(labels))],
        )
        ax.set_title(title)
        ax.set_ylabel("Percent")
        ax.tick_params(axis="x", labelrotation=35)
        if key == "retention":
            ax.axhline(100, color="#374151", lw=1, ls="--")
    save(fig, output / "stability.png")


def q_figures(root, output, runs):
    fig, axes = figure("Predicted Q and realized discounted reward · final models", panels=3)
    error_fig, error_axes = figure("Q minus realized return · collision-only episodes", panels=3)
    for pair, (ax, err_ax) in enumerate(zip(axes, error_axes, strict=True)):
        clouds = []
        for j, name in enumerate(NAMES[2 * pair : 2 * pair + 2]):
            path = root / "diagnostics" / name / f"{runs[name]['decision']['end_step']:07d}.npz"
            with np.load(path) as source:
                rows = source["rows"]
            clouds.append(rows)
            ax.scatter(rows[::10, 1], rows[::10, 0], s=4, alpha=0.25, color=COLORS[j], label=name)
        values = np.concatenate([rows[:, 0] - rows[:, 1] for rows in clouds])
        bins = np.histogram_bin_edges(values, bins=50)
        extent = np.concatenate([rows[:, :2].ravel() for rows in clouds])
        if len(extent):
            ax.plot(
                [extent.min(), extent.max()],
                [extent.min(), extent.max()],
                ls="--",
                lw=1,
                color="#374151",
            )
        else:
            err_ax.text(
                0.5, 0.5, "No completed collision episodes", ha="center", transform=err_ax.transAxes
            )
        for j, rows in enumerate(clouds):
            if len(rows):
                err_ax.hist(
                    rows[:, 0] - rows[:, 1],
                    bins=bins,
                    density=True,
                    histtype="step",
                    label=NAMES[2 * pair + j],
                    color=COLORS[j],
                )
        ax.set(xlabel="Realized return", ylabel="Q for chosen action")
        err_ax.set(xlabel="Signed error", ylabel="Density")
        ax.legend()
        if len(values):
            err_ax.legend()
    save(fig, output / "q-return.png")
    save(error_fig, output / "q-error.png")


def distributions(output, buffers, exploration, greedy, runs):
    fig, axes = figure("Replay buffer distributions from 100k to 1M", panels=3)
    fields = (
        ("initial_speed_fraction", "Speed below 7"),
        ("bird_speed_fraction", "Speed at least 8.5"),
        ("collision_fraction", "Terminal transitions"),
    )
    for ax, (field, title) in zip(axes, fields, strict=True):
        for i, name in enumerate(NAMES):
            rows = buffers[name]
            points = sorted(map(int, rows))
            ax.plot(
                np.array(points) / 1e6,
                [100 * rows[str(step)]["replay"][field] for step in points],
                label=name,
                color=COLORS[i % 2],
                linestyle=("-", "--", ":")[i // 2],
            )
        ax.set(xlabel="Transitions (millions)", ylabel="Percent", title=title)
    axes[-1].legend(fontsize=8)
    save(fig, output / "buffer.png")

    fig, axes = figure("Exploratory JUMP hold lengths", panels=2)
    for ax, stage in zip(axes, ("warmup", "last_100000"), strict=True):
        for i, name in enumerate(NAMES):
            holds = exploration[name][stage]["jump_hold_ticks"]
            bands = [holds.get(str(n), 0) for n in range(1, 11)]
            total = sum(holds.values())
            ax.plot(
                [*range(1, 11), 11],
                np.array([*bands, total - sum(bands)]) / total * 100,
                label=name,
                color=COLORS[i % 2],
                linestyle=("-", "--", ":")[i // 2],
            )
        ax.set(
            xlabel="Consecutive held ticks (11 includes longer holds)",
            ylabel="Percent",
            title="Warm-up" if stage == "warmup" else "Last 100k transitions",
        )
    axes[-1].legend(fontsize=8)
    save(fig, output / "jump-holds.png")

    fig, axes = figure(
        "Obstacle outcomes in eight development episodes · selected models", panels=3
    )
    for ax, kind in zip(axes, ("cactusSmall", "cactusLarge", "pterodactyl"), strict=True):
        bottom = np.zeros(len(NAMES))
        selected = [
            greedy[name][str(runs[name]["decision"]["selected_step"])]["encounters"]["outcomes"][
                kind
            ]
            for name in NAMES
        ]
        for outcome, label, color in (
            ("passed", "Passed", "#27786a"),
            ("estimated_collision", "Estimated collision", "#c05329"),
            ("approach", "Unresolved", "#a6afb9"),
        ):
            counts = np.asarray([r[outcome] for r in selected])
            denom = np.asarray([sum(r.values()) for r in selected])
            fractions = np.divide(counts * 100, denom, out=np.zeros(len(counts)), where=denom > 0)
            ax.bar(NAMES, fractions, bottom=bottom, color=color, label=label)
            bottom += fractions
        ax.set_xticks(
            range(len(NAMES)),
            [f"{name}\n(n={sum(row.values())})" for name, row in zip(NAMES, selected, strict=True)],
            rotation=45,
            ha="right",
        )
        ax.set(ylim=(0, 102), ylabel="Percent of encounters", title=kind)
    axes[-1].legend(fontsize=8, loc="lower right")
    save(fig, output / "obstacles.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3"))
    parser.add_argument("--phase2", type=Path, default=Path("outputs/phase2"))
    parser.add_argument("--results", type=Path, default=Path("docs/results/phase3"))
    parser.add_argument("--out", type=Path, default=Path("docs/images/phase3"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = load(args.results / "metrics.json")["runs"]
    curves(args.phase2, args.root, args.out, runs)
    model_comparison(args.out, runs)
    q_figures(args.root, args.out, runs)
    distributions(
        args.out,
        load(args.results / "buffers.json"),
        load(args.results / "exploration.json"),
        load(args.results / "greedy.json"),
        runs,
    )


if __name__ == "__main__":
    main()

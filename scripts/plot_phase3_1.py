"""Write Phase 3.1 figures from immutable training and evaluation artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from plot_phase2 import events, smooth
from plot_phase3 import figure, save

from chrome_dino.exploration_seeds import GROUPS, LETTERS

COLORS = ("#3e617d", "#c05329", "#187763")
NAMES = tuple(f"{group}-{letter}" for letter in LETTERS for group in GROUPS)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings(ax, ylabel, xlabel=None):
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def curves(root, result, dest):
    for kind, title in (
        ("training", "Scores during training · 50-episode rolling mean"),
        ("development", "Greedy scores on eight development seeds"),
        ("throughput", "Cumulative training throughput"),
    ):
        fig, axes = figure(title, panels=3, share_y=True)
        for letter, ax in zip(LETTERS, axes, strict=True):
            for group, color in zip(GROUPS, COLORS, strict=True):
                name = f"{group}-{letter}"
                if kind == "development":
                    rows = result["runs"][name]["splits"]["development8"]
                    x = [r["step"] / 1e6 for r in rows]
                    ax.plot(
                        x,
                        [r["summary"]["median"] for r in rows],
                        "o-",
                        color=color,
                        ms=3,
                        label=name,
                    )
                    ax.fill_between(
                        x,
                        [r["summary"]["q1"] for r in rows],
                        [r["summary"]["q3"] for r in rows],
                        color=color,
                        alpha=0.12,
                    )
                else:
                    raw = events(root / name)
                    if kind == "training":
                        rows = [r for r in raw if r["kind"] == "episode"]
                        x, y = (
                            np.array([r["step"] / 1e6 for r in rows]),
                            np.array([r["score"] for r in rows]),
                        )
                        ax.plot(x, y, alpha=0.18, lw=0.5, color=color)
                        ax.plot(*smooth(x, y), color=color, label=name)
                    else:
                        rows = [r for r in raw if r["kind"] == "progress" and r["seconds"]]
                        ax.plot(
                            [r["step"] / 1e6 for r in rows],
                            [r["step"] / r["seconds"] for r in rows],
                            label=name,
                            color=color,
                        )
            settings(
                ax,
                "Steps per second" if kind == "throughput" else "Score",
                "Transitions (millions)",
            )
            ax.legend(fontsize=8)
        save(fig, dest / f"{kind}.png")


def score_figures(result, phase1, dest):
    for key, title in (
        ("retention", "Final validation score retained"),
        ("drawdown", "Maximum drawdown in development median"),
    ):
        fig, (ax,) = figure(title)
        for i, group in enumerate(GROUPS):
            letters = "ABCDEF" if i < 2 else LETTERS
            values = [
                (result["historical"] if k in "ABC" else result["runs"])[f"{group}-{k}"][
                    "stability"
                ][key]
                for k in letters
            ]
            x = ["ABCDEF".index(k) + (i - 1) * 0.23 for k in letters]
            ax.bar(x, np.array(values) * 100, width=0.23, label=group, color=COLORS[i])
        ax.set_xticks(range(6), list("ABCDEF"))
        settings(ax, "Percent", "Paired training seed")
        ax.legend()
        save(fig, dest / f"{key}.png")

    for include_prior in (False, True):
        if include_prior:
            fig, (ax,) = figure(
                "Baseline and final models · validation score (symmetrical log scale)", height=5
            )
            names = [*phase1, *NAMES]
            ax.set_xscale("symlog", linthresh=100)
        else:
            fig, (ax,) = figure(
                "Frozen selected and final models · 64 validation seeds", height=4.6
            )
            names = list(NAMES)
        for index, name in enumerate(names):
            if name in phase1:
                rows = [("baseline", phase1[name], "#657680")]
            else:
                run = result["runs"][name]
                stages = ("end_step",) if include_prior else ("selected_step", "end_step")
                rows = [
                    (
                        key,
                        next(
                            r["summary"]
                            for r in run["splits"]["validation64"]
                            if r["step"] == run["decision"][key]
                        ),
                        COLORS[("selected_step", "end_step").index(key)],
                    )
                    for key in stages
                ]
            for key, data, color in rows:
                y = index if len(rows) == 1 else index + (0.15 if key == "end_step" else -0.15)
                marker = "o" if key != "selected_step" else "D"
                ax.plot(data["median"], y, marker, color=color, ms=4)
                ax.hlines(y, data["q1"], data["q3"], color=color, linewidth=1.5)
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlabel(
            "Median and interquartile range"
            if include_prior
            else "Median and IQR (diamond: selected; circle: final)"
        )
        save(fig, dest / ("baselines.png" if include_prior else "validation.png"))

    fig, axes = figure("Additional reproducibility comparison · original and new seeds", panels=2)
    for ax, stage in zip(
        axes, ("selected_validation_median", "final_validation_median"), strict=True
    ):
        for letter in "ABCDEF":
            source = result["historical"] if letter in "ABC" else result["runs"]
            points = [source[f"{group}-{letter}"]["stability"][stage] for group in GROUPS[:2]]
            ax.plot([0, 1], points, "o-", label=letter, alpha=0.8)
        ax.set_xticks([0, 1], list(GROUPS[:2]))
        ax.set(
            title="Selected" if stage.startswith("selected") else "Final",
            ylabel="Validation median",
        )
    axes[-1].legend(title="Training seed", ncols=2, fontsize=8)
    save(fig, dest / "six-pairs.png")

    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("DQN and Double DQN · eight-seed development curves")
    fig.patch.set_facecolor("#f8fafc")
    for ax, letter in zip(axes.flat, "ABCDEF", strict=True):
        source = result["historical"] if letter in "ABC" else result["runs"]
        for group, color in zip(GROUPS[:2], COLORS[:2], strict=True):
            rows = source[f"{group}-{letter}"]["splits"]["development8"]
            ax.plot(
                [row["step"] / 1e6 for row in rows],
                [row["summary"]["median"] for row in rows],
                "o-",
                color=color,
                ms=2.5,
                label=group,
            )
        ax.set_title(f"Seed {letter}")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("Transitions (millions)")
    fig.supylabel("Median score")
    save(fig, dest / "six-development-curves.png")


def warmup_and_exploration(warm, explore, dest):
    fig, axes = figure("First 10,000 transitions · completed episodes", panels=3, share_y=True)
    for first, ax in enumerate(axes, 1):
        vals = np.array([warm[name]["pass_rates"][first - 1] or 0 for name in NAMES]) * 100
        ax.bar(NAMES, vals, color=list(COLORS) * 3)
        ax.set(title=f"Obstacle {first}", ylabel="Episodes (%)")
        ax.tick_params(axis="x", rotation=65, labelsize=7)
    save(fig, dest / "warmup-passes.png")

    fig, axes = figure(
        "Actual exploration tick share · per training interval", panels=3, share_y=True
    )
    for letter, ax in zip(LETTERS, axes, strict=True):
        for group, color in zip(GROUPS, COLORS, strict=True):
            name = f"{group}-{letter}"
            windows = explore[name]["windows"]
            x = [r["step"] / 1e6 for r in windows]
            ax.plot(
                x,
                [r["exploration_fraction"] for r in windows],
                "o-",
                ms=2.5,
                label=name,
                color=color,
            )
            if group == "DQN":
                ax.plot(
                    x,
                    [r["epsilon"] for r in windows],
                    color="#323e48",
                    linewidth=0.9,
                    ls="--",
                    label="Target",
                )
        ax.set(xlabel="Transitions (millions)", ylabel="Exploration tick share")
        ax.legend(fontsize=7)
    save(fig, dest / "exploration.png")

    fig, axes = figure(
        "Exploratory action block lengths · all training ticks", panels=3, share_y=True
    )
    for letter, ax in zip(LETTERS, axes, strict=True):
        row = explore[f"HDDQN-{letter}"]["whole"]
        for key, color in zip(("drawn", "realized"), COLORS, strict=False):
            counts = row[key]
            ax.plot(
                range(1, 13),
                [100 * counts.get(str(i), 0) / sum(counts.values()) for i in range(1, 13)],
                "o-",
                ms=2.5,
                label=key.capitalize(),
                color=color,
            )
        ax.set(
            title=f"HDDQN-{letter}", xlabel="Block duration in ticks", ylabel="Percent of blocks"
        )
        ax.legend(fontsize=8)
    save(fig, dest / "hold-lengths.png")


def attainment_and_flying(runs, buffers, greedy, dest):
    fig, axset = figure("First saved checkpoint meeting a development threshold")
    ax = axset[0]
    keys = ("100", "200", "500", "1000")
    for i, name in enumerate(NAMES):
        row = runs[name]["attainment_steps"]
        for j, key in enumerate(keys):
            n = row[key]
            x = n / 1e6 if n is not None else 1.08
            ax.plot(
                x,
                i + (j - 1.5) * 0.16,
                ("o", "s", "^", "D")[j],
                ms=4,
                label=key if i == 0 else None,
                color=COLORS[i % 3],
            )
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.08], ["0", "0.25", "0.5", "0.75", "1", "Unreached"])
    ax.invert_yaxis()
    ax.set_xlabel("Transitions (millions)")
    ax.legend(title="Median threshold", ncols=4)
    save(fig, dest / "attainment.png")

    fig, axes = figure("Flight-speed transitions in replay buffers", panels=3, share_y=True)
    for letter, ax in zip(LETTERS, axes, strict=True):
        for group, color in zip(GROUPS, COLORS, strict=True):
            name = f"{group}-{letter}"
            points = sorted(map(int, buffers[name]))
            ax.plot(
                np.array(points) / 1e6,
                [100 * buffers[name][str(p)]["replay"]["bird_speed_fraction"] for p in points],
                "o-",
                ms=3,
                label=name,
                color=color,
            )
        ax.set(xlabel="Transitions (millions)", ylabel="Percent of replay")
        ax.legend(fontsize=8)
    save(fig, dest / "fast-buffer.png")

    fig, axes = figure(
        "Bird encounter outcomes in eight development episodes", panels=2, share_y=True
    )
    for ax, stage in zip(axes, ("selected_step", "end_step"), strict=True):
        counts = [
            greedy[name][str(runs[name]["decision"][stage])]["encounters"]["outcomes"][
                "pterodactyl"
            ]
            for name in NAMES
        ]
        totals = np.array([sum(c.values()) for c in counts])
        passed = np.array([c["passed"] for c in counts])
        ax.bar(
            NAMES,
            np.divide(passed * 100, totals, out=np.zeros(len(totals)), where=totals > 0),
            color=list(COLORS) * 3,
        )
        ax.set_xticks(
            range(len(NAMES)),
            [f"{name}\n(n={n})" for name, n in zip(NAMES, totals, strict=True)],
            rotation=55,
            ha="right",
            fontsize=7,
        )
        ax.set(
            title="Selected" if stage.startswith("selected") else "Final",
            ylabel="Passed per encounter (%)",
            ylim=(0, 104),
        )
    save(fig, dest / "bird-passes.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3-1"))
    parser.add_argument("--results", type=Path, default=Path("docs/results/phase3-1"))
    parser.add_argument("--out", type=Path, default=Path("docs/images/phase3-1"))
    args = parser.parse_args()
    result = load(args.results / "metrics.json")
    args.out.mkdir(parents=True, exist_ok=True)
    curves(args.root, result, args.out)
    score_figures(result, load(Path("docs/results/phase1/validation.json"))["agents"], args.out)
    warmup_and_exploration(
        load(args.results / "warmup.json"), load(args.results / "exploration.json"), args.out
    )
    attainment_and_flying(
        result["runs"],
        load(args.results / "buffers.json"),
        load(args.results / "greedy.json"),
        args.out,
    )


if __name__ == "__main__":
    main()

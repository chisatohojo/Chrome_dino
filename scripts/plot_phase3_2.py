"""Compare the frozen gamma runs with the corresponding Phase 3.1 controls."""

import argparse
from pathlib import Path

import numpy as np
from phase3_eval import load
from plot_phase2 import events, smooth
from plot_phase3 import figure, save

from chrome_dino.discount_experiment import PAIRS

COLORS = ("#42627d", "#9a431e")


def curves(root, control, out, runs, pairs=PAIRS):
    for title, kind, ylabel in (
        ("Greedy score on eight fixed development seeds", "development", "Median score"),
        ("Huber loss on sampled training batches", "loss", "Loss"),
        ("Pre-clipping gradient norm on sampled updates", "grad_norm", "L2 norm"),
        ("Cumulative training throughput", "speed", "Transitions/s"),
    ):
        fig, axes = figure(title, panels=3, share_y=True)
        for ax, pair in zip(axes, pairs, strict=True):
            for name, color, source in zip(pair, COLORS, (control, root), strict=True):
                if kind == "development":
                    points = runs[name]["splits"]["development8"]
                    x = np.array([r["step"] for r in points]) / 1e6
                    ax.plot(
                        x,
                        [r["summary"]["median"] for r in points],
                        "o-",
                        label=name,
                        color=color,
                        ms=3,
                    )
                    ax.fill_between(
                        x,
                        [r["summary"]["q1"] for r in points],
                        [r["summary"]["q3"] for r in points],
                        color=color,
                        alpha=0.18,
                    )
                else:
                    raw = events(source / name)
                    if kind == "speed":
                        points = [r for r in raw if r["kind"] == "progress" and r["seconds"]]
                        ax.plot(
                            [r["step"] / 1e6 for r in points],
                            [r["step"] / r["seconds"] for r in points],
                            color=color,
                            label=name,
                        )
                    else:
                        points = [r for r in raw if r["kind"] == "update"]
                        x, y = (
                            np.array([r["step"] for r in points]) / 1e6,
                            np.array([r[kind] for r in points]),
                        )
                        ax.plot(x, y, color=color, alpha=0.18, lw=0.5)
                        ax.plot(*smooth(x, y), label=name, color=color)
            ax.set(xlabel="Transitions (millions)", ylabel=ylabel)
            ax.legend(fontsize=8)
        save(fig, out / f"{kind}.png")


def selected_or_final(run, stage):
    step = run["decision"][stage]
    return next(d["summary"] for d in run["splits"]["validation64"] if d["step"] == step)


def validation(out, runs, reference, pairs=PAIRS, legend=("γ 0.99", "γ 0.995")):
    labels = [name for pair in pairs for name in pair]
    fig, (ax,) = figure("Validation score of selected and final checkpoints")
    for i, name in enumerate(labels):
        for j, stage in enumerate(("selected_step", "end_step")):
            row = selected_or_final(runs[name], stage)
            y = i + (j - 0.5) * 0.28
            ax.plot(
                row["median"],
                y,
                "D" if j == 0 else "o",
                color=COLORS[j],
                ms=4,
                label=("Selected", "Final")[j] if i == 0 else None,
            )
            ax.hlines(y, row["q1"], row["q3"], color=COLORS[j])
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Median and interquartile range")
    ax.invert_yaxis()
    ax.legend()
    save(fig, out / "validation.png")

    fig, axes = figure("Stability on matched training seeds", panels=3)
    for ax, field, title in zip(
        axes,
        ("retention", "drawdown", "auc_mean_score"),
        ("Final score retention", "Maximum drawdown", "Normalized AUC"),
        strict=True,
    ):
        scale = 1 if field.startswith("auc") else 100
        for group, color in enumerate(COLORS):
            ax.bar(
                np.arange(3) + 0.35 * group,
                [runs[pair[group]]["stability"][field] * scale for pair in pairs],
                width=0.35,
                color=color,
                label=legend[group],
            )
        ax.set_xticks(np.arange(3) + 0.175, list("DEF"))
        ax.set(title=title, ylabel="Score" if scale == 1 else "Percent")
    axes[-1].legend(fontsize=8)
    save(fig, out / "stability.png")

    fig, (ax,) = figure("Historical baselines and frozen neural checkpoints", height=8)
    agents = load(Path("docs/results/phase1/validation.json"))["agents"]
    historical = {**reference, **runs}
    rows = [(name, row["median"], row["median"], "#66737d") for name, row in agents.items()]
    rows += [
        (
            name,
            row["stability"]["selected_validation_median"],
            row["stability"]["final_validation_median"],
            COLORS[1 if name in {pair[1] for pair in pairs} else 0],
        )
        for name, row in sorted(historical.items())
    ]
    for y, (_, selected, final, color) in enumerate(rows):
        ax.hlines(y, min(selected, final), max(selected, final), color=color, alpha=0.55)
        ax.plot(selected, y, "D", color=color, ms=4)
        ax.plot(final, y, "o", color=color, ms=4, markerfacecolor="white")
    ax.set_yticks(range(len(rows)), [row[0] for row in rows])
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlabel("Validation median (diamond: selected; open circle: final)")
    save(fig, out / "baselines.png")


def q_diagnostics(root, out, runs, returns, pairs=PAIRS, legend=("γ 0.99", "γ 0.995")):
    for kind, title in (
        ("q", "Online Q values"),
        ("bellman", "Bellman targets"),
        ("td_error", "TD error (Q minus target)"),
    ):
        fig, axes = figure(f"{title} on shared replay transitions", panels=3)
        for ax, pair in zip(axes, pairs, strict=True):
            rows = []
            for name in pair:
                with np.load(root / "bellman" / f"{name}.npz") as file:
                    rows.append(file[kind])
            bins = np.histogram_bin_edges(np.concatenate(rows), bins=48)
            for name, color, values in zip(pair, COLORS, rows, strict=True):
                ax.hist(values, bins=bins, density=True, histtype="step", color=color, label=name)
            ax.set(xlabel="Value", ylabel="Density")
            ax.legend(fontsize=8)
        save(fig, out / f"{kind}.png")

    fig, axes = figure("Final Q estimates and realized returns on completed trajectories", panels=3)
    for ax, pair in zip(axes, pairs, strict=True):
        limits = []
        for name, color in zip(pair, COLORS, strict=True):
            with np.load(root / "diagnostics" / name / "1000000.npz") as source:
                raw = source["rows"]
            if len(raw):
                scale = returns[name]["1000000"]["error_with_scale"]["overall"][
                    "mean_absolute_return"
                ]
                if scale:
                    ax.scatter(
                        raw[::10, 1] / scale,
                        raw[::10, 0] / scale,
                        s=5,
                        alpha=0.2,
                        label=name,
                        color=color,
                    )
                    limits.extend([raw[:, :2].min() / scale, raw[:, :2].max() / scale])
        if limits:
            ax.plot(
                [min(limits), max(limits)], [min(limits), max(limits)], "--", color="#384452", lw=1
            )
            ax.legend(fontsize=8)
        ax.set(xlabel="Return / mean absolute return", ylabel="Q / mean absolute return")
    save(fig, out / "q-return.png")

    fig, axes = figure("Normalized mean absolute Q error", panels=2, share_y=True)
    for ax, stage in zip(axes, ("selected_step", "end_step"), strict=True):
        for group, color in enumerate(COLORS):
            names = [pair[group] for pair in pairs]
            standard = [
                returns[n][str(runs[n]["decision"][stage])]["error_with_scale"]["overall"]
                .get("normalized", {})
                .get("mae")
                for n in names
            ]
            ax.bar(
                np.arange(3) + 0.35 * group,
                [value if value is not None else np.nan for value in standard],
                width=0.35,
                color=color,
                label=legend[group],
            )
        ax.set_xticks(np.arange(3) + 0.175, list("DEF"))
        ax.set(
            title="Selected" if stage.startswith("selected") else "Final",
            ylabel="MAE / mean absolute return",
        )
    axes[-1].legend(fontsize=8)
    save(fig, out / "normalized-error.png")


def obstacles(out, runs, buffers, returns, pairs=PAIRS):
    fig, axes = figure("High-speed transitions in the replay buffer", panels=3, share_y=True)
    for ax, pair in zip(axes, pairs, strict=True):
        for name, color in zip(pair, COLORS, strict=True):
            points = sorted(map(int, buffers[name]))
            ax.plot(
                np.array(points) / 1e6,
                [
                    100 * buffers[name][str(step)]["replay"]["bird_speed_fraction"]
                    for step in points
                ],
                "o-",
                ms=3,
                label=name,
                color=color,
            )
        ax.set(xlabel="Transitions (millions)", ylabel="Percent at speed ≥ 8.5")
        ax.legend(fontsize=8)
    save(fig, out / "fast-buffer.png")

    fig, axes = figure("Pterodactyl passing on eight diagnostic seeds", panels=2, share_y=True)
    for ax, stage in zip(axes, ("selected_step", "end_step"), strict=True):
        names = [name for pair in pairs for name in pair]
        results = [
            returns[name][str(runs[name]["decision"][stage])]["encounters"]["outcomes"][
                "pterodactyl"
            ]
            for name in names
        ]
        total = np.array([sum(row.values()) for row in results])
        passed = np.array([row["passed"] for row in results])
        ax.bar(
            names,
            np.divide(100 * passed, total, out=np.zeros(len(total)), where=total > 0),
            color=list(COLORS) * 3,
        )
        ax.set_xticks(
            range(len(names)),
            [f"{name}\n({n} encountered)" for name, n in zip(names, total, strict=True)],
            rotation=35,
            ha="right",
            fontsize=8,
        )
        ax.set(
            title="Selected" if stage.startswith("selected") else "Final",
            ylabel="Passes per encounter (%)",
            ylim=(0, 105),
        )
    save(fig, out / "flying.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3-2"))
    parser.add_argument("--control", type=Path, default=Path("outputs/phase3-1"))
    parser.add_argument("--results", type=Path, default=Path("docs/results/phase3-2"))
    parser.add_argument("--out", type=Path, default=Path("docs/images/phase3-2"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = load(args.results / "metrics.json")["runs"]
    returns = load(args.results / "returns.json")
    historical = (
        load(Path("docs/results/phase3/metrics.json"))["runs"]
        | load(Path("docs/results/phase3-1/metrics.json"))["runs"]
    )
    curves(args.root, args.control, args.out, runs)
    validation(args.out, runs, historical)
    q_diagnostics(args.root, args.out, runs, returns)
    obstacles(args.out, runs, load(args.results / "buffers.json"), returns)


if __name__ == "__main__":
    main()

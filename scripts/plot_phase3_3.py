"""Plot replay usage alongside the common policy and value diagnostics."""

import argparse
from pathlib import Path

import numpy as np
from phase3_3_train import PAIRS, RUNS
from phase3_eval import load
from plot_phase2 import events, smooth
from plot_phase3 import figure, save
from plot_phase3_2 import curves, obstacles, q_diagnostics, validation

COLORS = ("#42627d", "#b05a2b", "#237960", "#784e9c")


def measured_windows(priority, name):
    return [
        (int(step), data)
        for step, data in sorted(priority[name]["windows"].items(), key=lambda row: int(row[0]))
        if data["sample"]["batches"]
    ]


def speed_usage(out, priority, buffers):
    fig, axes = figure(
        "High-speed experience · occupancy, sampling and correction", panels=3, share_y=True
    )
    for ax, name in zip(axes, RUNS, strict=True):
        windows = measured_windows(priority, name)
        for i, (group, field, label) in enumerate(
            (
                ("population", "fast_occupancy", "Ring occupancy"),
                ("population", "fast_probability", "Probability mass"),
                ("sample", "fast_draw_fraction", "Observed draw share"),
                ("sample", "fast_weighted_fraction", "Importance-weighted share"),
            )
        ):
            ax.plot(
                [v / 1e6 for v, _ in windows],
                [100 * r[group][field] for _, r in windows],
                "o-",
                ms=2.5,
                color=COLORS[i],
                label=label,
            )
        ax.set(title=name, xlabel="Transitions (millions)", ylabel="Speed ≥ 8.5 (%)")
    axes[-1].legend(fontsize=7)
    save(fig, out / "sampling-fast.png")

    for kind, labels in (
        ("speed", ("6–7", "7–8.5", "8.5–10", "10–13", "13+")),
        ("age", ("0–1k", "1k–10k", "10k–50k", "50k–100k", "100k–200k")),
    ):
        fig, axes = figure(
            "Final replay and last-interval draws by " + kind, panels=3, share_y=True
        )
        for ax, name in zip(axes, RUNS, strict=True):
            population = buffers[name]["1000000"]["replay"]
            observed = priority[name]["windows"]["1000000"]["sample"]
            if kind == "speed":
                values = [
                    population["speed"]["counts"],
                    observed["speed"]["counts"],
                    observed["weighted_speed"],
                ]
                sources = ("Ring occupancy", "Observed draws", "Weighted draws")
            else:
                values = [
                    population["age_transitions"]["counts"],
                    observed["age_histogram"]["counts"],
                ]
                sources = ("Ring occupancy", "Observed draws")
            for i, (raw, label) in enumerate(zip(values, sources, strict=True)):
                shares = np.asarray(raw) / sum(raw) * 100
                ax.bar(
                    np.arange(len(labels)) + i * 0.23,
                    shares,
                    width=0.23,
                    color=COLORS[i],
                    label=label,
                )
            ax.set_xticks(np.arange(len(labels)) + 0.23, labels, fontsize=8)
            ax.set(title=name, ylabel="Percent")
        axes[-1].legend(fontsize=7)
        save(fig, out / f"sampling-{kind}.png")


def priority_curves(out, priority):
    fig, axes = figure("Priority quantiles and replay probability concentration", panels=3)
    for i, name in enumerate(RUNS):
        pairs = sorted((int(n), d["population"]) for n, d in priority[name]["windows"].items())
        x = np.asarray([n for n, _ in pairs]) / 1e6
        values = np.array([d["priority_quantiles"] for _, d in pairs])
        axes[0].plot(x, values[:, 3], color=COLORS[i], label=name)
        axes[0].fill_between(x, values[:, 2], values[:, 4], color=COLORS[i], alpha=0.14)
        for ax, key, title in (
            (axes[1], "top_1pct_mass", "Top 1%"),
            (axes[2], "top_10pct_mass", "Top 10%"),
        ):
            ax.plot(x, [100 * d[key] for _, d in pairs], color=COLORS[i], label=name)
            ax.set(title=title, ylabel="Probability mass (%)")
    axes[0].set(title="Median and 10th–90th percentile", ylabel="Raw priority", yscale="log")
    for ax in axes:
        ax.set_xlabel("Transitions (millions)")
    axes[-1].legend(fontsize=8)
    save(fig, out / "priorities.png")

    fig, axes = figure("Importance weights, effective sample size, and beta", panels=3)
    for i, name in enumerate(RUNS):
        data = measured_windows(priority, name)
        x = [n / 1e6 for n, _ in data]
        for ax, field, title in (
            (axes[0], "weight", "Mean normalized weight"),
            (axes[1], "ess", "Mean effective sample size"),
        ):
            ax.plot(x, [d["sample"][field]["mean"] for _, d in data], color=COLORS[i], label=name)
            ax.set_title(title)
        axes[2].plot(
            x, [d["sample"]["beta_range"][1] for _, d in data], color=COLORS[i], label=name
        )
        axes[2].set_title("Beta at end of interval")
    axes[1].axhline(64, color="#687585", ls="--", lw=1)
    for ax in axes:
        ax.set_xlabel("Transitions (millions)")
    axes[-1].legend(fontsize=8)
    save(fig, out / "importance-ess.png")


def weighted_loss(root, out):
    fig, axes = figure("PER batches · weighted and unweighted Huber loss", panels=3, share_y=True)
    for name, ax in zip(RUNS, axes, strict=True):
        rows = [r for r in events(root / name) if r["kind"] == "update"]
        x = np.array([r["step"] for r in rows]) / 1e6
        for idx, (key, title) in enumerate(
            (("loss", "Weighted"), ("unweighted_loss", "Unweighted"))
        ):
            values = np.array([r[key] for r in rows])
            ax.plot(x, values, color=COLORS[idx], alpha=0.2, lw=0.5)
            ax.plot(*smooth(x, values), color=COLORS[idx], label=title)
        ax.set(title=name, xlabel="Transitions (millions)", ylabel="Huber loss")
        ax.legend(fontsize=8)
    save(fig, out / "weighted-loss.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3-3"))
    parser.add_argument("--control", type=Path, default=Path("outputs/phase3-1"))
    parser.add_argument("--results", type=Path, default=Path("docs/results/phase3-3"))
    parser.add_argument("--out", type=Path, default=Path("docs/images/phase3-3"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = load(args.results / "metrics.json")
    runs = result["runs"]
    history = {
        name: {"stability": data}
        for phase, group in result["historical"].items()
        if phase != "phase1"
        for name, data in group.items()
    }
    returns = load(args.results / "returns.json")
    buffers = load(args.results / "buffers.json")
    priority = load(args.results / "priority.json")
    legend = "Uniform replay", "PER"
    curves(args.root, args.control, args.out, runs, PAIRS)
    validation(args.out, runs, history, PAIRS, legend)
    q_diagnostics(args.root, args.out, runs, returns, PAIRS, legend)
    obstacles(args.out, runs, buffers, returns, PAIRS)
    speed_usage(args.out, priority, buffers)
    priority_curves(args.out, priority)
    weighted_loss(args.root, args.out)


if __name__ == "__main__":
    main()

"""Publish Phase 2 learning figures and regenerate checkpoint checksums."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import pyplot as plt

from chrome_dino.dqn_evaluation import MAIN
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json

matplotlib.use("Agg")
COLORS = ("#007b96", "#bd5e28", "#62459a")
WINDOW = 50


def events(run):
    # A resume supersedes the unfinished tail of its predecessor, while raw files stay immutable.
    merged = []
    for file in sorted(run.glob("events-*.jsonl"), key=lambda p: int(p.stem.split("-")[-1])):
        start = int(file.stem.split("-")[1])
        merged = [row for row in merged if row["step"] <= start]
        lines = file.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, 1):
            try:
                merged.append(json.loads(line))
            except json.JSONDecodeError:
                if number != len(lines):
                    raise
    return merged


def setup(title, ylabel, xlabel="Collected transitions (millions)"):
    fig, ax = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
    fig.set_facecolor("#f7f9fc")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.21)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def write(fig, ax, out, name, *, legend=True):
    if legend:
        ax.legend()
    fig.savefig(out / f"{name}.png", dpi=135)
    plt.close(fig)


def smooth(steps, values, size=WINDOW):
    if len(values) < size:
        return steps, values
    return steps[size - 1 :], np.convolve(values, np.ones(size) / size, mode="valid")


def raw_curve(out, inputs, key, label, name):
    fig, ax = setup(label, key.replace("_", " ").title())
    for model, color, rows in zip(MAIN, COLORS, inputs, strict=True):
        if not rows:
            continue
        x = np.asarray([row["step"] / 1e6 for row in rows])
        y = np.asarray([row[key] for row in rows])
        ax.plot(x, y, color=color, linewidth=0.5, alpha=0.2)
        ax.plot(*smooth(x, y), label=model, color=color)
    write(fig, ax, out, name)


def figures(root, out, baseline):
    training = [events(root / run) for run in MAIN]
    episodes = [[row for row in rows if row["kind"] == "episode"] for rows in training]
    updates = [[row for row in rows if row["kind"] == "update"] for rows in training]
    raw_curve(
        out,
        episodes,
        "score",
        f"Exploratory score · {WINDOW}-episode rolling mean",
        "training-score",
    )
    raw_curve(
        out,
        episodes,
        "episode_steps",
        f"Episode length · {WINDOW}-episode rolling mean",
        "episode-length",
    )
    raw_curve(out, updates, "loss", f"Huber loss · {WINDOW} logged batches", "loss")

    for name, ylabel in (("epsilon", "Epsilon"), ("speed", "Transitions / second")):
        fig, ax = setup(
            "Exploration schedule" if name == "epsilon" else "Training throughput", ylabel
        )
        for run, color, rows in zip(MAIN, COLORS, training, strict=True):
            points = [r for r in rows if r["kind"] == "progress"]
            values = [
                r["epsilon"] if name == "epsilon" else r["step"] / r["seconds"] for r in points
            ]
            steps = [r["step"] / 1e6 for r in points]
            if name == "epsilon" and points:
                manifest = json.loads((root / run / "manifest.json").read_text())
                steps.insert(0, 0)
                values.insert(0, manifest["dqn"]["epsilon_initial"])
            ax.plot(steps, values, "o-", ms=3, label=run, color=color)
        write(fig, ax, out, name)

    fig, ax = setup("Q values · solid: mean, dashed: batch maximum", "Q value")
    for run, color, rows in zip(MAIN, COLORS, updates, strict=True):
        x = [r["step"] / 1e6 for r in rows]
        ax.plot(x, [r["q_mean"] for r in rows], color=color, label=f"{run} mean")
        ax.plot(x, [r["q_max"] for r in rows], color=color, alpha=0.45, linestyle="--")
    write(fig, ax, out, "q-mean-and-max")
    fig, ax = setup("Sampled distribution of Q values", "Density", "Q value")
    samples = [[q for row in rows for q in row["q_values"]] for rows in updates]
    bins = np.histogram_bin_edges([q for group in samples for q in group], bins=50)
    for run, color, values in zip(MAIN, COLORS, samples, strict=True):
        if values:
            ax.hist(values, bins=bins, density=True, label=run, histtype="step", color=color)
    write(fig, ax, out, "q-distribution")

    development, validation, output_data = [], [], {}
    for run, rows in zip(MAIN, training, strict=True):
        directory = root / "evaluation" / run
        small = [json.loads(p.read_text()) for p in sorted(directory.glob("development8-*.json"))]
        large = [json.loads(p.read_text()) for p in sorted(directory.glob("development32-*.json"))]
        held = [json.loads(p.read_text()) for p in sorted(directory.glob("validation64-*.json"))]
        progress = [r for r in rows if r["kind"] == "progress"]
        development.append(small)
        validation.append(held)
        decision = directory / "selection.json"
        output_data[run] = {
            "progress": progress,
            "development8": _summaries(small),
            "development32": _summaries(large),
            "validation64": _summaries(held),
            "selection": json.loads(decision.read_text()) if decision.exists() else None,
        }
    fig, ax = setup("Greedy score on eight fixed development seeds", "Median score; shaded IQR")
    for run, color, rows in zip(MAIN, COLORS, development, strict=True):
        x = [r["step"] / 1e6 for r in rows]
        ax.plot(x, [r["summary"]["median"] for r in rows], "o-", ms=3, color=color, label=run)
        ax.fill_between(
            x,
            [r["summary"]["q1"] for r in rows],
            [r["summary"]["q3"] for r in rows],
            color=color,
            alpha=0.13,
        )
    write(fig, ax, out, "development")

    fig, ax = setup("Obstacle passing on fixed development seeds", "Share of episodes")
    for run, color, rows in zip(MAIN, COLORS, development, strict=True):
        x = [r["step"] / 1e6 for r in rows]
        ax.plot(x, [r["summary"]["first_pass_rate"] for r in rows], label=run, color=color)
        ax.plot(x, [r["summary"]["second_pass_rate"] for r in rows], linestyle="--", color=color)
    ax.set_ylim(0, 1.05)
    ax.set_title("Obstacle passing · solid: first, dashed: second")
    write(fig, ax, out, "passes")

    fig, ax = setup("Greedy action mix at 1 million", "Share of steps", None)
    names, ratios = [], []
    for run, group in zip(MAIN, validation, strict=True):
        last = next((r for r in group if r["step"] == 1_000_000), None)
        if last:
            names.append(run)
            ratios.append(last["summary"]["action_ratios"])
    if ratios:
        bottom = np.zeros(len(names))
        for i, action in enumerate(("NOOP", "JUMP", "DUCK")):
            shares = np.asarray(ratios)[:, i]
            ax.bar(names, shares, bottom=bottom, color=COLORS[i], label=action)
            bottom += shares
    write(fig, ax, out, "actions", legend=bool(ratios))

    validation_figure(root, out, baseline, validation)
    for run, end in (("smoke", 20_000), ("pilot", 100_000)):
        small = sorted((root / "evaluation" / run).glob("development8-*.json"))
        rows = events(root / run)
        batches = [row for row in rows if row["kind"] == "update"]
        output_data[run] = {
            "completion": json.loads((root / run / f"complete-{end:07d}.json").read_text()),
            "development8": _summaries(json.loads(path.read_text()) for path in small),
            "logged_loss_max": max((row["loss"] for row in batches), default=None),
            "logged_q_max": max((row["q_max"] for row in batches), default=None),
        }
    return output_data


def validation_figure(root, out, baseline, validation):
    fig, ax = setup("Greedy and baseline scores on 64 validation seeds", None, "Score")
    labels = (
        ("noop", "No-op"),
        ("random", "Random"),
        ("random_hold", "Random hold"),
        ("rule_v1", "Rule v1"),
        ("rule_v2", "Rule v2"),
    )
    phase1 = json.loads(baseline.read_text(encoding="utf-8"))["agents"]
    baseline_rows = [(label, phase1[key], "#617483") for key, label in labels]
    rows = baseline_rows.copy()
    for run, color, group in zip(MAIN, COLORS, validation, strict=True):
        decision = root / "evaluation" / run / "selection.json"
        if not decision.exists():
            continue
        selected = json.loads(decision.read_text())["selected_step"]
        for result in group:
            step = result["step"]
            stage = (
                "selected + final"
                if step == selected == 1_000_000
                else ("selected" if step == selected else "final")
            )
            rows.append((f"{run} {stage}", result["summary"], color))
    for index, (_, summary, color) in enumerate(rows):
        ax.hlines(index, summary["q1"], summary["q3"], color=color, linewidth=2)
        ax.plot(summary["median"], index, "o", color=color, ms=5)
    ax.set_yticks(range(len(rows)), [name for name, _, _ in rows])
    ax.invert_yaxis()
    ax.axhline(len(baseline_rows) - 0.5, color="#617483", linewidth=0.6, alpha=0.5)
    ax.set_xlabel("Score (dot: median, line: interquartile range)")
    write(fig, ax, out, "validation-baselines", legend=False)


def _summaries(rows):
    return [
        {key: value for key, value in row.items() if key not in ("episodes", "seeds")}
        for row in rows
    ]


def exploration_diagnostics(root, names=MAIN):
    output = {}
    for run in names:
        rows = [row for row in events(root / run) if row["kind"] == "episode"]
        output[run] = {}
        for tag, bucket in [
            ("warmup", [r for r in rows if r["step"] <= 10_000]),
            ("last_100000", [r for r in rows if r["step"] > 900_000]),
        ]:
            if not bucket:
                continue
            holds, releases = Counter(), Counter()
            for episode in bucket:
                holds.update({int(k): v for k, v in episode["hold_lengths"].items()})
                releases.update({int(k): v for k, v in episode["release_heights"].items()})
            count = len(bucket)
            ticks = sum(row["episode_steps"] for row in bucket)
            jumps = sum(r["jumps"] for r in bucket)
            dives = sum(r["dives"] for r in bucket)
            explored = sum(r["exploration"] for r in bucket)
            output[run][tag] = {
                "episodes": count,
                "ticks": ticks,
                "pass_rates": [sum(r["passed"] >= k for r in bucket) / count for k in (1, 2, 3)],
                "jump_executions": jumps,
                "jump_hold_ticks": dict(sorted(holds.items())),
                "release_height_buckets": dict(sorted(releases.items())),
                "episodes_with_dive_rate": sum(r["dives"] > 0 for r in bucket) / count,
                "dive_events_per_jump": dives / jumps if jumps else None,
                "bird_band_rate": sum(r["bird"] for r in bucket) / count,
                "maximum_speed_rate": sum(r["max_speed"] for r in bucket) / count,
                "exploratory_action_rate": explored / ticks,
                "greedy_action_rate": (ticks - explored) / ticks,
                "action_ratios": [
                    sum(r["selections"][i] for r in bucket) / ticks for i in range(3)
                ],
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("figures", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--baseline", type=Path, default=Path("docs/results/phase1/validation.json")
    )
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    metrics = figures(args.run, args.figures, args.baseline)
    save_json(args.results / "metrics.json", metrics)
    save_json(args.results / "exploration.json", exploration_diagnostics(args.run))
    portfolio = {}
    for run in ("smoke", "pilot", *MAIN):
        paths = sorted((args.run / run).glob("*/*.pt"))
        portfolio[run] = [
            {
                "file": path.relative_to(args.run).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest_file(path),
            }
            for path in paths
        ]
    save_json(args.results / "checkpoints.json", portfolio)


if __name__ == "__main__":
    main()

"""Draw publication figures from the frozen Phase 6 summaries."""

from collections import Counter
from statistics import mean

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAMILIES = ("DQN", "DDQN", "HDDQN", "G995", "PER", "GA", "NEAT", "CNN")
BASELINES = ("noop", "random", "random_hold", "rule_v1", "rule_v2")
COLORS = dict(
    zip(
        FAMILIES,
        ("#496099", "#20848D", "#247044", "#687A31", "#A15436", "#82623E", "#994677", "#6355B4"),
        strict=True,
    )
)
BUDGET = 1_000_000


def save(fig, path, name):
    fig.savefig(path / f"{name}.png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def group(records, *, budget=BUDGET, role="selected"):
    return {
        family: [
            r
            for r in records
            if r["family"] == family and r["budget"] == budget and r["role"] == role
        ]
        for family in FAMILIES
        if budget == BUDGET or family in ("GA", "NEAT")
    }


def selected_groups(records, *, include_baselines=False):
    result = group(records)
    if include_baselines:
        result.update({k: [r for r in records if r["name"] == k] for k in BASELINES})
    return result


def family_colour(name):
    return COLORS.get(name, "#667281")


def axis_labels(ax, names, *, horizontal=False):
    if horizontal:
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
    else:
        ax.set_xticks(range(len(names)), names, rotation=36, ha="right")


def performance_figures(path, records, models, rows):
    groups = selected_groups(records, include_baselines=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for ax, families, title in (
        (axes[0], FAMILIES, "Learned policies at the 1M comparison budget"),
        (axes[1], BASELINES, "Frozen Phase 1 baselines"),
    ):
        for index, name in enumerate(families):
            lineages = groups[name]
            for item, position in zip(
                lineages,
                np.linspace(-0.18, 0.18, len(lineages)) if len(lineages) > 1 else [0],
                strict=True,
            ):
                stats = models[item["policy"]]
                ax.hlines(
                    index + position,
                    stats["q1"],
                    stats["q3"],
                    color=family_colour(name),
                    alpha=0.45,
                )
                ax.scatter(stats["median"], index + position, c=family_colour(name), s=18, zorder=3)
        axis_labels(ax, families, horizontal=True)
        ax.set(title=title, xlabel="Final 128 courses · median and IQR")
    save(fig, path, "all-methods")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.3), layout="constrained")
    for ax, role in zip(axes, ("selected", "end"), strict=True):
        for index, (family, cases) in enumerate(group(records, role=role).items()):
            x = [models[c["policy"]]["median"] for c in cases]
            ax.hlines(index, min(x), max(x), color=COLORS[family], lw=4, alpha=0.45)
            ax.scatter(x, [index] * len(x), c=COLORS[family], s=16, zorder=3)
            ax.scatter(np.median(x), index, c="#172534", marker="D", s=20, zorder=4)
        axis_labels(ax, FAMILIES, horizontal=True)
        ax.set(title=f"1M budget · {role}", xlabel="Lineage medians on the final holdout")
    save(fig, path, "budget-one")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for ax, role in zip(axes, ("selected", "end"), strict=True):
        for family, cases in group(records, role=role, budget=2_000_000).items():
            baseline = {x["name"]: x for x in group(records, role=role)[family]}
            for case in cases:
                own = baseline[case["name"]]
                ax.plot(
                    [1, 2],
                    [models[x["policy"]]["median"] for x in (own, case)],
                    marker="o",
                    color=COLORS[family],
                    alpha=0.78,
                    label=case["name"],
                )
        ax.set(
            title=f"Evolution · {role}",
            xlabel="Budget (million transitions)",
            xticks=(1, 2),
            ylabel="Final median score",
        )
    axes[-1].legend(ncol=2, fontsize=8)
    save(fig, path, "evolution-budgets")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    for family, cases in groups.items():
        episodes = [episode for c in cases for episode in rows[c["policy"]]]
        for ax, label, divisor in zip(axes, ("score", "steps"), (1, 60), strict=True):
            x = np.sort([row[label] / divisor for row in episodes])
            ax.step(
                x,
                np.arange(1, len(x) + 1) / len(x),
                where="post",
                color=family_colour(family),
                ls="-" if family in FAMILIES else "--",
                lw=1.2,
                label=family,
            )
    axes[0].set(xlabel="Game score", ylabel="Cumulative fraction", title="Final score distribution")
    axes[1].set(xlabel="Seconds", title="Survival distribution (cap at 300 s)")
    axes[1].legend(ncol=2, fontsize=8)
    fig.suptitle("Selected policies · equally weighted lineage traces")
    save(fig, path, "score-survival")


def paired_figure(path, data):
    fig, axes = plt.subplots(1, 2, figsize=(13, 9), layout="constrained", sharey=True)
    for ax, role in zip(axes, ("selected", "end"), strict=True):
        points = [row for row in data if row["role"] == role]
        names = []
        for index, row in enumerate(points):
            left, right = row["family_pair"]
            names.append(f"{right} − {left}  {row['lineage']} ({row['budget'] // BUDGET}M)")
            ax.hlines(index, *row["mean_95"], color=COLORS[right], linewidth=1.6)
            ax.scatter(row["mean"], index, color=COLORS[right], zorder=3, s=18)
        ax.axvline(0, color="#56616C", lw=0.9)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        ax.set(title=role.title(), xlabel="Right minus left score · paired mean and 95% interval")
    axes[0].invert_yaxis()
    save(fig, path, "paired-effects")


def avoidance_figures(path, records, models):
    groups = selected_groups(records)
    panels = {name: [models[c["policy"]] for c in cases] for name, cases in groups.items()}
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for name, cases in panels.items():
        first = cases[0]["streak_rates"]
        levels = sorted(first, key=int)
        ax.plot(
            [int(x) for x in levels],
            [mean(c["streak_rates"][x] for c in cases) for x in levels],
            label=name,
            color=COLORS[name],
            marker=".",
        )
    ax.set(
        xlabel="Consecutive obstacles cleared",
        ylabel="Mean fraction of courses",
        xticks=[1, 2, 3, 5, 10],
        ylim=(-0.03, 1.03),
        title="Obstacle streaks · selected models, 1M budget",
    )
    ax.legend(ncol=4, fontsize=8)
    save(fig, path, "obstacle-streaks")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    kinds = ("cactusSmall", "cactusLarge", "pterodactyl")
    for index, (name, cases) in enumerate(panels.items()):
        for col, kind in enumerate(kinds):
            counts = Counter()
            for c in cases:
                counts.update(
                    {
                        k: c["obstacles"][kind][k]
                        for k in ("passed", "estimated_collisions", "encounters")
                    }
                )
            denominator = counts["passed"] + counts["estimated_collisions"]
            if denominator:
                ratio = counts["passed"] / denominator
                axes[0].scatter(
                    index + 0.20 * (col - 1),
                    ratio,
                    marker=("o", "s", "^")[col],
                    color=COLORS[name],
                    s=30,
                    label=kind if index == 0 else None,
                )
            if col == 2:
                axes[1].bar(index, counts["encounters"], color=COLORS[name])
    for ax in axes:
        axis_labels(ax, panels)
    axes[0].set(title="Resolved obstacle encounters", ylabel="Pass fraction", ylim=(-0.03, 1.03))
    axes[0].legend(fontsize=8)
    axes[1].set(title="Pterodactyl exposure", ylabel="Encounters across lineages and courses")
    save(fig, path, "obstacle-types")

    altitudes = sorted(
        {
            int(altitude)
            for cases in panels.values()
            for c in cases
            for altitude in c["bird_altitudes"]
        }
    )
    if altitudes:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
        for name, cases in panels.items():
            exposures, rates = [], []
            for altitude in altitudes:
                groups = [c["bird_altitudes"].get(str(altitude), {}) for c in cases]
                passed = sum(g.get("passed", 0) for g in groups)
                resolved = passed + sum(g.get("estimated_collisions", 0) for g in groups)
                exposures.append(sum(g.get("encounters", 0) for g in groups))
                rates.append(passed / resolved if resolved else np.nan)
            axes[0].plot(altitudes, rates, marker="o", label=name, color=COLORS[name])
            axes[1].plot(altitudes, exposures, marker="o", label=name, color=COLORS[name])
        axes[0].set(title="Resolved pterodactyl passes", ylabel="Pass fraction", ylim=(-0.03, 1.03))
        axes[1].set(title="Pterodactyl exposure by altitude", ylabel="Encounters")
        axes[1].legend(ncol=2, fontsize=8)
        for ax in axes:
            ax.set(xlabel="Native obstacle altitude (px)", xticks=altitudes)
        save(fig, path, "bird-altitudes")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    bands = list(panels[FAMILIES[0]][0]["speed_bands"])
    choices = np.full((len(FAMILIES), len(bands)), np.nan)
    for i, (name, cases) in enumerate(panels.items()):
        for j, band in enumerate(bands):
            p = sum(row["speed_bands"][band]["passed"] for row in cases)
            e = sum(row["speed_bands"][band]["estimated_collisions"] for row in cases)
            if p + e:
                choices[i, j] = p / (p + e)
            axes[0].text(
                j,
                i,
                f"{p}/{p + e}" if p + e else "n/a",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if choices[i, j] > 0.72 else "#101927",
            )
    heat = axes[0].imshow(
        np.ma.masked_invalid(choices), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto"
    )
    axes[0].set(
        yticks=range(len(FAMILIES)),
        yticklabels=FAMILIES,
        xticks=range(len(bands)),
        xticklabels=bands,
        title="Clearance by speed at encounter",
        xlabel="Pixels per tick · passed / resolved",
    )
    axes[0].grid(False)
    fig.colorbar(heat, ax=axes[0], label="Pass fraction")
    for i, (name, cases) in enumerate(panels.items()):
        axes[1].scatter(i, mean(c["speed_8_5_rate"] for c in cases), color=COLORS[name], marker="o")
        axes[1].scatter(
            i, mean(c["maximum_speed_rate"] for c in cases), color=COLORS[name], marker="s"
        )
    axis_labels(axes[1], panels)
    axes[1].set(
        title="Reached 8.5 (circle) or top speed (square)",
        ylabel="Mean fraction of courses",
        ylim=(-0.03, 1.03),
    )
    save(fig, path, "speed")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for i, (name, cases) in enumerate(panels.items()):
        axes[0].bar(i, mean(c["night_reach_rate"] for c in cases), color=COLORS[name])
        for j, period in enumerate(("day", "night")):
            seconds = sum(c["light"][period]["seconds"] for c in cases)
            collisions = sum(c["light"][period]["collisions"] for c in cases)
            if seconds:
                axes[1].bar(
                    i + (j - 0.5) * 0.32,
                    collisions / seconds * 60,
                    width=0.3,
                    color=("#258392", "#6953AA")[j],
                    label=period.title() if i == 0 else None,
                )
            elif j == 1:
                axes[1].annotate("n/a", (i + 0.15, 0), fontsize=7, ha="center", rotation=90)
        axes[2].bar(i, sum(c["light"]["night"]["seconds"] for c in cases), color=COLORS[name])
    for ax in axes:
        axis_labels(ax, panels)
    axes[0].set(title="Reached night", ylabel="Mean fraction of courses", ylim=(0, 1))
    axes[1].set(title="Day vs night", ylabel="Collisions per minute exposed")
    axes[1].legend(fontsize=8)
    axes[2].set(title="Night exposure", ylabel="Cumulative seconds")
    save(fig, path, "day-night")


def research_figures(path, records, models, metrics, curves, evolution):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, count in zip(axes, ("8", "32"), strict=True):
        for name, series in curves.items():
            points = [p for p in series[count] if p["step"] <= BUDGET]
            family = name.split("-")[0]
            ax.plot(
                [p["step"] / BUDGET for p in points],
                [p["median"] for p in points],
                color=COLORS[family],
                alpha=0.55,
                linewidth=1,
                label=family,
            )
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), ncol=2, fontsize=8)
        ax.set(
            xlabel="Million transitions",
            ylabel="Development score median",
            title=f"Public development {count}",
        )
    save(fig, path, "learning")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for index, family in enumerate(FAMILIES):
        cases = [
            r
            for r in metrics["lineages"].values()
            if r["family"] == family and r["budget"] == BUDGET
        ]
        for ax, key in zip(axes, ("drawdown", "retention", "auc_mean_score"), strict=True):
            values = [r[key] for r in cases if r[key] is not None]
            ax.scatter([index] * len(values), values, color=COLORS[family], s=23)
    for ax, title in zip(
        axes,
        (
            "Max development drawdown",
            "Final divided by selected median",
            "Time-normalized development AUC",
        ),
        strict=True,
    ):
        axis_labels(ax, FAMILIES)
        ax.set_title(title)
    save(fig, path, "stability")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.8), layout="constrained")
    for cases in selected_groups(records).values():
        for row in cases:
            lineage = metrics["lineages"][f"{row['name']}/{BUDGET}"]
            values = (
                lineage["budget_timing"]["seconds"] / 60
                if lineage["budget_timing"]["seconds"]
                else None,
                row["structure"]["parameters"],
                row["path_bytes"] / 1024,
                row["cost"]["max_full_checkpoint_bytes"] / 1024**2,
            )
            score = models[row["policy"]]["median"]
            for ax, x in zip(axes.flat, values, strict=True):
                if x:
                    ax.scatter(x, score, color=COLORS[row["family"]], s=25)
    for ax, title in zip(
        axes.flat,
        (
            "Observed training minutes at budget point",
            "Network parameters",
            "Inference file (KiB)",
            "Largest full checkpoint (MiB)",
        ),
        strict=True,
    ):
        ax.set(xlabel=title, ylabel="Final score median", xscale="log")
    save(fig, path, "cost-complexity")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    for ax, (name, data) in zip(axes, metrics["pareto"].items(), strict=True):
        for point in data["points"]:
            ax.scatter(
                point["cost"],
                point["score"],
                color=COLORS[point["family"]],
                marker="D" if point["id"] in data["front"] else "o",
                s=25,
                alpha=0.82,
            )
        edge = sorted(
            (point for point in data["points"] if point["id"] in data["front"]),
            key=lambda p: p["cost"],
        )
        ax.plot(
            [p["cost"] for p in edge], [p["score"] for p in edge], color="#444C54", alpha=0.6, lw=1
        )
        ax.set(
            xscale="log",
            xlabel={
                "seconds": "Recorded training seconds",
                "model_bytes": "Model file bytes",
                "inference_us": "Benchmark µs per action",
            }[name],
            ylabel="Final median score",
            title="Non-dominated points (diamonds)",
        )
    fig.suptitle("Final 128 courses · selected 1M-budget policies")
    save(fig, path, "pareto")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    for name, points in evolution.items():
        family = name.split("-")[0]
        step = [p["step"] / BUDGET for p in points]
        axes[0].plot(
            step,
            [p["action_disagreement"] for p in points],
            color=COLORS[family],
            alpha=0.6,
            label=name,
        )
        if family == "NEAT":
            axes[1].plot(step, [p["species_count"] for p in points], label=name, alpha=0.7)
            axes[2].plot(
                step,
                [p["structure"]["evaluated_connections"] for p in points],
                label=name,
                alpha=0.7,
            )
    for ax, title in zip(
        axes,
        ("Action disagreement", "NEAT species", "NEAT champion active connections"),
        strict=True,
    ):
        ax.set(xlabel="Million transitions", title=title)
    axes[0].legend(fontsize=8, ncol=2)
    axes[2].legend(fontsize=8)
    save(fig, path, "evolution-diversity")


def figures(path, frozen, metrics, rows, pairs, curves, evolution):
    path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.alpha": 0.23,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    records, models = frozen["candidates"], metrics["policies"]
    performance_figures(path, records, models, rows)
    paired_figure(path, pairs)
    avoidance_figures(path, records, models)
    research_figures(path, records, models, metrics, curves, evolution)

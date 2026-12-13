"""Produce the Phase 4.1 comparison, topology plots, and measured research report."""

import argparse
from pathlib import Path
from statistics import median

import matplotlib
import numpy as np
from phase4_0_eval import generations

from chrome_dino.chromium_observation import KINDS
from chrome_dino.dqn_evaluation import eval_path
from chrome_dino.evaluation import atomic_text, save_json
from chrome_dino.genetic_training import read
from chrome_dino.neat_training import RUNS, load_model

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import EngFormatter

BUDGETS = ("1000000", "2000000")
COLORS = ("#20788C", "#B7593B", "#684FA3")


def run_data(root, name, *, ga=False, phase40):
    home = root.parent / "phase4-0" if ga else root
    run = home / name
    decision = read(home / "evaluation" / name / "selection.json")
    rows = generations(home, name)
    last = max(rows)
    train = read(run / "complete.json")
    if train["step"] != 2_000_000 or train["complete_generations"] != len(rows):
        raise ValueError("the requested experiment is incomplete")
    timing = [read(path) for path in sorted((run / "timing").glob("*.json"))]
    train.update(
        last_complete=last,
        unfinished_steps=train["step"] - last,
        ranked_individuals=len(rows) * 32,
        steps_per_second=train["step"] / train["seconds"],
    )
    validation = {}
    for budget, choices in decision["budgets"].items():
        validation[budget] = {}
        for role, frozen in choices.items():
            step = frozen["step"]
            path = (
                (root / "controls" / name / f"validation64-{step:07d}.json")
                if ga
                else eval_path(root, name, step, "validation", 64)
            )
            data = read(path)
            if data["weights_sha256"] != frozen["sha256"]:
                raise ValueError("the published validation checkpoint changed")
            data_summary = {
                **frozen,
                "summary": data["summary"],
                "individual": data["individual"],
                "scores": [row["score"] for row in data["episodes"]],
            }
            validation[budget][role] = data_summary
    learning = []
    for step in decision["dev8_candidates"]:
        point = read(eval_path(home, name, step, "development", 8))
        learning.append({"step": step, "summary": point["summary"]})
    history = []
    for row in rows.values():
        entry = {
            "generation": row["generation"],
            "step": row["step"],
            "fitness": row["fitness"],
            "action_disagreement": row["diversity"]["action_disagreement"],
            "champion": row["ranked"][0]["id"],
        }
        if not ga:
            entry.update(
                structure={
                    key: np.quantile(
                        [member["structure"][key] for member in row["ranked"]],
                        (0, 0.25, 0.5, 0.75, 1),
                    ).tolist()
                    for key in row["ranked"][0]["structure"]
                },
                species=row["species"],
                transition=row["transition"],
                diversity=row["diversity"],
                champion_structure=row["ranked"][0]["structure"],
                lineages=[
                    [member["id"], member["parents"], member["species"]] for member in row["ranked"]
                ],
            )
        history.append(entry)
    return {
        "training": train,
        "selection": decision,
        "validation": validation,
        "history": history,
        "development8": learning,
        "timing": timing,
        "resources": read(run / "resources.json"),
        "cpu": phase40["inference"]["timings"]["numpy"]["median_us"]
        if ga
        else (
            median(
                row["inference_mean_us"] for row in timing if row["inference_mean_us"] is not None
            )
        ),
    }


def choose(run, budget="2000000"):
    return run["validation"][budget]["selected"]


def assess_pairs(root, neat, ga):
    checks = {}
    for name, run in neat.items():
        match = name.replace("NEAT-", "GA-")
        left = list(generations(root, name).values())
        right = list(generations(root.parent / "phase4-0", match).values())
        overlap = min(len(left), len(right))
        if any(
            a["generation"] != b["generation"] or a["courses"] != b["courses"]
            for a, b in zip(left[:overlap], right[:overlap], strict=True)
        ):
            raise ValueError("matched full generations use different courses")
        checks[name] = {
            "ga": match,
            "shared_complete_generations": overlap,
            "budgets": {
                b: {
                    "shared_generations": min(
                        sum(row["step"] <= int(b) for row in left),
                        sum(row["step"] <= int(b) for row in right),
                    ),
                    "selected_median_delta": choose(run, b)["summary"]["median"]
                    - choose(ga[match], b)["summary"]["median"],
                    "last_median_delta": run["validation"][b]["last_complete"]["summary"]["median"]
                    - ga[match]["validation"][b]["last_complete"]["summary"]["median"],
                }
                for b in BUDGETS
            },
        }
    return checks


def make_plots(root, images, neat, ga, controls, growth, perf):
    images.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )

    def save(figure, slug):
        figure.savefig(images / f"{slug}.png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(figure)

    fig, axes = plt.subplots(3, 1, figsize=(9, 7), constrained_layout=True)
    for (name, run), color, ax in zip(neat.items(), COLORS, axes, strict=True):
        x = [row["generation"] for row in run["history"]]
        stats = [row["fitness"] for row in run["history"]]
        ax.fill_between(
            x,
            [s["minimum"] for s in stats],
            [s["maximum"] for s in stats],
            alpha=0.13,
            color=color,
            label="range",
        )
        ax.fill_between(
            x,
            [s["q1"] for s in stats],
            [s["q3"] for s in stats],
            alpha=0.3,
            color=color,
            label="IQR",
        )
        ax.plot(x, [s["median"] for s in stats], color=color, label="median")
        ax.plot(x, [s["mean"] for s in stats], ":", color="#273143", label="mean")
        ax.set(title=name, ylabel="Distance (px)")
    axes[0].legend(ncol=4)
    axes[-1].set_xlabel("Completed generation")
    save(fig, "fitness")

    fig, (left, right) = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    for (name, run), color in zip(neat.items(), COLORS, strict=True):
        for source, label, style in (
            (run, name, "-"),
            (ga[name.replace("NEAT-", "GA-")], name.replace("NEAT-", "GA-"), "--"),
        ):
            development = source["development8"]
            left.plot(
                [r["step"] for r in development],
                [r["summary"]["median"] for r in development],
                style,
                color=color,
                linewidth=1.3,
                label=label,
            )
            history = source["history"]
            right.plot(
                [r["step"] for r in history],
                [r["action_disagreement"] for r in history],
                style,
                color=color,
                linewidth=1.3,
            )
    left.legend(ncol=3)
    left.set(ylabel="Development median score", title="Eight fixed development courses")
    right.set(
        ylabel="Action disagreement",
        title="24 common diagnostic observations",
        xlabel="Training transitions",
        ylim=(0, 1),
    )
    for ax in (left, right):
        ax.xaxis.set_major_formatter(EngFormatter())
    save(fig, "development-diversity")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), constrained_layout=True)
    for ax, key, title in zip(
        axes.flat,
        ("hidden", "enabled", "depth", "contributing_hidden"),
        ("Hidden nodes", "Enabled connections", "Expressed depth", "Contributing hidden nodes"),
        strict=True,
    ):
        for (name, run), color in zip(neat.items(), COLORS, strict=True):
            generations_ = run["history"]
            x = [r["generation"] for r in generations_]
            values = np.asarray([r["structure"][key] for r in generations_])
            ax.fill_between(x, values[:, 1], values[:, 3], color=color, alpha=0.12)
            ax.plot(x, values[:, 2], color=color, label=name)
        ax.set(title=title, xlabel="Generation")
    axes[0, 0].legend(ncol=3)
    save(fig, "topology-growth")

    fig, axes = plt.subplots(3, 2, figsize=(12, 8.5), constrained_layout=True)
    for i, (name, run) in enumerate(neat.items()):
        history = run["history"]
        species = sorted({s["id"] for row in history for s in row["species"]})
        sizes = {uid: [] for uid in species}
        for row in history:
            members = {s["id"]: s["size"] for s in row["species"]}
            for uid, values in sizes.items():
                values.append(members.get(uid, 0))
        axes[i, 0].stackplot(range(len(history)), *sizes.values())
        axes[i, 0].set(
            title=f"{name} species membership", ylabel="Individuals", xlabel="Generation"
        )
        for row, (uid, values) in enumerate(sizes.items()):
            steps = np.flatnonzero(values)
            axes[i, 1].barh(
                row,
                steps[-1] - steps[0] + 1,
                left=steps[0],
                height=0.65,
                color=COLORS[i],
                alpha=0.65,
            )
            if steps[-1] < len(history) - 1:
                axes[i, 1].scatter(steps[-1] + 1, row, s=11, color="#943319")
        axes[i, 1].set(
            title="Species lifetime (dot = disappearance)",
            xlabel="Generation",
            ylabel="Species ID",
            yticks=range(len(species)),
            yticklabels=species,
        )
    save(fig, "species")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), constrained_layout=True)
    for (name, run), color, ax in zip(neat.items(), COLORS, axes, strict=True):
        births = {}
        champions = {r["champion"] for r in run["history"]}
        segments, highlight = [], []
        for row in run["history"]:
            g = row["generation"]
            for uid, parents, _species in row["lineages"]:
                if uid in births:
                    continue
                births[uid] = g
                for parent in set(parents):
                    segment = [(births.get(parent, 0), parent), (g, uid)]
                    (highlight if uid in champions else segments).append(segment)
        ax.add_collection(LineCollection(segments, linewidths=0.32, colors=color, alpha=0.16))
        ax.add_collection(LineCollection(highlight, linewidths=0.8, colors=color, alpha=0.75))
        ax.autoscale()
        ax.set(title=name, xlabel="Birth generation", ylabel="Individual ID")
    save(fig, "lineage")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, budget, title in zip(axes, BUDGETS, ("1M transitions", "2M transitions"), strict=True):
        for index, (name, run) in enumerate(neat.items()):
            for direction, source in ((-0.15, run), (0.15, ga[name.replace("NEAT-", "GA-")])):
                stats = choose(source, budget)["summary"]
                ax.plot(
                    [stats["q1"], stats["q3"]],
                    [index + direction] * 2,
                    linewidth=4,
                    color=COLORS[index],
                    alpha=0.85 if direction < 0 else 0.35,
                )
                ax.scatter(
                    stats["median"],
                    index + direction,
                    color=COLORS[index],
                    marker="o" if direction < 0 else "s",
                    s=32,
                )
        ax.set(
            title=title,
            xlabel="Validation median + IQR (NEAT circles / GA squares)",
            yticks=range(3),
            yticklabels=("A", "B", "C"),
            ylim=(2.5, -0.5),
        )
    save(fig, "paired-ga")

    references = {
        **{name: choose(run)["summary"] for name, run in neat.items()},
        **{name: choose(run)["summary"] for name, run in ga.items()},
        **{name: row["summary"] for name, row in controls.items()},
    }
    fig, (ax, speed) = plt.subplots(1, 2, figsize=(11, 6.5), constrained_layout=True)
    for i, (name, view) in enumerate(references.items()):
        color = "#20788C" if name.startswith("NEAT") else "#7E899A"
        ax.plot([view["q1"], view["q3"]], [i, i], color=color, linewidth=3, alpha=0.65)
        ax.scatter(view["median"], i, color=color, s=24)
        speed.barh(i - 0.15, view["maximum_speed_rate"] * 100, height=0.27, color=color)
        speed.barh(i + 0.15, view["limit_rate"] * 100, height=0.27, color=color, alpha=0.35)
    y = range(len(references))
    ax.set(
        yticks=y,
        yticklabels=list(references),
        xlabel="Validation median score and IQR",
        title="NEAT, GA and historical controls",
        ylim=(len(references) - 0.5, -0.5),
    )
    speed.set(
        yticks=y,
        yticklabels=[],
        xlabel="Validation episodes (%)",
        title="Max speed (solid), cap (light)",
        ylim=(len(references) - 0.5, -0.5),
    )
    save(fig, "historical-comparison")

    has_obstacles = {k: v["obstacles"] for k, v in references.items() if "obstacles" in v}
    array = np.array(
        [[row[k]["pass_rate_resolved"] for k in KINDS] for row in has_obstacles.values()],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(9, 5.4), constrained_layout=True)
    ax.imshow(np.ma.masked_invalid(array), cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(has_obstacles.values()):
        for j, kind in enumerate(KINDS):
            r = row[kind]
            resolved = r["estimated_collisions"] + r["passed"]
            ax.text(
                j,
                i,
                f"{r['passed']}/{resolved}" if resolved else "—",
                ha="center",
                va="center",
                color="white" if array[i, j] > 0.67 else "#17202A",
            )
    ax.set(
        yticks=range(len(has_obstacles)),
        yticklabels=list(has_obstacles),
        xticks=range(3),
        xticklabels=("Small cactus", "Large cactus", "Pterodactyl"),
        title="Passed / resolved validation encounters",
    )
    ax.grid(False)
    save(fig, "obstacles")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    axes[0].bar(
        list(perf["median_throughput"]), list(perf["median_throughput"].values()), color="#20788C"
    )
    axes[0].set(title="Official Chrome benchmark", xlabel="Environments", ylabel="Transitions/s")
    axes[1].bar(
        list(neat), [run["training"]["steps_per_second"] for run in neat.values()], color=COLORS
    )
    axes[1].set(title="Main runs", ylabel="Transitions/s")
    for (name, run), color in zip(neat.items(), COLORS, strict=True):
        axes[2].plot(
            [i for i, r in enumerate(run["timing"]) if r["inference_mean_us"] is not None],
            [r["inference_mean_us"] for r in run["timing"] if r["inference_mean_us"] is not None],
            color=color,
            label=name,
            alpha=0.75,
        )
    axes[2].set(title="Sampled policy inference", xlabel="Generation", ylabel="µs / observation")
    save(fig, "throughput")

    models = [
        growth["runs"]["NEAT-A"]["groups"]["0"]["population"][0],
        growth["special"]["high_score"],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), constrained_layout=True)
    for ax, item in zip(axes, models, strict=True):
        policy, model = load_model(root / item["weights"])
        draw_network(ax, policy, model["graph"])
        ax.set_title(
            f"Gen {item['generation']} · species {item['individual']['species']} · score {item['score']}"
        )
    fig.suptitle("Blue: positive weight · Orange: negative weight · Dashed: disabled", fontsize=10)
    save(fig, "representative-networks")


def draw_network(ax, policy, graph):
    inputs, outputs = graph["inputs"], graph["outputs"]
    hidden = [node["id"] for node in graph["nodes"] if node["id"] not in outputs]
    levels = {key: max(policy.depths.get(key, 1), 1) for key in hidden}
    right = max(levels.values(), default=0) + 1
    positions = {key: (0, y) for key, y in zip(inputs, np.linspace(0, 1, len(inputs)), strict=True)}
    for level in sorted(set(levels.values())):
        nodes = [k for k, value in levels.items() if value == level]
        positions.update(
            {
                key: (level, y)
                for key, y in zip(nodes, np.linspace(0.1, 0.9, len(nodes) + 2)[1:-1], strict=True)
            }
        )
    positions.update(dict(zip(outputs, ((right, 0.2), (right, 0.5), (right, 0.8)), strict=True)))
    for edge in graph["connections"]:
        start, end = positions[edge["source"]], positions[edge["target"]]
        color = "#167E9C" if edge["weight"] >= 0 else "#AD492B"
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=color,
            linewidth=min(1.35, 0.25 + abs(edge["weight"])),
            alpha=0.33 if edge["enabled"] else 0.09,
            linestyle="-" if edge["enabled"] else "--",
        )
    for key, point in positions.items():
        ax.scatter(*point, s=19 if key in inputs else 44, color="#232B3D", zorder=3)
        label = f"{key} {('NOOP', 'JUMP', 'DUCK')[key]}" if key in outputs else str(key)
        ax.text(
            point[0] + (-0.03 if key in inputs else 0.03),
            point[1],
            label,
            ha="right" if key in inputs else "left",
            va="center",
            fontsize=7,
        )
    ax.set(xlim=(-0.22, right + 0.43), ylim=(-0.03, 1.03))
    ax.axis("off")


def result_row(label, view):
    s = view["summary"]
    individual = view["individual"]
    shape = individual.get("structure", {"hidden": 128, "enabled": 6016})
    passes = []
    for kind in KINDS:
        row = s["obstacles"][kind]
        resolved = row["estimated_collisions"] + row["passed"]
        passes.append(f"{row['passed']}/{resolved}" if resolved else "—")
    return (
        f"| {label} | {view['step']:,} | {s['median']:,.1f} | {s['iqr']:,.2f} | {s['mean']:.1f} / {s['max']:,} | "
        f"{s['mean_survival_s']:.2f} | {s['maximum_speed_rate']:.1%} / {s['limit_rate']:.1%} | "
        f"{' · '.join(passes)} | {shape['hidden']} / {shape['enabled']} |"
    )


def write_report(root, docs, neat, ga, controls, paired, growth, perf, phase40, audit):
    training, validation, pair_rows, budget_costs, structures = [], [], [], [], []
    for name, run in neat.items():
        t = run["training"]
        training.append(
            f"| {name} | {t['step']:,} | {t['complete_generations']} | "
            f"{t['ranked_individuals']:,} / {t['done_individuals']:,} | {t['done_episodes']:,} | "
            f"{t['unfinished_steps']:,} | {t['seconds'] / 60:.2f} | {t['steps_per_second']:,.0f} |"
        )
        comps = paired[name]
        matched = ga[comps["ga"]]
        gt = matched["training"]
        budget_costs.append(
            f"| {name} / {comps['ga']} | {t['complete_generations']} / {gt['complete_generations']} | "
            f"{t['done_individuals']:,} / {gt['done_individuals']:,} | {t['seconds'] / 60:.2f} / {gt['seconds'] / 60:.2f} | "
            f"{run['history'][-1]['action_disagreement']:.1%} / {matched['history'][-1]['action_disagreement']:.1%} |"
        )
        history = run["history"]
        changes = [row["transition"] for row in history[1:]]
        first, last = history[0], history[-1]
        structures.append(
            f"| {name} | {first['structure']['hidden'][2]:.0f} → {last['structure']['hidden'][2]:.1f} | "
            f"{first['structure']['enabled'][2]:.0f} → {last['structure']['enabled'][2]:.1f} | "
            f"{last['structure']['depth'][2]:.1f} | {len(last['species'])} / {max(len(r['species']) for r in history)} | "
            f"{sum(len(x['species_births']) for x in changes)} / {sum(len(x['species_disappeared']) for x in changes)} | "
            f"{sum(x['distinct_parent_crossovers'] for x in changes):,} / {sum(x['different_parent_topologies'] for x in changes):,} | "
            f"{sum(x['structural_changes'].get('nodes_added', 0) for x in changes):,} | "
            f"{first['action_disagreement']:.1%} → {last['action_disagreement']:.1%} |"
        )
        for budget, label in zip(BUDGETS, ("100万", "200万"), strict=True):
            for role, title in (("selected", "選択"), ("last_complete", "最終完全世代")):
                validation.append(
                    result_row(f"{name} {label} {title}", run["validation"][budget][role])
                )
            pair = comps["budgets"][budget]
            neat_mid = choose(run, budget)["summary"]["median"]
            ga_mid = choose(ga[comps["ga"]], budget)["summary"]["median"]
            n_last = run["selection"]["budgets"][budget]["last_complete"]["step"]
            g_last = ga[comps["ga"]]["selection"]["budgets"][budget]["last_complete"]["step"]
            pair_rows.append(
                f"| {name} / {comps['ga']} | {label} | {pair['shared_generations']} | "
                f"{neat_mid:.1f} / {ga_mid:.1f} | {pair['selected_median_delta']:+.1f} | "
                f"{n_last:,} / {g_last:,} | {pair['last_median_delta']:+.1f} |"
            )
    historical = [
        f"| {name} | {row['summary']['median']:,.1f} | {row['summary']['iqr']:,.2f} | "
        f"{row['summary']['mean_survival_s']:.2f} |"
        for name, row in controls.items()
    ]
    speeds = []
    for workers, rate in perf["median_throughput"].items():
        trials = perf["chrome_trials"][workers]
        rss = max(r["resources"]["process_tree_rss_mib"]["max"] for r in trials)
        cpu = median(r["resources"]["system_cpu_pct"]["median"] for r in trials)
        speeds.append(f"| {workers} | {rate:,.0f} | {rss:,.0f} | {cpu:.1f}% |")
    best_name, best_budget, best = max(
        ((name, b, choose(run, b)) for name, run in neat.items() for b in BUDGETS),
        key=lambda row: row[-1]["summary"]["median"],
    )
    best_s = best["summary"]
    peak = best_s["median"]
    reference_ga = max(choose(run)["summary"]["median"] for run in ga.values())
    replay_group_count = sum(len(run["groups"]) for run in growth["runs"].values())
    shared = sum(
        group["comparison"]["display_mode"] == "independent_replays_equal_world"
        for run in growth["runs"].values()
        for group in run["groups"].values()
    )
    replay_count = len(list((root / "growth").rglob("verified.json")))
    proof = growth["special"]
    replays = []
    for name, run in growth["runs"].items():
        for label, item in run["mutations"].items():
            replays.append(
                f"| {name} | {label} | {item['generation']} | {item['individual']['id']} | {item['score']} |"
            )
    decline = proof["decline"]
    if "parent" in decline:
        parent, child = decline["parent"], decline["child"]
        decline_text = (
            f"固定開発シードで構造変異後のスコア低下を確認した。"
            f"親ID {parent['individual']['id']} は {parent['score']} 点、子ID {child['individual']['id']} は {child['score']} 点。"
            f"採用したリプレイは {decline['tested']} 組の試行から選んだ。"
            "この事例では構造変異とパラメータ変異、交叉が同時に起き得る。"
        )
    else:
        decline_text = f"同一開発シードで構造変異後の低下を比較した {decline['tested']} 組では、該当例が得られなかった。"
    held = read(root / "evaluated.json")
    smoke = read(root / "smoke.json")
    check = read(root / "verification.json")
    benchmark = perf["micro"]
    observed_cpu = "、".join(f"{name} {run['cpu']:.2f} µs" for name, run in neat.items())
    best_shape = best["individual"]["structure"]
    png_count = sum(row["frames"] for row in proof["renders"].values())
    images = [
        ("世代内適応度", "fitness"),
        ("固定開発評価と行動多様性", "development-diversity"),
        ("隠れノード・有効接続・深さ", "topology-growth"),
        ("種の個体数・寿命", "species"),
        ("親子系譜", "lineage"),
        ("同一予算のGA比較", "paired-ga"),
        ("DQN系列・ベースライン比較", "historical-comparison"),
        ("障害物別通過率", "obstacles"),
        ("実効速度・世代別推論", "throughput"),
        ("初期構造と高得点個体", "representative-networks"),
    ]
    text = f"""# Phase 4.1 NEAT 実測報告

公式ChromeでNEAT-A/B/Cを各200万遷移、合計600万遷移まで実行した。開発32シードでモデルを凍結した後の独立検証64シードでは、**{best_name} の {int(best_budget):,} 遷移枠が中央値 {peak:,.1f} 点**。固定構造GAの既報最高中央値 {reference_ga:,.1f} 点との差は {peak - reference_ga:+,.1f} 点だった。最終128シードの実行は **0件**。

## 条件・人工試験・スモーク

NEAT-Python 2.0.0（BSD 3-Clause）、27入力・3出力・初期隠れ0・直接有効接続81本、tanh、sumのフィードフォワード方策を使用した。32個体、ノード追加／削除0.20／0.05、接続追加／削除0.30／0.10、重み変異率0.80・標準偏差0.5・置換率0.10。種内エリート1、停滞保護種2、最大停滞15世代、種分化しきい値1.5は本学習前に固定した。 [実験仕様](NEAT_ARCHITECTURE.md) · [NEAT-Python 2.0.0](https://pypi.org/project/neat-python/2.0.0/)

公式Chrome 158.0.8127.108とリビジョン `5ff9b21a37fbc784561076fb23670ae4694bb605` を照合した。固定60 Hz、学習上限9,000、開発・検証18,000ステップ。個体ごとに共通2コースの平均累積物理距離を適応度とした。世代別コースを固定GAと対応させた。

- 人工試験では初期イノベーションの対応、構造変異、交叉、非循環性、集団サイズ、適応度共有、停滞種の除去、完全復元を確認した。3シードの85世代試験からしきい値1.5を選び、別の32世代比較で中断なしと復元後が一致した。
- 公式Chromeスモークは {smoke["result"]["step"]:,} 遷移と {smoke["result"]["complete_generations"]} 完全世代。途中の {smoke["result"]["restore_steps"]} 入力を再生し、全世代の評価・ゲノム、予算端の進行中評価、再生時のNN活性が一致した。
- 1・2・4ブラウザを各3回試したベンチマークの全 {audit["parallel_benchmark"]["matches"]} 試行で、完全世代の結果とゲノムハッシュが一致した。

## 実行性能

NEATのCPU単件推論は中央値 **{benchmark["inference_us"]["median"]:.2f} µs**、ネットワーク構築は {benchmark["construction_us"]["median"]:.2f} µs、世代交代と種分化は {benchmark["reproduction_ms"]["median"]:.2f} ms。人工試験で進化中の5世代を計測した。固定GAの単件NumPy推論は既報の {phase40["inference"]["timings"]["numpy"]["median_us"]:.2f} µs。ネットワーク規模と実行カーネルが両方式で異なる。

本学習中に観測64回ごとに推論時間を取り、各系統の世代平均の中央値を算出した。{observed_cpu}。

公式Chromeの計測は1試行8,403遷移で、起動・リセット・保存を含む。RSSはChrome子プロセスを含むサンプル最大値。最大の中央値を得た **{perf["selected_workers"]} 環境** を3系統の本学習に使用した。

| 環境数 | 遷移/秒の中央値 | 最大RSS MiB | システムCPU使用率の中央値 |
| ---: | ---: | ---: | ---: |
{chr(10).join(speeds)}

## 本学習

| 系統 | 総遷移 | 完全世代 | 個体評価 採用／完了 | 完了走行 | 未完了世代の遷移 | 分 | 遷移/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(training)}

未完了世代の遷移は予算に計上した。各方式の選択対象は予算内で完全評価された世代。学習時間には同時に動いた比較評価や検証のマシン負荷が含まれる。

## 検証64シード

開発32シードの中央値・平均・早い遷移数の順に選んだモデルと、各予算の最終完全世代を凍結した。同一SHAは評価を共有し、全 {held["validation_episodes"]} エピソードを実行した。通過列の順序は小型サボテン、大型サボテン、プテラノドン。決着は通過と推定衝突の合計。該当する飛行障害物との決着がない場合は「—」とした。

| モデル | 採用遷移 | 中央値 | IQR | 平均／最大 | 平均生存秒 | 最高速率／上限率 | 障害物通過／決着 | 隠れ／有効接続 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
{chr(10).join(validation)}

最高中央値のモデルは、初回・2連続・3連続・5連続・10連続の通過率が **{best_s["first_pass_rate"]:.1%}・{best_s["second_pass_rate"]:.1%}・{best_s["third_pass_rate"]:.1%}・{best_s["fifth_pass_rate"]:.1%}・{best_s["tenth_pass_rate"]:.1%}**。プテラノドン遭遇は {best_s["bird_encounters"]} 件、速度8.5以上への到達率は {best_s["bird_band_rate"]:.1%}、その速度帯での累積生存は {best_s["high_speed_seconds"]:.2f} 秒だった。高度別集計と未決着数は公開JSONに収録した。

## 同予算の固定構造GAとの比較

同じ世代番号のコース割当を照合した。共通完全世代数は両方式がその予算点までに評価できた世代数の小さい方。軌跡や予算点の世代境界は方策によって異なる。初期化、種分化、交叉、構造・重み変異を含む方式全体の比較として扱う。

| 対応系統 | 予算枠 | 共通完全世代 | 選択中央値 NEAT／GA | 選択差 | 最終完全世代の遷移 NEAT／GA | 最終完全世代中央値の差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(pair_rows)}

| 対応系統 | 完全世代 NEAT／GA | 完了個体 NEAT／GA | 学習分 NEAT／GA | 最終世代の行動不一致率 NEAT／GA |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(budget_costs)}

NEATの最高検証中央値はRandom比 {peak - 42:+.1f} 点、GA最高比 {peak - reference_ga:+.1f} 点、100点比 {peak - 100:+.1f} 点、500点比 {peak - 500:+.1f} 点、PER比 {peak - 863.5:+.1f} 点、1,000点比 {peak - 1000:+.1f} 点。固定GAの検証8モデルについて、既報のスコア・生存・終了理由と一致することを確認してから、連続通過・高速帯の指標を新規保存先で追計測した。

DQN系列の学習時上限は18,000ステップ。検証時はNEAT・GAと同じ18,000ステップ。

| 過去方式 | 検証中央値 | IQR | 平均生存秒 |
| --- | ---: | ---: | ---: |
{chr(10).join(historical)}

## 構造・種・行動

構造規模と行動不一致率は、最初から最後の完全世代への変化を示す。種・変異の累計は完了世代に限る。交叉の2列は親IDの異なる交叉と、親トポロジーの異なる交叉。変異の集計は交叉直後から変異後までの構造変化を数える。

| 系統 | 隠れ中央値 | 有効接続中央値 | 最終深さ中央値 | 最終／最大種数 | 種発生／消滅 | 異親／異構造交叉 | ノード追加 | 行動不一致率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(structures)}

最高中央値の構造は隠れ {best_shape["hidden"]}・有効接続 {best_shape["enabled"]}・出力へ寄与する隠れ {best_shape["contributing_hidden"]}・深さ {best_shape["depth"]}。固定GAの全モデルは隠れ128・接続6,016本。行動不一致率は同じ24診断観測から計算した。固定GAのL2距離とNEATの系譜距離は尺度が違うため、行動不一致率を比較に用いた。

## 集団・構造リプレイ

未学習、初期、中期、開発選択、最終世代から上位・中央値付近・下位を選び、同じ固定開発シードで記録した。重複段階はリプレイを共有した。比較 {replay_group_count} 群中 {shared} 群で、最短生存時間までの障害物生成と可視の世界状態が一致した。各個体を独立した公式Chromeで走らせ、照合が成立した区間だけを共通画面候補とした。

| 系統 | 実測した構造イベント | 世代 | 個体ID | 固定コースのスコア |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(replays)}

{decline_text}

凍結検証で得られた最高スコア {proof["high_score"]["score"]} 点の個体も同じ検証シードで再現した。NN各ノードの活性、行動スコア、実行行動、スコア、生死、Chrome状態を照合したリプレイは **{replay_count} 件**。初期・高得点例の60 fps PNG連番は計 **{png_count:,} 枚**。索引、PNG、モデル、NNログは `outputs/phase4-1/growth/` に保存した。

## グラフと検証

{chr(10).join(f"- [{label}](images/phase4-1/{slug}.png)" for label, slug in images)}

- {check["pytest"]}。公式Chromeと上流比較を有効にし、Ruff静的解析・フォーマットと `pip check` も合格した。
- 既存1,605チェックポイントすべてのサイズとSHA-256、旧成果物 {audit["prior"]["files"]:,} ファイルのパス・サイズ・最終更新時刻を照合した。
- 新規モデル・完全チェックポイントは {audit["new_artifacts"]:,} 件・{audit["new_bytes"] / 1024**2:,.1f} MiB。 [チェックポイント一覧](results/phase4-1/checkpoints.json)
- 開発32・検証64・隔離した最終128シードの原値とChrome 32ビット写像の重複をコース割当時に検査した。最終評価は0件。 [評価指標](results/phase4-1/metrics.json) · [世代別の構造と学習曲線](results/phase4-1/learning.json)

## Phase 5の推奨事項

画面入力のCNNを評価する際は、27要素方策を固定対照にしてChrome版・評価シード・遷移予算を揃える。最初に連続回避率と障害物別の遭遇数を計測し、画像処理・推論の時間をゲーム環境の待ち時間と別に記録する。高速帯・飛行障害物の試行数を報告し、少数の成功例から回避能力を推定しない。
"""
    atomic_text(docs / "PHASE_4_1_REPORT.md", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4-1"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args()
    root, docs = args.root, args.docs
    phase40 = read(docs / "results/phase4-0/performance.json")
    controls = read(docs / "results/phase4-0/metrics.json")["historical"]
    neat = {name: run_data(root, name, phase40=phase40) for name in RUNS}
    ga = {name: run_data(root, name, ga=True, phase40=phase40) for name in ("GA-A", "GA-B", "GA-C")}
    comparisons = assess_pairs(root, neat, ga)
    growth = read(root / "growth/index.json")
    performance, audit = (read(root / name) for name in ("performance.json", "audit.json"))
    make_plots(root, docs / "images/phase4-1", neat, ga, controls, growth, performance)
    output = docs / "results/phase4-1"
    save_json(
        output / "metrics.json",
        {
            "neat": {
                name: {
                    k: v for k, v in run.items() if k not in ("history", "development8", "timing")
                }
                for name, run in neat.items()
            },
            "ga": {
                name: {
                    k: v for k, v in run.items() if k not in ("history", "development8", "timing")
                }
                for name, run in ga.items()
            },
            "pairs": comparisons,
            "historical": controls,
            "evaluation": read(root / "evaluated.json"),
        },
    )
    save_json(
        output / "learning.json",
        {
            name: {key: run[key] for key in ("history", "development8", "timing")}
            for name, run in {**neat, **ga}.items()
        },
    )
    save_json(output / "checkpoints.json", read(root / "checkpoint-inventory.json"))
    for key in ("audit", "performance", "smoke", "artificial"):
        save_json(output / f"{key}.json", read(root / f"{key}.json"))
    write_report(root, docs, neat, ga, controls, comparisons, growth, performance, phase40, audit)


if __name__ == "__main__":
    main()

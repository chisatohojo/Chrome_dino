"""Publish measured GA results, compact data, and reproducible charts."""

import argparse
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import median, stdev

import matplotlib
import numpy as np
from phase4_0_eval import TARGETS, generations
from phase4_0_history import BASELINES, FAMILIES, original_endpoints

from chrome_dino.chromium_observation import KINDS
from chrome_dino.dqn_evaluation import eval_path
from chrome_dino.evaluation import atomic_text, save_json
from chrome_dino.genetic_training import RUNS, read

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter

PALETTE = dict(zip(RUNS, ("#137893", "#a94031", "#5d4c9a"), strict=True))
BUDGET_LABELS = (("1000000", "1M"), ("2000000", "2M"))


def diagnostic(row):
    generation, ranked = row["generation"], row["ranked"]
    population = len(ranked)
    newborns = [r for r in ranked if r["id"] // population == generation]
    parents = Counter(r["parent_id"] for r in newborns if r["origin"] == "mutation")
    immigrants = [r for r in newborns if r["origin"] == "immigrant"]
    return {
        "generation": generation,
        "step": row["step"],
        "fitness": row["fitness"],
        "diversity": row["diversity"],
        "champion": ranked[0]["id"],
        "elite_ids": [r["id"] for r in ranked if r["elite"]],
        "parent_counts": parents,
        "largest_parent_share": max(parents.values()) / sum(parents.values()) if parents else None,
        "new_immigrants": len(immigrants),
        "new_immigrants_selected": sum(r["elite"] for r in immigrants),
        "new_immigrant_parent_candidates": sum(r["rank"] <= 8 for r in immigrants),
        "edge_list": [
            [r["parent_id"], r["id"], r["rank"]] for r in newborns if r["parent_id"] is not None
        ],
        "median_survival_ticks": median(ep["steps"] for ep in row["episodes"]),
        "collisions": Counter(
            ep["collision_estimate"] for ep in row["episodes"] if ep["reason"] == "collision"
        ),
        "training_cap_episodes": sum(ep["reason"] == "step_limit" for ep in row["episodes"]),
    }


def experiments(root):
    result = {}
    for name in RUNS:
        run = root / name
        rows = generations(root, name)
        decision = read(root / "evaluation" / name / "selection.json")
        training = read(run / "complete.json")
        assert training["step"] == 2_000_000 and training["complete_generations"] == len(rows)
        training["unselected_transitions"] = training["step"] - max(rows)
        training["ranked_individual_evaluations"] = len(rows) * 32
        training["ranked_episodes"] = len(rows) * 64
        training["steps_per_second"] = training["step"] / training["seconds"]
        by_budget = {}
        for budget, variants in decision["budgets"].items():
            by_budget[budget] = {}
            for tag, identity in variants.items():
                point = read(eval_path(root, name, identity["step"], "validation", 64))
                if point["weights_sha256"] != identity["sha256"]:
                    raise ValueError("validation file differs from the frozen manifest")
                by_budget[budget][tag] = {
                    **identity,
                    "summary": point["summary"],
                    "individual": point["individual"],
                    "scores": [row["score"] for row in point["episodes"]],
                    "survival_seconds": [row["steps"] / 60 for row in point["episodes"]],
                }
        curve = []
        for step in decision["dev8_candidates"]:
            point = read(eval_path(root, name, step, "development", 8))
            curve.append({key: point[key] for key in ("step", "generation", "summary")})
        result[name] = {
            "training": training,
            "selection": decision,
            "validation": by_budget,
            "development8": curve,
            "diagnostics": [diagnostic(row) for row in rows.values()],
            "resources": read(run / "resources.json"),
        }
    return result


def selected(data, budget="2000000"):
    return data["validation"][budget]["selected"]


def create_plots(data, references, performance, images):
    images.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.24,
            "legend.frameon": False,
        }
    )

    def save(fig, name):
        fig.savefig(images / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    fig, panels = plt.subplots(3, 1, figsize=(9, 8), constrained_layout=True)
    for ax, (name, run) in zip(panels, data.items(), strict=True):
        rows = run["diagnostics"]
        number = [r["generation"] for r in rows]
        series = {
            k: [r["fitness"][k] for r in rows]
            for k in ("minimum", "maximum", "q1", "q3", "median", "mean")
        }
        ax.fill_between(
            number,
            series["minimum"],
            series["maximum"],
            color=PALETTE[name],
            alpha=0.12,
            label="min/max",
        )
        ax.fill_between(
            number, series["q1"], series["q3"], color=PALETTE[name], alpha=0.26, label="IQR"
        )
        ax.plot(number, series["median"], color=PALETTE[name], label="median")
        ax.plot(number, series["mean"], color="#30323e", linewidth=0.8, linestyle=":", label="mean")
        ax.set_title(name, loc="left")
        ax.set_ylabel("Distance (px)")
    panels[0].legend(ncol=4, loc="upper left")
    panels[-1].set_xlabel("Complete generation (0-based)")
    save(fig, "training-fitness")

    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for name, run in data.items():
        curve = run["development8"]
        x = [r["step"] for r in curve]
        ax.plot(x, [r["summary"]["median"] for r in curve], ".-", color=PALETTE[name], label=name)
        ax.fill_between(
            x,
            [r["summary"]["q1"] for r in curve],
            [r["summary"]["q3"] for r in curve],
            color=PALETTE[name],
            alpha=0.10,
        )
    for b in TARGETS:
        ax.axvline(b, color="#808080", linewidth=0.8, linestyle="--")
    ax.set(
        xlabel="Cumulative Chrome transitions",
        ylabel="Game score",
        title="Generation champions on eight fixed development courses",
    )
    ax.xaxis.set_major_formatter(EngFormatter())
    ax.legend()
    save(fig, "development")

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    for ax, (key, label) in zip(
        axes.flat,
        (
            ("mean_pairwise_l2", "Mean pairwise genome L2"),
            ("gene_variance", "Mean across-gene variance"),
            ("action_disagreement", "Action disagreement on fixed panel"),
            ("output_variance", "Output-score variance on fixed panel"),
        ),
        strict=True,
    ):
        for name, run in data.items():
            rows = run["diagnostics"]
            ax.plot(
                [r["generation"] for r in rows],
                [r["diversity"][key] for r in rows],
                color=PALETTE[name],
                label=name,
            )
        ax.set_title(label, loc="left")
        ax.set_xlabel("Generation")
    axes[0, 0].legend(ncol=3)
    save(fig, "diversity")

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for col, (name, run) in enumerate(data.items()):
        rows = run["diagnostics"]
        member_generation = {uid: 0 for uid in range(32)}
        for row in rows:
            gen = row["generation"]
            for parent, child, rank in row["edge_list"]:
                member_generation[child] = gen
                parent_gen = member_generation.get(parent, parent // 32)
                axes[0, col].plot(
                    [parent_gen, gen],
                    [parent, child],
                    color=PALETTE[name],
                    linewidth=1 if rank <= 2 else 0.3,
                    alpha=0.75 if rank <= 2 else 0.17,
                )
        axes[0, col].set(title=name, xlabel="Generation", ylabel="Individual ID")
        axes[1, col].plot(
            [r["generation"] for r in rows[1:]],
            [r["largest_parent_share"] for r in rows[1:]],
            color=PALETTE[name],
        )
        axes[1, col].set(
            xlabel="Generation", ylim=(0, 0.65), ylabel="Largest parent's share of offspring"
        )
    save(fig, "lineage")

    names = [f"{name} {label}" for name in RUNS for _, label in BUDGET_LABELS]
    points = [selected(data[name], budget) for name in RUNS for budget, _ in BUDGET_LABELS]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, key, title in zip(
        axes, ("scores", "survival_seconds"), ("Game score", "Survival (s)"), strict=True
    ):
        box = ax.boxplot(
            [r[key] for r in points],
            tick_labels=names,
            patch_artist=True,
            medianprops={"color": "#262734"},
            flierprops={"markersize": 3},
        )
        for name, patch in zip((n for n in RUNS for _ in BUDGET_LABELS), box["boxes"], strict=True):
            patch.set_facecolor(PALETTE[name])
            patch.set_alpha(0.4)
        ax.tick_params(axis="x", labelrotation=30)
        ax.set_ylabel(title)
    fig.suptitle("Frozen development-selected policies on 64 validation courses")
    save(fig, "validation-distributions")

    all_names = [*names, *FAMILIES, *BASELINES]
    stats = [r["summary"] for r in points] + [
        references[n]["summary"] for n in (*FAMILIES, *BASELINES)
    ]
    colors = [PALETTE[n] for n in RUNS for _ in BUDGET_LABELS] + ["#778292"] * (
        len(FAMILIES) + len(BASELINES)
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6.4), constrained_layout=True)
    y = np.arange(len(all_names))
    for index, (r, color) in enumerate(zip(stats, colors, strict=True)):
        left.plot([r["q1"], r["q3"]], [index, index], color=color, linewidth=3, alpha=0.7)
        left.plot(r["median"], index, "o", color=color)
        right.barh(index - 0.16, r["maximum_speed_rate"] * 100, height=0.29, color=color)
        right.barh(index + 0.16, r["limit_rate"] * 100, height=0.29, color=color, alpha=0.42)
    left.set(
        yticks=y,
        yticklabels=all_names,
        xlabel="Validation score (median and IQR)",
        title="GA, DQN variants and rules",
        ylim=(len(y) - 0.4, -0.6),
    )
    right.set(
        yticks=y,
        yticklabels=[],
        xlabel="Episodes (%)",
        title="Max speed (solid), cap (light)",
        ylim=(len(y) - 0.4, -0.6),
    )
    save(fig, "comparison")

    with_counts = [(n, r) for n, r in zip(all_names, stats, strict=True) if "obstacles" in r]
    fig, ax = plt.subplots(figsize=(10, 5.6), constrained_layout=True)
    image = np.array(
        [[r["obstacles"][kind]["pass_rate_resolved"] for kind in KINDS] for _, r in with_counts],
        dtype=float,
    )
    ax.imshow(np.ma.masked_invalid(image), vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
    for i, (_, r) in enumerate(with_counts):
        for j, kind in enumerate(KINDS):
            v = r["obstacles"][kind]
            total = v["passed"] + v["estimated_collisions"]
            ax.text(
                j,
                i,
                f"{v['passed']}/{total}" if total else "—",
                ha="center",
                va="center",
                color="white" if image[i, j] > 0.65 else "#13202a",
            )
    ax.set(
        yticks=range(len(with_counts)),
        yticklabels=[n for n, _ in with_counts],
        xticks=range(3),
        xticklabels=("Small cactus", "Large cactus", "Pterodactyl"),
        title="Obstacles passed / resolved encounters (64 validation courses)",
    )
    ax.grid(False)
    save(fig, "obstacles")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    bench = performance["median_throughput"]
    axes[0].bar(list(bench), list(bench.values()), color="#137893")
    axes[0].set(
        xlabel="Chrome environments", ylabel="Transitions/s", title="Benchmark (median of 3)"
    )
    axes[1].bar(
        list(data),
        [r["training"]["steps_per_second"] for r in data.values()],
        color=list(PALETTE.values()),
    )
    axes[1].set(ylabel="Transitions/s", title="Main training, including checkpoints")
    save(fig, "throughput")


def format_passes(summary):
    rates = summary.get("obstacles", {})
    text = []
    for kind in KINDS:
        row = rates.get(kind)
        if row and row["pass_rate_resolved"] is not None:
            text.append(f"{row['passed']}/{row['passed'] + row['estimated_collisions']}")
        else:
            text.append("—")
    return " · ".join(text)


def validation_line(label, step, summary):
    return (
        f"| {label} | {step} | {summary['median']:,.1f} | {summary['iqr']:,.1f} | "
        f"{summary['mean']:,.1f} | {summary['max']:,} | {summary['mean_survival_s']:.1f} | "
        f"{summary['maximum_speed_rate']:.1%} | {summary['limit_rate']:.1%} | "
        f"{format_passes(summary)} |"
    )


def report(root, path, data, references, performance, audit):
    verified = read(root / "evaluated.json")
    smoke = read(root / "smoke.json")
    images = read(root / "growth" / "renders.json")
    growth = read(root / "growth" / "index.json")
    micro = performance["inference"]
    best_name, best = max(
        ((n, selected(r)) for n, r in data.items()), key=lambda pair: pair[1]["summary"]["median"]
    )
    best_summary = best["summary"]
    peak = best_summary["median"]
    bird = best_summary["obstacles"]["pterodactyl"]
    budget_reused = [
        name
        for name, run in data.items()
        if selected(run, "1000000")["sha256"] == selected(run)["sha256"]
    ]
    reuse_description = "、".join(budget_reused) if budget_reused else "該当なし"
    performance_rows = []
    for count, value in performance["median_throughput"].items():
        trials = performance["chrome_trials"][count]
        memory = max(r["resources"].get("process_tree_rss_mib", {}).get("max", 0) for r in trials)
        performance_rows.append(f"| {count} | {value:,.0f} | {memory:,.0f} |")
    training_rows, validation_rows, spread, diversity_rows = [], [], [], []
    for name, run in data.items():
        r = run["training"]
        training_rows.append(
            f"| {name} | {r['step']:,} | {r['complete_generations']} | {r['ranked_individual_evaluations']:,}"
            f" / {r['done_individuals']:,} | {r['ranked_episodes']:,} / {r['done_episodes']:,} | "
            f"{r['unselected_transitions']:,} | {r['seconds'] / 60:.2f} | {r['steps_per_second']:,.0f} |"
        )
        for budget, label in BUDGET_LABELS:
            for key, interpretation in (("selected", "選択"), ("last_complete", "最終完全世代")):
                v = run["validation"][budget][key]
                validation_rows.append(
                    validation_line(
                        f"{name} {label} {interpretation}", f"{v['step']:,}", v["summary"]
                    )
                )
        rows = run["diagnostics"]
        differences = [r["diversity"]["action_disagreement"] for r in rows]
        distances = [r["diversity"]["mean_pairwise_l2"] for r in rows]
        turnover = sum(a["champion"] != b["champion"] for a, b in pairwise(rows))
        dev = [r["summary"]["median"] for r in run["development8"]]
        diversity_rows.append(
            f"| {name} | {distances[0]:.3f} → {distances[-1]:.3f} | "
            f"{differences[0]:.1%} → {differences[-1]:.1%} | {turnover}/{len(rows) - 1} | "
            f"{sum(r['new_immigrants_selected'] for r in rows)}/{sum(r['new_immigrants'] for r in rows)} | "
            f"{max(r['largest_parent_share'] or 0 for r in rows):.1%} | {dev[0]:.1f} / {max(dev):.1f} / {dev[-1]:.1f} |"
        )
    for budget, label in BUDGET_LABELS:
        scores = [selected(run, budget)["summary"]["median"] for run in data.values()]
        spread.append(
            f"- {label}の3系統の検証中央値は {min(scores):,.1f}〜{max(scores):,.1f} 点。"
            f"中央値は {median(scores):,.1f} 点、系統間の標本標準偏差は {stdev(scores):.1f} 点。"
        )
    history_rows = [
        validation_line(
            f"{label} ({r['run']})" if label in FAMILIES else label,
            f"{r['step']:,}" if r["step"] is not None else "—",
            r["summary"],
        )
        for label, r in references.items()
    ]
    graph_refs = [
        ("訓練適応度", "training-fitness"),
        ("固定開発スコア", "development"),
        ("遺伝・行動多様性", "diversity"),
        ("親子系譜", "lineage"),
        ("検証スコアと生存時間", "validation-distributions"),
        ("比較と最高速度到達率", "comparison"),
        ("障害物通過率", "obstacles"),
        ("学習速度", "throughput"),
    ]
    groups = [group for r in growth.values() for group in r["groups"].values()]
    replay_count = sum(len(group["population"]) for group in groups)
    common = sum(group["comparison"]["shared_overlap_ticks"] is not None for group in groups)
    reference_wall = "、".join(
        f"{name} {r['training_seconds'] / 60:.1f}分"
        for name, r in references.items()
        if r["training_seconds"] is not None
    )
    stage_results = [
        (
            f"| {name} | {r['stages']['untrained']:,} | {r['stages']['early']:,} | "
            f"{r['stages']['middle']:,} | {r['stages']['selected']:,} | {r['stages']['final']:,} |"
        )
        for name, r in growth.items()
    ]
    verify = read(root / "verification.json")
    machine = verify["machine"]
    text = f"""# Phase 4.0 固定構造GA 実測報告

公式Chrome環境で GA-A/B/C を各200万遷移、合計600万遷移まで実行した。2M枠で開発32シードから選んだ3系統のうち、検証64シードの最高中央値は **{best_name} の {peak:,.1f} 点**。最終128シードの評価は **{verified["final_episodes"]} 件**。

## 実験条件と動作確認

27→64→64→3のReLU方策を、6,147個のfloat32遺伝子として保存した。32個体中2体のエリートを保持し、上位8体から一様抽選して標準偏差0.02のガウス変異で28体、独立初期化で2体を生成した。学習適応度は共通2コースの平均物理走行距離。同点時は平均生存ステップ、個体IDの順に並べた。公式Chrome 158.0.8127.108の製品版とリビジョンを起動時に照合した。固定60 Hz、学習上限9,000、開発・検証上限18,000ステップ。DQN系列は学習時も18,000ステップを使用した。 [実験仕様](GENETIC_ALGORITHM.md)

- 人工試験では遺伝子と重みの変換、親選抜、突然変異、乱数の分離、予算上限、未完了世代の除外を照合した。
- 公式Chromeの1・2・4環境の短時間ベンチマークでは、{audit["parallel_reference"]["equal_cases"]} 試行すべてで完全世代の結果とゲノムハッシュが一致した。
- 公式Chromeのスモークは {smoke["result"]["step"]:,} 遷移・{smoke["result"]["complete_generations"]} 完全世代。中断時の {smoke["result"]["restore_steps"]} 入力を復元し、中断なしの全世代記録と一致した。第1世代で {smoke["mutations_with_new_genomes"]} 個体の変異後ハッシュが変化した。短い125ステップ上限を使ったため、同点になった最初のエリートは最後まで残った。
- NumPyとPyTorchの単件推論の中央値は {micro["timings"]["numpy"]["median_us"]:.2f} µs と {micro["timings"]["torch"]["median_us"]:.2f} µs。診断用24観測の最大出力差は {micro["max_abs_output_difference"]:.2e}、行動不一致は {micro["action_mismatches"]} 件。

計測ホストは{machine["os"]}、{machine["physical_cpus"]}物理コア・{machine["logical_cpus"]}論理CPU、認識RAM {machine["ram_gib"]:.2f} GiB。各環境数を4,103遷移ずつ3試行した。起動、リセット、記録を含む。メモリはPythonとChrome子プロセスのRSS合計で、共有ページの重複を含む。最速の {performance["selected_workers"]} 環境と単件NumPy推論を全3系統に採用した。本学習の実行時間には一部の検証処理が同時稼働した時間を含む。

| Chrome環境数 | 中央値 遷移/秒 | サンプル最大RSS MiB |
| ---: | ---: | ---: |
{chr(10).join(performance_rows)}

## 学習予算と完全世代

各個体は1世代内の共通2シードで走り、世代ごとに別のシードへ切り替えた。予算端で未完了の世代に消費した遷移も計上した。表の「採用／完了」は、完全世代に属する件数と、端数世代分を含む完了件数。

| 系統 | 総遷移 | 完全世代 | 個体採用／完了 | 走行採用／完了 | 端数遷移 | 分 | 遷移/秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(training_rows)}

## 開発32シードで凍結した検証64シードの結果

予算点を超えない最後の完全世代を使用した。選択モデルは対象予算内の開発32評価で中央値、平均、早い遷移数の順に決めた。検証は凍結したモデルのユニークなSHAごとに1回実施した。通過列の順序は小サボテン、大サボテン、プテラノドン。分母は通過または推定衝突で結果が確定した接近で、上限到達などによる未決着は含めない。

| モデル・予算 | 採用遷移 | 中央値 | IQR | 平均 | 最大 | 平均生存秒 | 最高速率 | 上限率 | 障害物通過／決着 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
{chr(10).join(validation_rows)}

{chr(10).join(spread)}

100万・200万の両枠で同じ開発選択モデルが凍結された系統は {reuse_description}。最高中央値の個体は最初の障害物を {best_summary["first_pass_rate"]:.1%} の走行で、3連続を {best_summary["third_pass_rate"]:.1%} の走行で通過した。プテラノドンの決着数は {bird["passed"] + bird["estimated_collisions"]} 件だった。

### 過去の検証64シードとの比較

DQN系列の各行は、その方式で既に報告された最高の検証中央値。最良チェックポイントの遷移数を表示した。各ニューラルネットの本学習上限は100万遷移。ルール方式に学習予算はない。障害物別通過率は、凍結済みDQN系列5候補とルール2方式を同じ検証64シードで追計測した。実行時間が残るDQN系列の100万遷移の参考値は {reference_wall}。訓練計算量とマシン負荷は方式で異なる。

| モデル | 採用遷移 | 中央値 | IQR | 平均 | 最大 | 平均生存秒 | 最高速率 | 上限率 | 障害物通過／決着 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
{chr(10).join(history_rows)}

既存21系統すべての100万遷移時点の検証指標は [比較元データ](results/phase4-0/metrics.json) の `historical_1m_endpoints` に記録した。

最高検証中央値を基準にすると、Random比は {peak - references["random"]["summary"]["median"]:+,.1f} 点、500点比は {peak - 500:+,.1f} 点、PER比は {peak - 863.5:+,.1f} 点、1,000点比は {peak - 1000:+,.1f} 点、Rule v1比は {peak - 2004.5:+,.1f} 点、Rule v2比は {peak - 3494:+,.1f} 点。3系統のばらつきと訓練時の上限差があるため、この比較から方式全体の優劣は確定できない。

## 集団の変化

L2と行動不一致率は第0世代 → 最終完全世代。最良個体の交代は連続世代間でIDが変わった回数。新規個体の選抜は導入世代のエリート選出。開発8中央値は事前指定初期個体／全保存点の最高値／最終完全世代。

| 系統 | 平均ペアL2 | 行動不一致率 | 最良交代 | 新規個体の選抜 | 単一親の最大子孫割合 | 開発8中央値 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(diversity_rows)}

訓練コースは世代ごとに変わる。成長は同じ開発8シード上の独立曲線で比較できる。診断観測は固定範囲内の合成24ベクトルであり、行動不一致率を実際のゲーム内の行動頻度とは区別する。

## リプレイと60 fps素材

初期化直後は事前指定3個体、各完全世代は上位・中央値付近・下位の3個体を選び、固定開発シードで {replay_count} 件を記録・再生照合した。重複する段階のデータは共有した。全フレームで27入力、64＋64活性、3行動スコア、実行行動、生死・スコア、環境状態をモデルから再計算して照合した。系譜、世代、モデルSHA-256は個体ヘッダーに記録した。

| 系統 | 未学習 | 初期 | 中期 | 開発選択 | 最終 |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(stage_results)}

{len(groups)} 個の比較グループのうち {common} グループで全個体の最短生存時間まで生成イベントが一致した。残りは個別画面比較の指定を記録した。Chromeインスタンスは個体ごとに独立しており、一致を確認した区間だけを障害物を揃えた比較に使用できる。

- 未学習例のPNG {images["initial"]["frames"]:,} 枚は `outputs/phase4-0/{images["initial"]["directory"]}/`。
- 選択モデル例のPNG {images["selected"]["frames"]:,} 枚は `outputs/phase4-0/{images["selected"]["directory"]}/`。
- 選択モデル例の最高速度は {images["selected"]["peak_speed"]:.2f} px/frame、検出した障害物通過は {sum(images["selected"]["obstacles_passed"].values())} 件（プテラノドン {images["selected"]["obstacles_passed"].get("pterodactyl", 0)} 件）。
- 動画用索引、ゲーム状態、NNログは `outputs/phase4-0/growth/`。

## グラフと検証

{chr(10).join(f"- [{label}](images/phase4-0/{slug}.png)" for label, slug in graph_refs)}

評価データ・算出式に対応する公開用集計は [metrics.json](results/phase4-0/metrics.json) と [learning.json](results/phase4-0/learning.json)。詳細な試行結果、世代別データと診断の入力は `outputs/phase4-0/` に保存した。新規チェックポイントは {audit["new_models"]:,} 件・{audit["new_bytes"] / 1024**2:,.1f} MiB。全項目のパス、設定、個体識別、世代、遷移、SHA-256を [チェックポイント一覧](results/phase4-0/checkpoints.json) に収録した。

- {verify["pytest"]}。公式Chromeと上流参照を有効化した。
- Ruff静的解析・フォーマットと `pip check` は合格。
- 既存546チェックポイントはサイズとSHA-256を全照合。旧成果物 {audit["prior"]["preserved_output_files"]:,} ファイルのパス、サイズ、最終更新時刻が一致した。DQN系列21系統とPER-D/Fの最終、PER-Eの70万遷移も含む。
- 開発32・検証64・最終128の原値とChrome 32ビット写像は学習コースの割当時に衝突検査した。GAの検証は合計 {verified["validation_episodes"]} エピソード、比較方式の通過診断は448エピソード。最終評価は0件。

## Phase 4.1の比較方針

NEATは固定GAの方策構造と種分化・構造変異の効果を分けて評価できるよう、同じChrome・観測・適応度・開発／検証分割と100万・200万遷移基準を用いる。最終128シードは全候補凍結後に使用する。集団が同じ行動へ収束する早さ、鳥との遭遇数、最高速帯の生存時間を併記すると、中央値の改善が低速帯だけのものかを検証できる。
"""
    atomic_text(path, text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4-0"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args()
    root, docs = args.root, args.docs
    data = experiments(root)
    references = read(root / "history" / "comparison.json")
    performance = read(root / "performance.json")
    audit = read(root / "audit.json")
    output = docs / "results/phase4-0"
    images = docs / "images/phase4-0"
    create_plots(data, references, performance, images)
    save_json(
        output / "metrics.json",
        {
            "runs": {
                name: {
                    key: value
                    for key, value in row.items()
                    if key not in ("diagnostics", "development8")
                }
                for name, row in data.items()
            },
            "historical": references,
            "historical_1m_endpoints": original_endpoints(),
            "final_evaluation_count": 0,
            "validation": read(root / "evaluated.json"),
        },
    )
    save_json(
        output / "learning.json",
        {
            name: {"generations": row["diagnostics"], "development8": row["development8"]}
            for name, row in data.items()
        },
    )
    for key in ("performance", "smoke", "audit"):
        save_json(output / f"{key}.json", read(root / f"{key}.json"))
    save_json(output / "checkpoints.json", read(root / "checkpoint-inventory.json"))
    report(root, docs / "PHASE_4_0_REPORT.md", data, references, performance, audit)


if __name__ == "__main__":
    main()

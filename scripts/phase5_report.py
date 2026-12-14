"""Generate the paired Phase 5 report and compact reproducible figures."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib
import numpy as np
from phase5_train import RUNS
from plot_phase2 import events

from chrome_dino.chromium_observation import KINDS
from chrome_dino.ddqn_diagnostics import stability
from chrome_dino.dqn_evaluation import eval_path
from chrome_dino.dqn_training import MILESTONES
from chrome_dino.evaluation import atomic_text, save_json
from chrome_dino.genetic_training import read

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import EngFormatter

COLORS = ("#197A92", "#AB523A", "#6048A2")
LEVELS = (42, 75, 100, 500, 661, 863.5, 1000)
PASS = ("first", "second", "third", "fifth", "tenth")


def compact(result):
    return {key: result[key] for key in ("step", "summary", "weights_sha256")}


def measured_seconds(resource):
    return resource["seconds_including_final_save"] or resource["checkpoint_elapsed_seconds"]


def peak_mib(value):
    return f"{value:.0f}" if value is not None else "—"


def collect(root):
    control = root.parent / "phase3-1"
    paired, learning = {}, {}
    for name in RUNS:
        opponent = name.replace("CNN", "HDDQN")
        runs = {}
        for label, experiment, location in (
            (name, root, root / "evaluation" / name),
            (opponent, control, root / "controls" / opponent),
        ):
            decision = read(experiment / "evaluation" / label / "selection.json")
            curve = [
                compact(read(eval_path(experiment, label, step, "development", 8)))
                for step in MILESTONES
            ]
            result = {}
            for role in ("selected", "end"):
                step = decision[f"{role}_step"]
                file = read(location / f"validation64-{step:07d}.json")
                if file["weights_sha256"] != decision[f"{role}_sha256"]:
                    raise ValueError("published comparison model differs from frozen SHA-256")
                result[role] = compact(file)
            training = read(experiment / label / "complete-1000000.json")
            updates = [row for row in events(experiment / label) if row["kind"] == "update"]
            runs[label] = {
                "validation": result,
                "training": training,
                "stability": stability(
                    curve,
                    result["selected"]["summary"]["median"],
                    result["end"]["summary"]["median"],
                ),
                "threshold_first_saved_step": {
                    str(score): next(
                        (row["step"] for row in curve if row["summary"]["median"] >= score), None
                    )
                    for score in LEVELS
                },
                "optimizer_samples": {
                    "count": len(updates),
                    "loss_median": median(row["loss"] for row in updates),
                    "q_maximum": max(row["q_max"] for row in updates),
                    "gradient_norm_over_10": sum(row["grad_norm"] > 10 for row in updates),
                },
            }
            learning[label] = {
                "development8": curve,
                "updates": updates,
            }
        paired[name] = runs
    return paired, learning


def references(docs):
    previous = read(docs / "results/phase4-0/metrics.json")["historical"]
    values = {name: row["summary"]["median"] for name, row in previous.items()}
    phase41 = read(docs / "results/phase4-1/metrics.json")
    for method in ("ga", "neat"):
        values[method.upper()] = max(
            points["selected"]["summary"]["median"]
            for row in phase41[method].values()
            for points in row["validation"].values()
        )
    phase33 = read(docs / "results/phase3-3/metrics.json")
    values["PER-F"] = max(
        r["summary"]["median"] for r in phase33["runs"]["PER-F"]["splits"]["validation64"]
    )
    values["random_hold"] = read(docs / "results/phase1/validation.json")["agents"]["random_hold"][
        "median"
    ]
    return values


def paired_outcomes(root, paired):
    result = {}
    for name, runs in paired.items():
        result[name] = {}
        opponent = name.replace("CNN", "HDDQN")
        for role in ("selected", "end"):
            a = runs[name]["validation"][role]["step"]
            b = runs[opponent]["validation"][role]["step"]
            pixel = read(eval_path(root, name, a, "validation", 64))
            numeric = read(root / "controls" / opponent / f"validation64-{b:07d}.json")
            if pixel["seeds"] != numeric["seeds"]:
                raise ValueError("paired validation courses differ")
            differences = np.subtract(
                [row["score"] for row in pixel["episodes"]],
                [row["score"] for row in numeric["episodes"]],
            )
            result[name][role] = {
                "wins": int((differences > 0).sum()),
                "ties": int((differences == 0).sum()),
                "losses": int((differences < 0).sum()),
                "median_paired_delta": float(np.median(differences)),
                "mean_paired_delta": float(differences.mean()),
            }
    return result


def figures(path, paired, learning, history, perf, diagnostic, resources):
    path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.23,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def save(fig, filename):
        fig.savefig(path / f"{filename}.png", dpi=150, facecolor="white", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for (label, value), color in zip(paired.items(), COLORS, strict=True):
        for other in value:
            steps = learning[other]["development8"]
            ax.plot(
                [row["step"] for row in steps],
                [row["summary"]["median"] for row in steps],
                "-" if other == label else "--",
                color=color,
                label=other,
            )
    ax.set(
        title="Eight common development courses",
        ylabel="Median score",
        xlabel="Training transitions",
    )
    ax.xaxis.set_major_formatter(EngFormatter())
    ax.legend(ncol=3)
    save(fig, "learning")

    models = {key: row for runs in paired.values() for key, row in runs.items()}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for index, (name, record) in enumerate(models.items()):
        for ax, mode in zip(axes, ("selected", "end"), strict=True):
            summary = record["validation"][mode]["summary"]
            c = "#197A92" if name.startswith("CNN") else "#778394"
            ax.plot([summary["q1"], summary["q3"]], [index, index], color=c, linewidth=4)
            ax.scatter(summary["median"], index, color=c, zorder=3)
    for ax, label in zip(axes, ("Selected", "Final"), strict=True):
        ax.set(
            title=f"{label} validation policy",
            xlabel="Median and IQR",
            yticks=range(len(models)),
            yticklabels=list(models),
        )
        ax.invert_yaxis()
    save(fig, "validation")

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, key, label in zip(
        axes,
        ("drawdown", "retention", "auc_mean_score"),
        ("Max drawdown", "Final / selected", "Time-normalized AUC"),
        strict=True,
    ):
        ax.bar(
            list(models), [row["stability"][key] or 0 for row in models.values()], color="#197A92"
        )
        ax.set_title(label)
        ax.tick_params(axis="x", labelrotation=50)
    save(fig, "stability")

    chosen = {name: row["validation"]["selected"]["summary"] for name, row in models.items()}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), layout="constrained")
    for name, summary in chosen.items():
        axes[0].plot(
            (1, 2, 3, 5, 10), [summary[f"{p}_pass_rate"] for p in PASS], marker=".", label=name
        )
    axes[0].set(title="Consecutive obstacles", xlabel="Number passed", ylabel="Fraction of courses")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].bar(list(chosen), [r["bird_band_rate"] for r in chosen.values()], color="#197A92")
    axes[1].set(title="Reached speed 8.5", ylabel="Fraction of courses")
    axes[2].bar(list(chosen), [r["high_speed_seconds"] for r in chosen.values()], color="#197A92")
    axes[2].set(title="Survival at speed 8.5+", ylabel="Total seconds")
    for ax in axes[1:]:
        ax.tick_params(axis="x", labelrotation=55)
    save(fig, "avoidance")

    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    array = np.array(
        [[s["obstacles"][k]["pass_rate_resolved"] for k in KINDS] for s in chosen.values()],
        dtype=float,
    )
    panel = ax.imshow(np.ma.masked_invalid(array), aspect="auto", vmin=0, vmax=1, cmap="YlGnBu")
    for i, summary in enumerate(chosen.values()):
        for j, key in enumerate(KINDS):
            r = summary["obstacles"][key]
            total = r["passed"] + r["estimated_collisions"]
            ax.text(
                j,
                i,
                f"{r['passed']}/{total}" if total else "—",
                ha="center",
                va="center",
                color="white" if array[i, j] > 0.7 else "#111c28",
            )
    fig.colorbar(panel, ax=ax, label="Resolved pass rate")
    ax.set(
        yticks=range(len(chosen)),
        yticklabels=list(chosen),
        xticks=(0, 1, 2),
        xticklabels=("Small cactus", "Large cactus", "Pterodactyl"),
        title="Obstacle encounters",
    )
    ax.grid(False)
    save(fig, "obstacles")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), layout="constrained")
    for name, color in zip(RUNS, COLORS, strict=True):
        for label, style in ((name, "-"), (name.replace("CNN", "HDDQN"), "--")):
            updates = learning[label]["updates"]
            x = [u["step"] for u in updates]
            for ax, key in zip(axes, ("loss", "q_mean"), strict=True):
                ax.plot(
                    x,
                    [u[key] for u in updates],
                    style,
                    linewidth=0.8,
                    alpha=0.68,
                    color=color,
                    label=label,
                )
                ax.xaxis.set_major_formatter(EngFormatter())
    axes[0].set(ylabel="Huber loss", yscale="log")
    axes[1].set(ylabel="Mean Q", xlabel="Training transitions")
    axes[0].legend(ncol=3)
    save(fig, "optimization")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    conditions = ("approach", "jump", "duck", "night_before", "night_after")
    for ax, name in zip(axes, RUNS, strict=True):
        available = diagnostic[name]["frames"]
        for condition in conditions:
            if condition in available:
                layers = available[condition]["layers"]
                ax.plot(
                    range(3),
                    [layers[f"conv{i}"]["nonzero_fraction"] for i in (1, 2, 3)],
                    marker=".",
                    label=condition,
                )
        ax.set(title=name, xticks=range(3), xticklabels=("Conv 1", "Conv 2", "Conv 3"), ylim=(0, 1))
    axes[0].set_ylabel("Positive activation fraction")
    axes[-1].legend(fontsize=8)
    save(fig, "features")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    y = np.arange(len(chosen))
    axes[0].barh(y, [row["night_seconds"] for row in chosen.values()], color="#6048A2")
    axes[0].set(
        yticks=y, yticklabels=list(chosen), title="Natural night exposure", xlabel="Total seconds"
    )
    for offset, period, color in ((-0.16, "day", "#197A92"), (0.16, "night", "#6048A2")):
        rates = np.array([r[f"{period}_collisions_per_minute"] for r in chosen.values()], float)
        axes[1].barh(y + offset, rates, height=0.3, color=color, label=period.title())
        for i, rate in enumerate(rates):
            if np.isnan(rate):
                axes[1].annotate("n/a", (0, y[i] + offset), fontsize=7, va="center")
    axes[1].set(
        yticks=y,
        yticklabels=list(chosen),
        title="Collisions by lighting",
        xlabel="Per minute exposed",
    )
    axes[1].legend(fontsize=8)
    for name, color in zip(RUNS, COLORS, strict=True):
        frames = diagnostic[name]["frames"]
        a, b = frames["night_before"]["q"], frames["night_after"]["q"]
        axes[2].plot((0, 1, 2), np.subtract(b, a), marker="o", label=name, color=color)
    axes[2].set(
        xticks=(0, 1, 2), xticklabels=("NOOP", "JUMP", "DUCK"), title="Q change at native inversion"
    )
    axes[2].legend(fontsize=8)
    save(fig, "day-night")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for actor, device in (("cpu", "cpu"), ("cpu", "cuda"), ("cuda", "cuda")):
        axes[0].plot(
            [1, 2, 4],
            [perf["runs"][f"{actor}-{device}-{n}"]["steps_per_second"] for n in (1, 2, 4)],
            marker="o",
            label=f"{actor} actor / {device} learner",
        )
    axes[0].set(title="End-to-end benchmark", xlabel="Chrome environments", ylabel="Transitions/s")
    axes[0].legend(fontsize=8)
    measured = perf["selected"]["timings_ms"]
    keys = (
        "native_step_ms",
        "canvas_ms",
        "cdp_ms",
        "decode_ms",
        "replay_sample",
        "transfer",
        "update_including_sync_ms",
    )
    axes[1].barh(
        [
            "Step",
            "Capture + encode",
            "CDP overall",
            "Decode",
            "Replay sample",
            "Transfer",
            "Update",
        ],
        [measured[key] for key in keys],
        color="#197A92",
    )
    axes[1].set(title="Selected setup (CDP includes native work)", xlabel="Milliseconds")
    save(fig, "performance")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    axes[0].bar(
        list(resources),
        [v["storage"]["stored_frame_bytes"] / 1024**2 for v in resources.values()],
        color="#197A92",
        label="resident ring contents",
    )
    axes[0].bar(
        list(resources),
        [v["storage"]["retained_bytes"] / 1024**2 for v in resources.values()],
        bottom=[v["storage"]["stored_frame_bytes"] / 1024**2 for v in resources.values()],
        color="#AB523A",
        label="protected frames",
    )
    axes[0].set(title="Single-frame replay", ylabel="Stored images (MiB)")
    axes[0].legend(fontsize=8)
    axes[1].bar(
        list(resources),
        [models[n]["training"]["step"] / measured_seconds(v) for n, v in resources.items()],
        color="#197A92",
    )
    axes[1].set(title="Main training, including final saves", ylabel="Transitions/s")
    save(fig, "storage-throughput")

    compares = {**history, **{n: r["median"] for n, r in chosen.items() if n.startswith("CNN")}}
    ranked = sorted(compares.items(), key=lambda item: item[1])
    fig, ax = plt.subplots(figsize=(9, 6.5), layout="constrained")
    ax.barh(
        [n for n, _ in ranked],
        [v for _, v in ranked],
        color=["#197A92" if n.startswith("CNN") else "#778394" for n, _ in ranked],
    )
    ax.set(title="Historical validation medians", xlabel="Game score (log axis)", xscale="log")
    save(fig, "historical")


def write_report(root, docs, paired, outcome, history, perf, diagnostic, resource, audit):
    sm = read(root / "smoke.json")
    pilot = read(root / "pilot.json")
    pilot_resource = read(root / "pilot/resources-0050000.json")
    tested = read(root / "verification.json")
    browser = read(root / RUNS[0] / "manifest.json")["browser"]
    evaluated = read(root / "evaluated.json")
    pixel = read(root / "native.json")
    bird = read(root / "native-low-bird.json")
    growth = read(root / "growth/index.json")
    stories = {row["directory"]: row for run in growth.values() for row in run.values()}
    training, validation, matches, shape = [], [], [], []
    for name, runs in paired.items():
        opponent = name.replace("CNN", "HDDQN")
        row = runs[name]["training"]
        r = resource[name]
        secs = measured_seconds(r)
        main = r["resources"].get("process_tree_rss_mib", {}).get("max")
        training.append(
            f"| {name} | {row['step']:,} | {row['updates']:,} | {secs / 60:.2f} | "
            f"{row['step'] / secs:.1f} | {peak_mib(main)} | {peak_mib(r['cuda_peak_mib'])} |"
        )
        control = runs[opponent]["training"]
        training.append(
            f"| {opponent} | {control['step']:,} | {control['updates']:,} | "
            f"{control['seconds'] / 60:.2f} | {control['step'] / control['seconds']:.1f} | — | — |"
        )
        for label in (name, opponent):
            for role, suffix in (("selected", "選択"), ("end", "最終")):
                point = runs[label]["validation"][role]
                s = point["summary"]
                validation.append(
                    f"| {label} {suffix} | {point['step']:,} | {s['median']:.1f} | {s['iqr']:.2f} | "
                    f"{s['mean']:.1f} / {s['max']:,} | {s['mean_survival_s']:.2f} | "
                    f"{s['maximum_speed_rate']:.1%} / {s['limit_rate']:.1%} |"
                )
        for role, suffix in (("selected", "選択"), ("end", "最終")):
            a = runs[name]["validation"][role]["summary"]["median"]
            b = runs[opponent]["validation"][role]["summary"]["median"]
            match = outcome[name][role]
            matches.append(
                f"| {name} / {opponent} | {suffix} | {a - b:+.1f} | "
                f"{match['wins']} / {match['ties']} / {match['losses']} | "
                f"{match['median_paired_delta']:+.1f} |"
            )
        for label in (name, opponent):
            s = runs[label]["validation"]["selected"]["summary"]
            stab = runs[label]["stability"]
            retention = stab["retention"]
            retention_display = f"{retention:.1%}" if retention is not None else "—"
            shape.append(
                f"| {label} | {' / '.join(f'{s[k + "_pass_rate"]:.1%}' for k in PASS)} | "
                f"{s['bird_encounters']} | {s['bird_band_rate']:.1%} / {s['high_speed_seconds']:.1f} | "
                f"{stab['drawdown']:.1%} | {retention_display} | {stab['auc_mean_score']:.1f} |"
            )
    best_name, best = max(
        ((name, data[name]["validation"]["selected"]) for name, data in paired.items()),
        key=lambda item: item[1]["summary"]["median"],
    )
    best_s = best["summary"]
    top_speed = max(
        runs[name]["validation"][role]["summary"]["maximum_speed_rate"]
        for name, runs in paired.items()
        for role in ("selected", "end")
    )
    benchmark = []
    for key, row in perf["runs"].items():
        memory = row["resources"]["process_tree_rss_mib"]["max"]
        benchmark.append(
            f"| {key} | {row['steps_per_second']:.1f} | {memory:.0f} | {row['cuda_peak_mib']:.1f} | "
            f"{row['timings_ms']['update_including_sync_ms']:.2f} |"
        )
    night = any(
        row["provenance"]["night_after"]["stage"] == "native_fixture_obstacles_disabled"
        for row in diagnostic.values()
    )
    references_text = "、".join(f"{label} {score:,.1f}点" for label, score in history.items())
    capabilities = ", ".join(pixel["conditions"])
    gpu_median = []
    monitor = root / "gpu-samples.jsonl"
    if monitor.exists():
        with monitor.open(encoding="utf-8") as stream:
            snapshots = [json.loads(line) for line in stream]
        for name in RUNS:
            samples = [row for row in snapshots if row["run"] == name]
            if samples:
                gpu_median.append(
                    f"{name} {median(row['utilization_pct'] for row in samples):.0f}%"
                )
    gpu_line = "、".join(gpu_median) if gpu_median else "時系列の該当サンプルなし"
    pilot_rss = peak_mib(pilot_resource["resources"].get("process_tree_rss_mib", {}).get("max"))
    recovered_times = [n for n, r in resource.items() if r["seconds_including_final_save"] is None]
    recovery = (
        f"{'、'.join(recovered_times)}の時間は、復元した最終チェックポイントの保存直前までの記録。"
        if recovered_times
        else "CNNは最終チェックポイントの保存と照合を含む。"
    )
    text = f"""# Phase 5 画像認識型Double DQN 実測報告

公式Chromeの画面を入力するCNN-D/E/Fを各100万遷移、各247,500更新まで実行した。開発32シードでモデルを凍結した後、検証64シード上の最高選択中央値は **{best_name} の {best_s["median"]:.1f}点**。最終128シードの実行は **{evaluated["final_evaluation_count"]}件**。

## 画像取得、構造、Replay

Chrome内で1 tickの進行、Canvasの合成、3×3整数面積平均を1回のCDP要求で実行した。600×150の表示を200×50のグレースケールに縮小し、同値画素の連長をバイト列にして転送した。従来PNGの前処理と {pixel["matched_ticks"]} tickの通常プレイ全体および追加条件を照合し、最大画素差は {pixel["maximum_abs_pixel_difference"]}。検査した表示は {capabilities}。診断用の低空鳥・夜間のfixtureは独立したブラウザで実施した。

低空プテラノドンは障害物描画が有効な状態で再取得した。縮小後の鳥の領域に {bird["dark_pixels"]} 個の暗い画素があり、PNG前処理との最大画素差は {bird["maximum_abs_pixel_difference"]}。元画像と縮小画像を `outputs/phase5/native-evidence/` に保存した。

CNNは4×50×200、3つのConv・ReLU、3,680から64の全結合と3行動Q値。パラメータは251,283。過去12・8・4 tickと現在の画像を古い順に入力した。数値観測、速度、画面外の情報はWarm-up照合と診断だけに用いた。 [実験仕様](CNN_ARCHITECTURE.md)

Replayのフレーム本体は200,000枚・2.0 GBのDドライブメモリマップ。終端画面、reset画面、参照中の上書き対象は欠損しないよう別に管理した。50,000遷移のパイロットでは {pilot_resource["storage"]["retained_frames"]:,} 枚を追加保持し、最大RSSは {pilot_rss} MiB、公式Chromeと学習を含む実効速度は {pilot["step"] / measured_seconds(pilot_resource):.1f} 遷移/秒だった。

## 実行構成

Windows、Core i9-12900K、RAM {tested["machine"]["ram_gib"]:.2f} GiB、PyTorch 2.8.0+cu128、RTX 4060、ドライバ {perf["selected"]["gpu"]["driver"]}。公式ブラウザは `{browser["product"]}`、リビジョン `{browser["revision"]}`。1・2・4環境を評価し、数値HDDQNと同じ2環境の中で最速の{perf["selected"]["actor"]}推論＋{perf["selected"]["learner"]}学習を使用した。GPU推論ではオンラインNNを共有し、更新後の別コピー同期は発生しない。CPU actorの計測では毎更新同期を行った。

| actor–learner–環境数 | 遷移/秒 | 最大RSS MiB | CUDA割当ピーク MiB | 更新中央値 ms |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(benchmark)}

従来PNGの取得・前処理は {perf["capture"]["png"]["steps_per_second"]:.1f} 遷移/秒、統合取得と連長復元は {perf["capture"]["gray_rle"]["steps_per_second"]:.1f} 遷移/秒。この比較は環境処理のみ。本学習中のGPU利用率スナップショット中央値は {gpu_line}。

## スモーク、対応照合、本学習

スモークは {sm["progress"]["step"]:,} 遷移・{sm["progress"]["updates"]:,} 更新。{sm["restored_at"]:,} 遷移で保存・再開し、活性とgreedy行動のリプレイを照合した。初期重みからの最大変化は {sm["weight_max_difference"]:.6f}。パイロットは {pilot["step"]:,} 遷移・{pilot["updates"]:,} 更新で終了し、その重みは本学習に使っていない。

全3系統のWarm-up 10,000遷移で、HDDQNのアーカイブとの観測・行動・報酬・終了フラグ・探索保持記録、および独立数値再生とのネイティブ全tick状態を照合した。初回の照合では診断用リングが10,000件ちょうどで巡回したため検査を停止した。診断リングの容量を1件増やし、更新前の初期チェックポイントから同じWarm-upを再現して照合した。

| 系統 | 遷移 | 更新 | 今回完了区間の分 | 遷移/秒 | 最大RSS MiB | CUDA割当ピーク MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(training)}

数値HDDQNの時間はPhase 3.1のアーカイブに記録された実測値。{recovery}

## 数値HDDQNとの検証64シード比較

同じ14保存点の開発8、主要4点と開発8最上位の開発32を評価した。中央値、平均、早い遷移数で選び、全系統を凍結してから検証 {evaluated["validation_episodes"]} 走行を実行した。学習用の長さ、乱数割当、Optimizerを揃え、観測とNN構造を変えた方式全体の比較。

| モデル | 採用遷移 | 中央値 | IQR | 平均／最大 | 平均生存秒 | 最高速度率／上限率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(validation)}

| 対応系統 | モデル | 中央値の差 | 共通シードで勝／同／負 | シード内の差の中央値 |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(matches)}

| 選択モデル | 1・2・3・5・10連続通過率 | 鳥遭遇 | 8.5帯到達率／累積秒 | 最大ドローダウン | 最終維持率 | 時間正規化AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(shape)}

ドローダウン、時間正規化AUC、目標到達遷移は開発8の保存点から算出し、最終維持率は最終と選択の検証中央値の比。鳥の高度別通過率と推定衝突数は、決着がない高度を欠損としてJSONへ記録した。

歴代の検証中央値は {references_text}。各方式の学習時間、パラメータ数、計算量は異なる。

最高のCNN検証中央値と各目標の差は、Random 42点に対して {best_s["median"] - 42:+.1f}、固定GA 75点に対して {best_s["median"] - 75:+.1f}、500点に対して {best_s["median"] - 500:+.1f}、HDDQN 661点に対して {best_s["median"] - 661:+.1f}、PER 863.5点に対して {best_s["median"] - 863.5:+.1f}、1,000点に対して {best_s["median"] - 1000:+.1f}。CNNの選択・最終モデルでの最高速度到達率の最大値は {top_speed:.1%}。

## 画像診断と素材

{len(stories)}件・計 {sum(r["png_frames"] for r in stories.values()):,} 枚のネイティブ60 fps PNG連番を保存し、画像スタック、Conv 1・2・3、FC64、Q値、greedy候補、実行行動、探索保持、ゲーム状態を再計算した。各系統の代表フレームで特徴マップ、活性分布、固定領域をマスクしたQ変化と時間順を反転した結果を保存した。{"自然な夜切替を含まない例は、障害物生成を止めた別の公式Chrome走行の切替前後で診断した。" if night else "夜間の診断は選択リプレイ中に観測した切替前後を使用した。"} 活性の変化は特定物体の認識を単独で証明しない。

動画素材と画像付き特徴マップは `outputs/phase5/growth/` と `outputs/phase5/diagnostics/`。公開図は各系統の凍結済み選択モデルで各条件の画像を評価した結果。 [代表リプレイ一覧](results/phase5/replays.json) · [診断フレームの活性統計](results/phase5/feature-diagnostics.json)

昼夜別の衝突数は各明暗状態の累積滞在時間で割って比較した。夜に到達しなかった方策の夜間値は欠損。夜間の評価には到達できた走行だけが含まれ、切り替わる頃の速度や障害物も結果に影響する。

## 保全、テスト、成果物

- 新規チェックポイントは {audit["new_count"]}件、{audit["new_bytes"] / 1024**3:.2f} GiB。既存 {audit["previous_count"]:,} 件のSHA-256、既存 {audit["previous_files"]:,} ファイルのパス・サイズ・更新日時を照合した。 [チェックポイント一覧](results/phase5/checkpoints.json)
- {tested["pytest"]}。公式Chrome・Chromium上流比較、Ruff、`pip check` を実行した。
- [学習曲線](images/phase5/learning.png) · [選択・最終](images/phase5/validation.png) · [安定性](images/phase5/stability.png) · [連続回避・高速帯](images/phase5/avoidance.png) · [障害物通過](images/phase5/obstacles.png) · [Q値とLoss](images/phase5/optimization.png)
- [特徴マップ活性](images/phase5/features.png) · [昼夜](images/phase5/day-night.png) · [CPU/GPU・画像処理](images/phase5/performance.png) · [Replayメモリ・学習速度](images/phase5/storage-throughput.png) · [歴代比較](images/phase5/historical.png) · [集計](results/phase5/metrics.json)

## Phase 6の推奨事項

各方式の選択・最終候補を世代と遷移数で固定し、共通予算と独立評価シードで比較する。ゲーム内遷移数に加え、実時間、保存容量、速度帯ごとの遭遇数を報告する。最終128シードは候補と設定をすべて凍結した後に評価する。
"""
    atomic_text(docs / "PHASE_5_REPORT.md", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase5"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args()
    root, docs = args.root, args.docs
    paired, learning = collect(root)
    outcomes = paired_outcomes(root, paired)
    archive = references(docs)
    performance = read(root / "performance.json")
    diagnostics = read(root / "diagnostics/summary.json")
    resource = {name: read(root / name / "resources-1000000.json") for name in RUNS}
    audit = read(root / "audit.json")
    figures(docs / "images/phase5", paired, learning, archive, performance, diagnostics, resource)
    results = docs / "results/phase5"
    save_json(
        results / "metrics.json",
        {
            "main": paired,
            "paired_wins": outcomes,
            "historical": archive,
            "resources": resource,
            "evaluation": read(root / "evaluated.json"),
            "warmup": {name: read(root / name / "warmup-proof.json") for name in RUNS},
        },
    )
    save_json(
        results / "learning.json",
        {
            name: {
                "development8": run["development8"],
                "updates": [
                    {k: r[k] for k in ("step", "loss", "q_mean", "q_max", "grad_norm")}
                    for r in run["updates"]
                ],
            }
            for name, run in learning.items()
        },
    )
    save_json(results / "checkpoints.json", read(root / "checkpoint-inventory.json"))
    save_json(results / "replays.json", read(root / "growth/index.json"))
    save_json(
        results / "feature-diagnostics.json",
        {
            name: {key: row[key] for key in ("frames", "provenance")}
            for name, row in diagnostics.items()
        },
    )
    for label in (
        "performance",
        "audit",
        "native",
        "native-low-bird",
        "pilot",
        "smoke",
        "verification",
    ):
        save_json(results / f"{label}.json", read(root / f"{label}.json"))
    write_report(root, docs, paired, outcomes, archive, performance, diagnostics, resource, audit)


if __name__ == "__main__":
    main()

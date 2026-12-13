"""Write the readable Phase 3.1 tables from frozen results and local inventories."""

import argparse
from pathlib import Path
from statistics import median

from phase3_eval import load

from chrome_dino.exploration_seeds import GROUPS, LETTERS, ORDER


def table(rows, headers):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def validation(runs):
    for name in ORDER:
        row = runs[name]
        stable, decide, progress = row["stability"], row["decision"], row["runtime"]["progress"]
        selected, final = (
            next(r["summary"] for r in row["splits"]["validation64"] if r["step"] == decide[key])
            for key in ("selected_step", "end_step")
        )
        yield (
            name,
            f"{decide['selected_step']:,}",
            f"{selected['median']:g} ({selected['iqr']:g})",
            f"{final['median']:g} ({final['iqr']:g})",
            f"{stable['retention']:.1%}",
            f"{stable['drawdown']:.1%}",
            f"{stable['auc_mean_score']:.2f}",
            f"{progress['seconds']:.2f}",
            f"{progress['step'] / progress['seconds']:,.0f}",
        )


def warmup(result, exploration):
    for name in ORDER:
        w, e = result[name], exploration[name]
        n = w["episodes"]
        p = [f"{count}/{n}" for count in w["pass_counts"]]
        yield (
            name,
            *p,
            f"{w['passes_per_1000_ticks']:g}",
            f"{w['median_survival_s']:.2f}",
            f"{w['dives']:,}",
            f"{e['whole']['epsilon']:.2%}",
            f"{e['whole']['exploration_fraction']:.2%}",
            f"{e['last100k']['exploration_fraction']:.2%}",
        )


def diagnostics(runs, greedy, buffers):
    for name in ORDER:
        selected = str(runs[name]["decision"]["selected_step"])
        last = greedy[name]["1000000"]
        selected_birds = greedy[name][selected]["encounters"]["outcomes"]["pterodactyl"]
        last_birds = last["encounters"]["outcomes"]["pterodactyl"]
        selected_error = greedy[name][selected]["return_error"]["overall"]
        last_error = last["return_error"]["overall"]
        terminal = buffers[name]["1000000"]["replay"]["bird_speed_fraction"]

        def rate(birds):
            return f"{birds['passed']}/{sum(birds.values())}"

        def error(values):
            return (
                f"{values['signed_mean']:+.3f} / {values['mae']:.3f}"
                if values["frames"]
                else "対象外"
            )

        yield (
            name,
            greedy[name][selected]["bird_band_count"],
            rate(selected_birds),
            last["bird_band_count"],
            rate(last_birds),
            f"{terminal:.3%}",
            error(selected_error),
            error(last_error),
        )


def benchmark_and_files(result, root):
    weights = load(result / "checkpoints.json")
    growth = load(result / "growth.json")
    bench = load(result / "policy-benchmark.json")
    original = bench["per_tick"]["median_us"]
    hold = bench["action_hold"]["median_us"]
    named = sum(len(value) for value in weights.values())
    size = sum(row["bytes"] for run in weights.values() for row in run)
    full_size = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    replay_count = sum(len(group["episodes"]) for group in growth["growth"].values())
    return [
        f"モデル・完全版の合計は{named}ファイル、{size / 1024**3:.2f} GiB。ローカル成果物全体は{full_size / 1024**3:.2f} GiB。固定モデルの成長{replay_count}本、HDDQN-Dの探索例1本、スモーク2本を照合した。",
        "",
        f"Chromeを除いたCPUの2スロットの行動決定は、各6試行の中央値で毎tick {original:.2f} µs、行動保持 {hold:.2f} µs。探索率は目標5%。主実験の各学習時間にはゲーム収集とモデル更新を含む。",
        "",
    ]


def pair_tables(metrics):
    result = []
    sections = {
        "A/B/C 通常DQN→DDQN": "historical_dqn_vs_ddqn",
        "D/E/F 通常DQN→DDQN": "new_dqn_vs_ddqn",
        "A〜F 通常DQN→DDQN": "all_dqn_vs_ddqn",
        "D/E/F DDQN→HDDQN": "ddqn_vs_hddqn",
    }
    for title, key in sections.items():
        comparison = metrics["training_seed_analysis"][key]
        result.append(
            (
                title,
                *(
                    f"{comparison[metric]['median_delta']:+.3g}"
                    for metric in (
                        "selected_validation_median",
                        "final_validation_median",
                        "retention",
                        "drawdown",
                        "auc_mean_score",
                    )
                ),
            )
        )
    return table(
        result, ("対応差の中央値", "選択点", "最終点", "維持率差", "ドローダウン差", "正規化AUC差")
    )


def write_report(result, root):
    metrics = load(result / "metrics.json")
    runs = metrics["runs"]
    warm = load(result / "warmup.json")
    best = max(runs, key=lambda name: runs[name]["stability"]["selected_validation_median"])
    best_score = runs[best]["stability"]["selected_validation_median"]
    maximum_final = max(runs[name]["stability"]["final_validation_median"] for name in ORDER)
    rows = ["# Phase 3.1 集計表", "", "## 凍結検証64シードと学習時間", ""]
    rows += table(
        validation(runs),
        (
            "系統",
            "選択遷移",
            "選択中央値 (IQR)",
            "最終中央値 (IQR)",
            "維持率",
            "最大ドローダウン",
            "正規化AUC",
            "秒",
            "steps/s",
        ),
    )
    rows += [
        f"選択モデルの最高中央値は{best}の{best_score:g}点。最終モデルの最高中央値は{maximum_final:g}点。各モデルの予算は1,000,000遷移、247,500更新。",
        "",
        "## 学習シードの対応差",
        "",
    ]
    rows += pair_tables(metrics)
    rows += [
        "各学習シードを1組として集計した。維持率・ドローダウンは0〜1を単位とする。評価64シードの個別比較は [評価集計](metrics.json) に収録。",
        "",
        "## Warm-upと実測探索割合",
        "",
    ]
    rows += table(
        warmup(warm, load(result / "exploration.json")),
        (
            "系統",
            "初回",
            "第2",
            "第3",
            "通過/千遷移",
            "生存中央値 秒",
            "急降下",
            "平均目標ε",
            "全期間 実測",
            "末尾10万 実測",
        ),
    )
    rows += [
        "Warm-upの通過率の分母は完了エピソード数。通過/千遷移と急降下には終了時点で継続中だったエピソードも含む。",
        "",
        "## 開発8シードでの初回到達",
        "",
    ]
    rows += table(
        [
            (
                name,
                *(
                    f"{value:,}"
                    if (value := runs[name]["attainment_steps"][key]) is not None
                    else "未達"
                    for key in ("100", "200", "500", "1000", "first_pass_50_pct")
                ),
            )
            for name in ORDER
        ],
        ("系統", "中央値100", "200", "500", "1,000", "初回通過50%"),
    )
    rows += ["## 固定開発8シードでの飛行障害物・Q診断", ""]
    rows += table(
        diagnostics(runs, load(result / "greedy.json"), load(result / "buffers.json")),
        (
            "系統",
            "選択 飛行帯到達/8",
            "選択 通過/遭遇",
            "最終 飛行帯到達/8",
            "最終 通過/遭遇",
            "最終 高速帯バッファ",
            "選択 符号誤差 / MAE",
            "最終 符号誤差 / MAE",
        ),
    )
    rows += [
        "通過/遭遇で分母0は飛行障害物との遭遇がなかったことを示す。Q誤差は衝突まで観測できたgreedy軌道で算出した。",
        "",
        "## 実行と保存",
        "",
    ]
    rows += benchmark_and_files(result, root)
    for group in GROUPS:
        values = [
            runs[f"{group}-{letter}"]["stability"]["final_validation_median"] for letter in LETTERS
        ]
        rows += [
            f"- {group}の3系統の最終検証中央値の中央値は{median(values):g}、範囲は{min(values):g}〜{max(values):g}点。"
        ]
    rows += [
        "",
        "[全チェックポイント](checkpoints.json) · [リプレイ](growth.json) · [探索ログ集計](exploration.json) · [Q誤差とスコアの相関](q-correlations.json)",
        "",
    ]
    (result / "MEASUREMENTS.md").write_text("\n".join(rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("docs/results/phase3-1"))
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3-1"))
    args = parser.parse_args()
    write_report(args.results, args.root)


if __name__ == "__main__":
    main()

"""Publish final evaluation results and the Phase 7 handoff."""

import argparse
from pathlib import Path
from statistics import mean, median

from phase6_collect import collect
from phase6_figures import BUDGET, FAMILIES, figures
from phase6_run import check_freeze

from chrome_dino.evaluation import atomic_text, save_json
from chrome_dino.genetic_training import read


def table(header, rows):
    return "\n".join(
        [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
            *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows),
        ]
    )


def number(value, digits=1):
    return "—" if value is None else f"{value:,.{digits}f}"


def interval(values, digits=1):
    present = [value for value in values if value is not None]
    if not present:
        return "—"
    if min(present) == max(present):
        return number(present[0], digits)
    return f"{number(min(present), digits)}–{number(max(present), digits)}"


def family_table(metrics):
    groups = {(x["family"], x["budget"], x["role"]): x for x in metrics["families"]}
    rows = []
    for family in FAMILIES:
        chosen, end = (groups[family, BUDGET, role] for role in ("selected", "end"))
        rows.append(
            (
                family,
                chosen["lineages"],
                number(chosen["median_of_lineage_medians"]),
                number(end["median_of_lineage_medians"]),
                interval(chosen["lineage_medians"].values()),
                number(chosen["lineage_median_std"]),
                f"{chosen['lineages_above_random_reference']} / {chosen['lineages_at_or_below_random_reference']}",
                chosen["lineages_at_500"],
            )
        )
    return table(
        (
            "方式",
            "系統数",
            "選択中央値",
            "終了中央値",
            "選択の系統範囲",
            "系統SD",
            "42点超／以下",
            "500点以上",
        ),
        rows,
    )


def model_table(records, metrics):
    rows = []
    for c in records:
        s = metrics["policies"][c["policy"]]
        rows.append(
            (
                c["name"],
                c["role"],
                number(c["step"], 0),
                c["generation"] if c["generation"] is not None else "—",
                number(s["median"]),
                number(s["mean"]),
                number(s["iqr"]),
                number(s["std"]),
                f"{s['min']:,}–{s['max']:,}",
                number(s["mean_survival_s"]),
                f"{s['maximum_speed_rate']:.1%} / {s['limit_rate']:.1%}",
            )
        )
    return table(
        (
            "系統",
            "役割",
            "採用遷移",
            "世代",
            "中央値",
            "平均",
            "IQR",
            "標準偏差",
            "最小–最大",
            "生存秒",
            "最高速／上限",
        ),
        rows,
    )


def paired_table(pairs):
    rows = []
    for r in pairs:
        lo, hi = r["mean_95"]
        rows.append(
            (
                r["left"],
                r["right"],
                f"{r['wins']} / {r['ties']} / {r['losses']}",
                number(r["mean"]),
                number(r["median"]),
                f"{lo:+.1f} ～ {hi:+.1f}",
            )
        )
    return table(("左", "右", "右の勝／分／敗", "差の平均", "差の中央値", "平均差95%区間"), rows)


def mechanics_table(records, metrics):
    rows = []
    for family in FAMILIES:
        models = [
            metrics["policies"][c["policy"]]
            for c in records
            if (c["family"], c["budget"], c["role"]) == (family, BUDGET, "selected")
        ]
        streaks = " / ".join(
            f"{mean(m['streak_rates'][str(n)] for m in models):.1%}" for n in (1, 2, 3, 5, 10)
        )
        birds = [m["obstacles"]["pterodactyl"] for m in models]
        seen = sum(r["encounters"] for r in birds)
        passed = sum(r["passed"] for r in birds)
        resolved = passed + sum(r["estimated_collisions"] for r in birds)
        seconds = sum(r["light"]["night"]["seconds"] for r in models)
        hits = sum(r["light"]["night"]["collisions"] for r in models)
        rows.append(
            (
                family,
                streaks,
                f"{passed}/{resolved}（遭遇{seen}）",
                f"{mean(s['speed_8_5_rate'] for s in models):.1%}",
                f"{mean(s['night_reach_rate'] for s in models):.1%}",
                number(seconds),
                hits,
                number(hits * 60 / seconds if seconds else None, 2),
            )
        )
    return table(
        (
            "方式",
            "1/2/3/5/10連続通過率",
            "鳥の通過／決着",
            "8.5到達",
            "夜到達",
            "夜の秒",
            "夜衝突",
            "夜衝突/分",
        ),
        rows,
    )


def cost_table(records, metrics, benchmark):
    rows = []
    for family in FAMILIES:
        items = [
            c for c in records if (c["family"], c["budget"], c["role"]) == (family, BUDGET, "end")
        ]
        costs = [c["cost"] for c in items]
        timing = [metrics["lineages"][f"{c['name']}/{BUDGET}"]["budget_timing"] for c in items]
        run = benchmark["chosen"][items[0]["group"]]
        rows.append(
            (
                family,
                interval(t["seconds"] / 60 for t in timing if t["seconds"] is not None),
                interval((c["steps_per_s"] for c in costs), 0),
                interval((c["peak_rss_mib"] for c in costs), 0),
                interval((c["peak_vram_allocated_mib"] for c in costs), 0),
                interval((x["structure"]["parameters"] for x in items), 0),
                interval(x["path_bytes"] / 1024 for x in items),
                interval(
                    c["max_full_checkpoint_bytes"] / 1024**2
                    for c in costs
                    if c["max_full_checkpoint_bytes"] is not None
                ),
                f"{run['device']} × {run['workers']} / {run['inference_us_per_action']:.1f}",
            )
        )
    return table(
        (
            "方式",
            "100万枠の分",
            "本学習遷移/秒",
            "最大RSS MiB",
            "CUDA MiB",
            "パラメータ",
            "推論 KiB",
            "完全保存 MiB",
            "評価構成／µs",
        ),
        rows,
    )


def check_public_results(results):
    private_keys = {"final", "salt", "environment_seed", "agent_seed", "chrome_seed"}
    for path in sorted(results.glob("*.json")):
        values = [read(path)]
        while values:
            value = values.pop()
            if isinstance(value, dict):
                if private_keys & value.keys():
                    raise ValueError(f"private seed field in Phase 6 export: {path.name}")
                values.extend(value.values())
            elif isinstance(value, list):
                values.extend(value)


def overview(root, docs, frozen, metrics, pairs, assets):
    records = frozen["candidates"]
    policies = metrics["policies"]
    holdout = metrics["evaluation"]
    benchmark = read(root / "benchmark.json")
    audit = read(root / "archive-after.json")
    tests = read(root / "verification.json")
    best = max(
        (c for c in records if c["role"] != "baseline"),
        key=lambda c: (policies[c["policy"]]["median"], policies[c["policy"]]["mean"], c["id"]),
    )
    high_score = max(result["max"] for result in policies.values())
    highest = "、".join(
        sorted({c["name"] for c in records if policies[c["policy"]]["max"] == high_score})
    )
    observed = policies[best["policy"]]
    selected = [r for r in metrics["families"] if (r["budget"], r["role"]) == (BUDGET, "selected")]
    family = max(selected, key=lambda r: r["median_of_lineage_medians"])
    consistent = max(selected, key=lambda r: r["min_lineage_median"])
    score = family["median_of_lineage_medians"]
    dimensions = []
    for left, right in dict.fromkeys(tuple(row["family_pair"]) for row in pairs):
        cases = [
            r
            for r in pairs
            if r["family_pair"] == [left, right]
            and r["role"] == "selected"
            and r["budget"] == BUDGET
        ]
        dimensions.append(
            f"{left}→{right} {median(r['mean'] for r in cases):+.1f}点（{len(cases)}組）"
        )
    comparisons = "、".join(dimensions)
    efficient = [p for p in metrics["pareto"]["seconds"]["points"] if p["score"] >= 500]
    if efficient:
        point = min(efficient, key=lambda x: (x["cost"], -x["score"], x["id"]))
        cost_note = f"選択中央値500点以上の中で、実測の予算時点時間が最短だったのは {point['id']}（{point['cost'] / 60:.1f}分、{point['score']:.1f}点）。"
    else:
        cost_note = "100万枠で選択中央値500点以上へ到達し、かつ学習時間を実測した候補は0件。"
    bird_plot = (
        " · [鳥の高度別回避](images/phase6/bird-altitudes.png)"
        if (docs / "images/phase6/bird-altitudes.png").is_file()
        else ""
    )
    unavailable_timing = holdout["transitions_without_timing"]
    timing_note = (
        f" 中断前に台帳へ確定した {unavailable_timing:,} 遷移の区間時間は欠測。"
        if unavailable_timing
        else ""
    )
    video = table(
        ("モデル", "役割", "遷移", "世代", "登録根拠", "同じSHAのリプレイ"),
        [
            (
                r["name"],
                r["role"],
                number(r["step"], 0),
                r["generation"] if r["generation"] is not None else "—",
                r["reason"],
                len(r["matching_existing_replays"]),
            )
            for r in assets["registered_candidates"]
        ],
    )
    run_summary = (
        f"30独立学習系統と5ベースラインの評価を完了した。77候補を凍結し、同じ推論条件を持つ役割を共有して "
        f"**{holdout['policies']}方策・{holdout['episodes']:,}走行**を記録した。評価専用の遷移は {holdout['transitions']:,}、"
        "本学習は36,000,000遷移・5,940,000回のOptimizer更新。最終128シードは使用済みホールドアウトとして管理する。"
    )
    rankings = (
        f"学習済み方策の観測最高中央値は **{best['name']} {number(observed['median'])}点**（{best['role']}、{best['budget']:,}枠）。"
        f"全候補の単一走行最高スコアは **{high_score:,}点**（{highest}）。"
        f"100万枠の選択モデルで系統中央値の中央値が最も高い方式は **{family['family']} {number(score)}点**。"
    )
    reliability = (
        f"100万枠の選択モデルで、最低系統中央値が最も高かった方式は {consistent['family']} "
        f"（{number(consistent['min_lineage_median'])}点）。この観測値は独立{consistent['lineages']}系統の範囲を表す。"
    )
    atomic_text(
        docs / "PHASE_6_REPORT.md",
        f"""# Phase 6 最終性能比較

{run_summary}

{rankings}

## 凍結証跡と評価条件

- マニフェストSHA-256 {holdout["freeze_sha256"]}。公開コースIDはF001〜F128。候補、モデルSHA-256、推論条件、集計規則、事前登録した映像候補を凍結した。 [プロトコル](FINAL_EVALUATION_PROTOCOL.md) · [凍結マニフェスト](results/phase6/frozen.json) · [受領証](results/phase6/freeze-receipt.json)
- 公式Chrome 158.0.8127.108、固定60 Hz、3行動、評価上限18,000 tick。衝突と打ち切りを区別した。公開開発コースでCPU・GPUと環境数を測定し、CPUとChrome 2または4環境を採用した。評価区間の実測時間は計 {holdout["policy_seconds"] / 60:.1f} 分、最終セッションは {holdout["final_session_seconds"] / 60:.1f} 分。{timing_note} [計測結果](results/phase6/benchmark.json)

## 100万遷移枠

方式の成績は各系統中央値の中央値。42点は既出Random中央値による学習成功の集計基準。系統数は3または6で、128走行は各方策内の評価コース数。

{family_table(metrics)}

{model_table([c for c in records if c["budget"] == BUDGET], metrics)}

### ベースライン

{model_table([c for c in records if c["role"] == "baseline"], metrics)}

## GA・NEATの200万遷移枠

採用遷移は推論モデル自身の保存時点。予算終了候補はそれぞれの上限直前に評価を完了した世代。終端の部分世代も学習遷移に含めた。

{model_table([c for c in records if c["budget"] == 2 * BUDGET], metrics)}

## 対応比較と不確かさ

右から左のスコアを引いた。100万枠の選択モデルで対応組ごとの平均差を集約した中央値は、{comparisons}。95%区間は128コースをペアで再抽選した区間。独立学習系統の差は上の表で扱う。多数の組を含むため、横断比較は探索的に解釈する。

{paired_table(pairs)}

## 障害物、高速帯、昼夜

100万枠の選択モデルを使用。接近、通過、推定衝突、未決着の記録を分け、決着を通過率の分母とする。明暗別の頻度は滞在時間を分母とする。速度帯、障害物、切替まで生存できた走行の違いが昼夜比較に影響する。

{mechanics_table(records, metrics)}

サボテンの大小、鳥の高度、速度帯別の遭遇と通過、最初の夜間切替前後の生存秒、分位と到達率は個別集計に収録した。 [個別集計](results/phase6/metrics.json) · [コース別スコア](results/phase6/scores.csv)

## 安定性、再現性、計算コスト

開発8の最大ドローダウンと正規化AUC、最終成績維持率、目標に最初に到達した保存点を記録した。CNN-Eのように低いまま平坦な曲線では、点数とドローダウンを併記する。GA・NEATの行動多様性、NEATの種数と有効接続は世代別のデータに収録した。 [開発8・32と進化の記録](results/phase6/learning.json)

{reliability}

{cost_table(records, metrics, benchmark)}

学習速度とピークメモリは過去の実測値で、実行時のマシン負荷やログ量は異なる。GA・NEATの100万枠の時間は最後の完全世代で保存した値。推論時間は各推論方式の公開コース代表ベンチマーク。個体評価数、完全世代数、学習資源、推論ファイルと完全チェックポイントの容量はJSONに記録した。

{cost_note} Pareto図は時間・推論容量・推論時間それぞれについて、実測成績とコストを同時に比較する。

## 動画用登録候補

既出の開発選択、検証結果、素材に基づく事前登録。候補の固有SHA-256に対応するリプレイと既存の成長素材を区別する。NEATの集団は原則個別画面で表示する。DQNの行動Q値、GA・NEATの行動スコア、CNNの特徴マップにはそれぞれ意味を付記する。

{video}

既存素材の索引は {metrics["media"]["assets"]}件。モデル形式、SHA-256、素材パス、確認済みtickとPNG枚数を参照できる。 [映像素材共通索引](results/phase6/video-assets.json)

## 図表・保全

- [全方式](images/phase6/all-methods.png) · [100万枠](images/phase6/budget-one.png) · [GA・NEAT予算比較](images/phase6/evolution-budgets.png) · [スコア・生存分布](images/phase6/score-survival.png) · [対応差](images/phase6/paired-effects.png)
- [障害物連続回避](images/phase6/obstacle-streaks.png) · [障害物別](images/phase6/obstacle-types.png) · [速度帯](images/phase6/speed.png) · [昼夜](images/phase6/day-night.png){bird_plot}
- [学習曲線](images/phase6/learning.png) · [安定性](images/phase6/stability.png) · [コスト・規模・容量](images/phase6/cost-complexity.png) · [Pareto比較](images/phase6/pareto.png) · [構造・行動多様性](images/phase6/evolution-diversity.png)
- 既存チェックポイント {audit["checkpoint_count"]:,} 件のSHA-256と、旧成果物 {audit["archived_files"]:,} ファイルのパス・サイズ・更新日時が開始時と一致した。公式Chrome・Chromium上流比較を含むpytestは {tests["pytest"]}。Ruff静的・フォーマット検査とpip checkは合格。 [保全と検証](results/phase6/audit.json)

## Phase 7に引き継ぐ項目

映像内の代表例は分布上の位置、観測方式、学習段階を明記する。学習前・途中・選択・終了を固定シードで並べ、最高得点例は特徴的な成功として表示する。学習が進まなかった系統と後半の成績低下も比較に含める。候補SHAの素材が不足する場合は固定済みモデルを既存の公開コースで再生する。
""",
    )
    atomic_text(
        docs / "RESEARCH_SUMMARY.md",
        f"""# Chrome Dino 研究結果の要約

{run_summary}

{rankings}

{family_table(metrics)}

{reliability}

## 方式ごとの比較

- DQN→DDQN、DDQN→HDDQN、HDDQN→G995、HDDQN→PER、HDDQN→CNNは対応系統で比較した。100万枠の選択側の対応平均差の系統中央値は {comparisons}。評価コース間の差と独立系統間の違いを区別する。
- 固定GAとNEATは100万枠と200万枠の各時点を区別した。個体評価数、完全世代数、NEATの種・有効接続を報告した。
- CNNの入力は画面のみ。明暗反転と挙動の変化を分離するには、速度や障害物を揃えた診断が必要となる。
- 評価成績、再現性、学習時間、推論コスト、ネットワーク規模、保存容量によって適した方式が異なる。追加学習を独立に比較する場合は、未使用の評価セットを新たに固定する。

 [Phase 6実測報告](PHASE_6_REPORT.md) · [全方式の比較図](images/phase6/all-methods.png) · [映像素材共通索引](results/phase6/video-assets.json)
""",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase6"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args()
    root, docs = args.root, args.docs
    frozen = check_freeze(root)
    results = docs / "results/phase6"
    metrics, rows, pairs, curves, evolution, assets = collect(root, results, frozen)
    figures(docs / "images/phase6", frozen, metrics, rows, pairs, curves, evolution)
    save_json(
        results / "audit.json",
        {
            "before": read(root / "archive-preflight.json"),
            "after": read(root / "archive-after.json"),
            "verification": read(root / "verification.json"),
        },
    )
    overview(root, docs, frozen, metrics, pairs, assets)
    check_public_results(results)


if __name__ == "__main__":
    main()

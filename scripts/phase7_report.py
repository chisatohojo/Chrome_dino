"""Create the local Cinema player and publish seed-free verification receipts."""

import argparse
import html
import json
import os
from pathlib import Path

from phase7_audit import FREEZE
from phase7_render import NAMES

from chrome_dino.chromium_browser import chrome_seed
from chrome_dino.cinema import SAMPLES_PER_FRAME
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import atomic_text, save_json
from chrome_dino.genetic_training import read

LABELS = {
    "A-mlp": "MLP・PERの可視化",
    "B-evolution": "GA・NEATの進化",
    "C-cnn": "CNNと夜間の挙動",
    "D-cinema": "統合CINEMA試作",
    "E-endurance": "PER-D 300秒・5,238点",
}
DURATIONS = (20, 20, 20, 75, 300)


def timeline_check(path, frames):
    counts = {}
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            item = json.loads(line)
            if item["frame"] != index or item["audio_start_sample"] != index * SAMPLES_PER_FRAME:
                raise ValueError("public timeline map has a frame or sample discontinuity")
            counts[item["scene"]] = counts.get(item["scene"], 0) + 1
    if sum(counts.values()) != frames:
        raise ValueError("timeline map length differs from encoded movie")
    return counts


def movies(root):
    result = {}
    for name, seconds in zip(NAMES, DURATIONS, strict=True):
        render = read(root / "verification" / f"{name}.json")
        playback = read(root / "verification" / f"{name}-playback.json")
        video = root / "renders" / f"{name}.mp4"
        plan = root / "timeline" / f"{name}.jsonl"
        if (
            digest_file(video) != render["sha256"]
            or playback["sha256"] != render["sha256"]
            or digest_file(plan) != render["map_sha256"]
            or render["duration_s"] != seconds
        ):
            raise ValueError(f"Cinema publication receipts disagree for {name}")
        if len(playback["seeks"]) < 4:
            raise ValueError("Windows Chrome seek coverage is incomplete")
        scenes = timeline_check(plan, render["frames"])
        if name == "E-endurance":
            run = playback["continuous"]
            if not run["ended"] or abs(run["end_position"] - seconds) > 1 / 60:
                raise ValueError("long Chrome playback did not reach the end")
            with plan.open(encoding="utf-8") as stream:
                for i, line in enumerate(stream, 1):
                    (tick,) = json.loads(line)["sources"]
                    if tick["asset"] != "per-d-limit" or tick["tick"] != i or tick["rate"] != "1":
                        raise ValueError(
                            "the endurance movie is not a 1:1 mapping of all 18,000 ticks"
                        )
        result[name] = {
            **render,
            "windows_playback": playback,
            "file": f"renders/{name}.mp4",
            "frame_map": f"timeline/{name}.jsonl",
            "audio_mix": f"audio/{name}.wav",
            "chapter_counts": scenes,
        }
    return result


def viewer(root, data):
    choices = "".join(
        f'<button data-id="{name}" aria-pressed="{"true" if name == NAMES[0] else "false"}">'
        f"<span>{html.escape(LABELS[name])}</span><small>{data[name]['duration_s']:g} 秒</small></button>"
        for name in NAMES
    )
    links = " · ".join(f'<a href="{data[name]["file"]}">{name}.mp4</a>' for name in NAMES)
    atomic_text(
        root / "index.html",
        f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chrome Dino CINEMA</title>
<style>
:root {{color-scheme:dark;font-family:Meiryo,system-ui;background:#0c111b;color:#f3f7ff}}
body {{max-width:1190px;margin:0 auto;padding:32px 22px 44px}}
h1 {{font-size:clamp(28px,5vw,48px);margin:0 0 22px}}
main {{display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:20px}}
video {{display:block;width:100%;aspect-ratio:16/9;background:#000;border:1px solid #324657;border-radius:12px}}
button {{display:flex;justify-content:space-between;align-items:center;gap:8px;width:100%;padding:12px;margin-bottom:9px;color:inherit;background:#141d2b;border:1px solid #324657;border-radius:8px;cursor:pointer;text-align:left}}
button[aria-pressed=true] {{border-color:#54e1cc;color:#54e1cc}}
small {{font-size:12px;white-space:nowrap}}
footer {{margin-top:24px;color:#a2b4c8;line-height:1.8}}
a {{color:#54e1cc}}
@media(max-width:780px) {{main {{grid-template-columns:1fr}}}}
</style>
<h1>Chrome Dino CINEMA</h1>
<main><section aria-label="試作動画"><video id="video" controls playsinline preload="metadata"
poster="previews/A-mlp.png" src="renders/A-mlp.mp4"></video></section>
<nav aria-label="動画を選択">{choices}</nav></main>
<footer>{links}<br>公式Chromeの保存済み走行を使った独立研究。1080p60。</footer>
<script>
const player = document.querySelector('video')
for (const button of document.querySelectorAll('button')) button.addEventListener('click', () => {{
  for (const item of document.querySelectorAll('button')) item.setAttribute('aria-pressed', String(item === button))
  player.poster = 'previews/' + button.dataset.id + '.png'
  player.src = 'renders/' + button.dataset.id + '.mp4'
}})
</script></html>
""",
    )


def report(root, docs, assets, limit, rendered, audit, bench, verified, media_audit):
    head = [
        "| 試作 | 時間 | フレーム | 容量 MiB | 描画・エンコード秒 | 全デコード検証秒 | 最大RSS MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in rendered.items():
        rss = row["resources"].get("process_tree_rss_mib", {}).get("max")
        head.append(
            f"| {name} | {row['duration_s']:g}秒 | {row['frames']:,} | {row['size_bytes'] / 1024**2:.2f} | "
            f"{row['render_seconds']:.1f} | {row['verification_seconds']:.1f} | {round(rss) if rss else '—'} |"
        )
    long = rendered["E-endurance"]["windows_playback"]["continuous"]
    wpf = sum(r["windows_playback"]["windows_standard"]["validated"] for r in rendered.values())
    discovered = sum(row["needs_png_for_render"] for row in media_audit["assets"])
    layout = "\n".join(head)
    artifact = f"""# Phase 7 CINEMA試作・品質報告

Phase 6の凍結モデルと公式Chromeゲーム画面から、HD試作5本を生成した。動画はDドライブ上の `outputs/phase7/renders/`、ローカルプレーヤーは `outputs/phase7/index.html`。統合動画は75秒、等速検証は300秒。映像画面にはスコア、ゲーム時間、速度、行動、保存点、利用可能な評価中央値と再生倍率を表示する。

## 素材監査と追加再生

Phase 6の208素材は、固定MLP98、固定GA36、可変NEAT56、CNN17、固定ルール1。モデル・記録メタデータの不一致は {media_audit["issue_count"]}件。既存索引でPNG連番を保存していなかった行は {discovered}件。制作で使用する {len(assets)} 素材を新規索引に登録した。

登録済み候補12件を維持し、SHAが一致する映像が未収録だったHDDQN-EとGA-Cを公開開発コースで再生した。PER-Eの終了、Rule v2の公開検証中央値付近、GA-C世代94の比較個体を追加した。NEATは既存の親子と新種の例を利用し、NEAT-Cの本映像は200万枠の事前登録モデルを使用した。

CNN-Dの自然な夜間とCNN-Eの未学習・最終は、保存PNGから画像スタック、Conv1〜3、FC64、Q値と行動を照合した。新たに起動したChromeのPNGとの直接比較では、CNN-Dの最初の試行で画像スタックに21画素の差が出た。動画は位相の揃った保存PNGを用い、再起動した環境では状態と終了結果を独立に確認した。

PER-Dは最終評価コース **{limit["course"]}** を再現した。**{limit["score"]:,}点・{limit["tick"]:,} tick・{limit["reason"]}**、全決定行動、累積報酬がPhase 6台帳と一致。モデルSHA-256は `{limit["model_sha256"]}`。軌跡SHA-256は `{limit["trajectory_sha256"]}`。18,000 tickは研究用の評価上限。この映像用再生は最終評価の試行数から分離した。 [素材・モデル照合](results/phase7/materials.json)

## 描画、音声、エンコード

{layout}

全5本が1920×1080の60 fps CFR、H.264 High、プログレッシブ、yuv420p、BT.709リミテッドレンジ、AAC-LC 48 kHzステレオ、MP4 faststart。試作の音声は無音。Eのタイムラインはtick 1〜18,000から出力フレーム0〜17,999への1対1対応で、終端画面を含む。音声は1フレーム800サンプル。

同じ1080pの120フレームを測定し、RGB逐次転送は {bench["pipe_seconds"]:.2f}秒、PNG一時保存＋エンコードは {bench["png_write_seconds"] + bench["png_encode_seconds"]:.2f}秒。PNG中間容量は {bench["png_intermediate_bytes"] / 1024**2:.2f} MiB。逐次転送とRTX 4060 NVENCを採用した。RSSはFFmpegを含むプロセスツリーの計測最大値。

## デコード・再生検証

全フレームのFFmpegデコードが通過した。表示PTSは1,000/60,000秒間隔、パケットDTSは連続。Bフレームのデコード順と表示順を分けて照合した。音声の開始・終了は動画と一致し、終端差0サンプル。意図しない同一デコードフレームは0。固定静止、低速再生による同一tick、終端ホールドはタイムラインに明示した。

Windows Chromeの実デコーダで全5本を再生し、各4点でのシークを確認した。Eは末尾まで連続再生し、壁時計 {long["wallSeconds"]:.2f}秒、再生品質APIが報告したフレーム {long["frames"]:,}、ドロップ {long["dropped"]:,}。コールバック間のメディア時刻差は最大 {long["frameGap"]:.3f}秒。MP4内の18,000フレームはFFmpegで独立に全数を照合した。Windows標準メディア基盤の検証成功は {wpf}/5本。従来のMedia Player ActiveXが再生を開始できなかった場合は、Windows WPF MediaPlayerで再生と3点シークを確認した。Windows標準プレーヤーアプリの画面操作は検証範囲外とした。 [動画別の検証記録](results/phase7/videos.json)

## テストと保全

- 公式Chrome・Chromium上流比較を含むpytestは {verified["pytest"]}。Ruff静的・フォーマット検査とpip checkを実施した。
- 既存チェックポイント {audit["checkpoint_count"]:,} 件のSHA-256、旧成果物 {audit["historical_files"]:,} ファイルのパス・サイズ・更新日時、Phase 6の公開ファイルを開始・終了で照合した。 [保全監査](results/phase7/audit.json)
- 公式画像の再キャプチャ、PNG連番、WAV、MP4はローカル成果物。公開JSONは相対参照・コースID・SHA-256を使用する。 [制作手順](VIDEO_PRODUCTION.md) · [レイアウト](CINEMA_STYLE_GUIDE.md)

Phase 8の編集案は、学習前、代表成功、終了モデルの低下、方式比較の順に固定済みのクリップを使う。最終ナレーション、BGM、公開用クレジットの確定項目は制作手順に記載した。
"""
    atomic_text(docs / "PHASE_7_REPORT.md", artifact)
    atomic_text(root / "reports/PHASE_7_REPORT.md", artifact)


def verify_private_exports(exports):
    vault = Path(os.environ["LOCALAPPDATA"]) / "ChromeDinoResearch/phase1-v1-final.json"
    data = read(vault)
    raw = set(data["final"])
    mapped = set(map(chrome_seed, raw))
    protected_numbers = raw | mapped
    secrets = [data["salt"], *(str(seed) for seed in raw)]
    secrets.extend(
        (str(Path.cwd()), Path.cwd().as_posix(), "D:\\ChromeDinoResearch", "D:/ChromeDinoResearch")
    )

    def private(value):
        if isinstance(value, dict):
            return bool({"seed", "chrome_seed", "salt"} & value.keys()) or any(
                private(item) for item in value.values()
            )
        if isinstance(value, (list, tuple)):
            return any(private(item) for item in value)
        if isinstance(value, str):
            if value.isdecimal() and len(value) <= 10 and int(value) in mapped:
                return True
            return any(item in value for item in secrets)
        return type(value) is int and value in protected_numbers

    for name, values in exports.items():
        if private(values):
            raise ValueError(f"private seed material or absolute path in {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase7"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args()
    root, docs = args.root, args.docs
    actual = movies(root)
    materials = read(root / "manifests/materials.json")["assets"]
    limit = read(root / "replays/per-d-limit/verified.json")
    archive = read(root / "manifests/archive-after.json")
    media = read(root / "manifests/archive-media.json")
    bench = read(root / "verification/render-benchmark.json")
    tests = read(root / "verification.json")
    public = docs / "results/phase7"
    exports = {
        "videos.json": actual,
        "materials.json": {
            "phase6_freeze_sha256": FREEZE,
            "selected_assets": materials,
            "per_d_limit": limit,
        },
        "audit.json": {
            **archive,
            "media": {
                key: media[key]
                for key in ("counts", "asset_count", "issue_count", "missing_registered_replay")
            },
            "verification": tests,
            "render_benchmark": bench,
        },
    }
    verify_private_exports(exports)
    for name, values in exports.items():
        save_json(public / name, values)
    report(root, docs, materials, limit, actual, archive, bench, tests, media)
    viewer(root, actual)


if __name__ == "__main__":
    main()

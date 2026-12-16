"""Collect the delivery receipts, write the measured report, and publish the recut code."""

import argparse
from pathlib import Path

from phase4_0_finish import publish
from phase7_report import verify_private_exports
from phase8_2_audit import BASE, ENDURANCE, ROOT, prior_delivery
from phase8_2_render import CONFIG, MAIN, PREVIEW
from phase8_2_verify import verified_movie
from phase8_audit import audit as research_audit
from phase8_release import minute_code

from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import atomic_text, save_json
from chrome_dino.genetic_training import read

FILES = (
    "README.md",
    "configs/cinema/final-recut.json",
    "docs/PHASE_8_2_REPORT.md",
    "docs/ROADMAP.md",
    "docs/VIDEO_PRODUCTION.md",
    "docs/results/phase8-2",
    "scripts/phase7_media_player.ps1",
    "scripts/phase7_playback.py",
    "scripts/phase8_2_audit.py",
    "scripts/phase8_2_finish.py",
    "scripts/phase8_2_release.py",
    "scripts/phase8_2_render.py",
    "scripts/phase8_2_verify.py",
    "src/chrome_dino/cinema_recut.py",
    "src/chrome_dino/chromium_browser.py",
    "tests/test_cinema_recut.py",
)
PUBLIC = Path("docs/results/phase8-2")


def manifest(root, frames):
    files = (
        "index.html",
        f"renders/{MAIN}.mp4",
        f"renders/{ENDURANCE}.mp4",
        f"previews/{PREVIEW}.mp4",
        "subtitles/ja.srt",
        "publishing/chapters.txt",
        "publishing/chapters.json",
        "publishing/title.txt",
        "publishing/description.txt",
        "publishing/credits-and-rights.md",
        "thumbnails/ghost-survival.png",
        "verification/playback.json",
        "verification/edit.json",
        "verification/local-viewer.json",
        "verification/frames.json",
        "manifests/preservation.json",
        "timeline/frame-map.jsonl.gz",
        *(row["file"] for row in frames),
    )
    return [
        {"file": name, "bytes": (root / name).stat().st_size, "sha256": digest_file(root / name)}
        for name in files
    ]


def receipts(root):
    main, master = verified_movie(root, MAIN)
    _, preview = verified_movie(root, PREVIEW)
    endurance = read(root / "verification" / f"{ENDURANCE}.json")
    playback = read(root / "verification/playback.json")
    initial_playback = root / "final-qa.err"
    if initial_playback.is_file():
        playback["earlier_attempt_stalled"] = (
            "continuous Chrome playback stopped before the end"
            in initial_playback.read_text(encoding="utf-8", errors="replace")
        )
    wpf = read(root / "verification/wpf.json")
    edit = read(root / "verification/edit.json")
    artwork = read(root / "verification/frames.json")
    tests = read(root / "verification.json")
    initial_tests = root / "tests.log"
    if initial_tests.is_file():
        initial = initial_tests.read_text(encoding="utf-8")
        tests["initial_cnn_pixel_mismatch"] = (
            "FAILED tests/test_cnn.py::test_native_cnn_checkpoint_resume_and_trace" in initial
            and "Mismatched elements: 24 / 40000" in initial
        )
    archive = read(root / "manifests/preservation.json")
    viewer = read(root / "verification/local-viewer.json")
    if (
        playback["sha256"] != master["sha256"]
        or wpf["sha256"] != master["sha256"]
        or artwork["movie_sha256"] != master["sha256"]
        or not playback["continuous"]["ended"]
        or playback["continuous"]["end_position"] != master["duration_s"]
        or len(playback["seeks"]) != len(master["chapters"]) + 2
        or not playback["wpf"]["validated"]
        or playback["wpf"]["engine"] != "Windows WPF MediaPlayer"
        or viewer["main"] != master["duration_s"]
        or edit["config_sha256"] != digest_file(CONFIG)
        or edit["map_sha256"] != digest_file(root / "timeline/frame-map.jsonl.gz")
        or int(tests["pytest"].split()[0]) < 230
        or digest_file(root / "renders" / f"{ENDURANCE}.mp4") != endurance["sha256"]
        or digest_file(main) != master["sha256"]
    ):
        raise ValueError("a final release receipt is missing or refers to a different cut")
    research_audit(root, final=False)
    if prior_delivery(root) != archive["approved"]:
        raise ValueError("the approved archive was changed after the final verification")
    return {
        "master": master,
        "preview": preview,
        "endurance": endurance,
        "playback": playback,
        "timeline": {k: v for k, v in edit.items() if k != "models"},
        "models": edit["models"],
        "artwork": artwork,
        "viewer": viewer,
        "preservation": archive,
        "tests": tests,
        "artifacts": manifest(root, artwork["frames"]),
    }


def report(data):
    m, p, e = (data[key] for key in ("master", "preview", "endurance"))
    qa, edit, old, tests = (data[key] for key in ("playback", "timeline", "preservation", "tests"))
    chrome, wpf = qa["continuous"], qa["wpf"]
    playback_drop_rate = chrome["dropped"] / chrome["frames"]
    sync = edit["audio_sync"]
    max_lag = max(abs(item["lag_samples"]) for item in sync["compared_cues"])
    cut_frames = sum(s["transition_frames"] > 0 for s in edit["shots"].values())
    test_note = (
        "書き出し中の初回検査では、独立Chrome起動間で恐竜のアニメーション位相に差が出て"
        "既存CNNテスト1件で24画素が不一致でした。書き出し後の全件再実行で合格しました。"
        if tests.get("initial_cnn_pixel_mismatch")
        else ""
    )
    playback_note = (
        "初回の連続再生は終盤で停止しました。再試験はアクティブな再生タブを指定し、"
        "検証中だけWindowsのスリープを抑制しました。"
        if qa.get("earlier_attempt_stalled") and qa.get("windows_keep_awake")
        else ""
    )
    chapters = "\n".join(f"| {minute_code(c['frame'])} | {c['title']} |" for c in m["chapters"])
    table = "\n".join(
        f"| {name} | {v['width']}×{v['height']} | {v['frames']:,} | {v['sha256']} |"
        for name, v in (("改訂版本編", m), ("720p確認用", p), ("番外編", e))
    )
    return f"""# Phase 8.2 改訂版本編 実測報告

ローカルの `outputs/phase8-2/index.html` で改訂版本編 **{minute_code(m["frames"])}**、720p確認用、300秒の番外編を再生できます。同じフォルダに日本語SRT、チャプター、YouTube概要欄の文案、ゴーストのサムネイル、代表フレーム{len(data["artwork"]["frames"])}点を収録しました。

| 映像 | 解像度 | フレーム数 | SHA-256 |
| --- | --- | ---: | --- |
{table}

## 改訂内容

Phase 8の52ショットを、走行映像を継続して見せる{len(edit["shots"])}ショットに再編集しました。全画面の説明と章タイトル専用画面を省き、比較グラフやクレジットでも走行を継続します。{cut_frames}か所のカットではゲーム枠を18フレーム（0.3秒）強調します。連続した素材内の字幕の切り替えは同じtick地続きです。

| 時刻 | 内容 |
| --- | --- |
{chapters}

冒頭の24体は別々の公式Chromeを固定60 Hzで走らせた記録です。最初のサボテンはtick 270で6体が同時に衝突し、赤い×を1点表示、同じ瞬間に生存数を24から18へ更新しました。衝突した姿勢の明滅と赤い残像は54 tickで終わり、一覧と生存数の集計は衝突したtickで更新します。脱落音は同時衝突ごとにまとめ、前の脱落音から8フレーム以内の連続イベントも重ねません。

DQN-Cの14保存点は公開コースに揃えました。30万遷移点は3,373 tick・648点、100万遷移点は337 tick・52点です。探索パートはHDDQN-Dの学習中に保存された実入力とQ値を表示します。GA-Cの第93・94世代、NEAT-Bの第43・44世代は、それぞれ32個体を再生し、世代内での衝突と実際の世代交代を区別します。

CNNの保存PNGから4枚の入力と各層の活性を照合し、連続回避と実際の昼夜切替を表示しました。比較パートはPhase 6の凍結済み統計から、100万遷移枠の8方式と200万遷移枠のGA・NEATを分けて表示します。PER-Eの853.5点は最終128コースの個別モデル中央値です。PER-Dの5,238点はF001での単一走行です。

F001は95秒、約148秒、約236秒、最後の24秒へカット位置を明示して切り替えます。各抜粋は等速です。18,000 tickの評価上限に達した状態を2秒間表示してから、クレジットへ移ります。終端の公式Canvasは5,200点到達時の点滅表示中で、画面下の5,238点は距離状態から計算した評価スコアです。番外編はPhase 8の300秒MP4を同じSHA-256で再利用しました。

## 品質検証

- 本編と720p版はH.264 High、yuv420p、BT.709、60 fps CFR、AAC-LC 48 kHzステレオ、faststartです。両版の全{m["frames"]:,}フレームをデコードし、欠落・意図しない同一フレームは0件でした。映像のPTSとDTSは60,000 Hz時基準で各1,000単位間隔です。
- 映像と音声の開始点は0、終点差は0サンプルです。1フレーム800サンプルのPCMとAACを{len(sync["compared_cues"])}か所で照合し、最大ずれは{max_lag}サンプルでした。本編の統合ラウドネスは{m["audio_levels"]["integrated_lufs"]} LUFS、トゥルーピークは{m["audio_levels"]["true_peak_dbtp"]} dBTPでした。AACの復号末尾にはパケット境界の{sync["aac_decoder_tail_padding_samples"]}サンプルのパディングがあります。
- ゴースト区間は{edit["ghost_frames"]:,}フレーム、探索区間は{edit["exploration_frames"]:,}フレーム、単体・分割・比較区間は{edit["native_frames"]:,}フレームを照合しました。{len(data["models"])}件のゴースト素材のモデルSHA-256と走行SHA-256を照合し、生存中は障害物の位置・寸法・速度補正・出現順、進行速度、距離と昼夜が共通背景と一致しました。衝突tickでは公式停止処理により距離・速度・スコアが直前値で止まるため、そのtickの障害物配置と昼夜を照合しました。 [使用モデルと一致範囲](results/phase8-2/models.json)
- 元の状態、姿勢、前行動tickの活性、実行入力を照合しました。CNNの{edit["native_cnn_frame_sources"]:,}フレーム分の入力・活性は保存PNGから検証しました（分割画面は各走行を計上）。終端フレームには次の行動を表示しません。
- Windows Chrome `{qa["chrome"]["product"]}` をヘッドレスで実行し、本編を1倍速で最後まで連続再生しました。壁時計{chrome["wallSeconds"]:.2f}秒、ブラウザ報告{chrome["frames"]:,}フレーム。再生中に表示ドロップ{chrome["dropped"]:,}フレーム（{playback_drop_rate:.1%}）を計測し、提示コールバックの最大間隔は{chrome["frameGap"] * 1000:.1f} msでした。全8章の冒頭と中間・終端の計{len(qa["seeks"])}か所でシークを確認しました。WPF MediaPlayerは{wpf["duration"]:.2f}秒の素材を再生し、{len(wpf["seeks"])}か所でシーク後に映像位置が進むことを確認しました。再生プローブは消音し、音声は別途AACの全デコードとPCM照合で確認しました。{playback_note}
- ローカルページでは1080p・720p・番外編の切り替えと章ジャンプを確認しました。代表フレームで、1080pと縮小時の字幕、スコア、衝突マーカー、個体一覧、NN活性が読めることを確認しました。

## 保全と公開準備

既存{old["historical_files"]:,}ファイルのパス・サイズ・更新時刻は制作前後で一致しました。チェックポイント{old["checkpoints_hashed"]:,}件のSHA-256を照合し、凍結評価、Phase 7の{old["phase7_artifacts_hashed"]}成果物、Phase 8の{old["approved"]["phase8"]}成果物、Phase 8.1の{old["approved"]["phase8-1"]}成果物、承認済み改訂A・Dの2本を保全しました。追加学習と最終評価の再実行はありません。

pytestは `{tests["pytest"]}`、Ruffは `{tests["ruff"]}`、フォーマットは `{tests["format"]}`、依存関係は `{tests["dependencies"]}` でした。{test_note} [公開用検証記録](results/phase8-2/verification.json)

完成映像・サムネイルはローカルで視聴確認するための成果物です。YouTubeへの投稿は行っていません。Chromeが表示したゲーム素材の一般公開と収益化の利用根拠は引き続き確認を要します。 [素材の取り扱い](PHASE_8_REPORT.md)
"""


def finish(root, push):
    data = receipts(root)
    models = data.pop("models")
    verify_private_exports({"verification": data, "models": models})
    PUBLIC.mkdir(parents=True, exist_ok=True)
    save_json(PUBLIC / "verification.json", data)
    save_json(PUBLIC / "models.json", models)
    markdown = report({**data, "models": models})
    atomic_text(Path("docs/PHASE_8_2_REPORT.md"), markdown)
    atomic_text(
        root / "reports/PHASE_8_2_REPORT.md",
        markdown.replace("(results/phase8-2/models.json)", "(../verification/edit.json)")
        .replace("(results/phase8-2/verification.json)", "(../verification/edit.json)")
        .replace("(PHASE_8_REPORT.md)", "(../publishing/credits-and-rights.md)"),
    )
    save_json(root / "manifests/delivery.json", data["artifacts"])
    if push:
        publish(root, base=BASE, phase_files=FILES, message="Deliver the motion-first CINEMA recut")
    print("Phase 8.2 report and delivery inventory complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    finish(args.root, args.push)

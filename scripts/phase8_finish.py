"""Audited Phase 8 package, final report and authorized Git publication."""

import argparse
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from phase4_0_finish import publish, verify
from phase7_playback import async_eval
from phase7_report import verify_private_exports
from phase8_audit import BASE, audit
from phase8_release import minute_code
from phase8_render import ENDURANCE, MAIN, PREVIEW
from phase8_review import verify_edit

from chrome_dino.chromium_browser import ChromeDinoBrowser
from chrome_dino.cinema import FPS, SAMPLE_RATE
from chrome_dino.cinema_codec import tool
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import atomic_text, require_build, save_json
from chrome_dino.genetic_training import read

FILES = (
    "AGENTS.md",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "configs/cinema/final.json",
    "docs/PHASE_8_REPORT.md",
    "docs/PROJECT_COMPLETION.md",
    "docs/ROADMAP.md",
    "docs/VIDEO_PRODUCTION.md",
    "docs/results/phase8",
    "scripts/phase7_playback.py",
    "scripts/phase8_assets.py",
    "scripts/phase8_audit.py",
    "scripts/phase8_finish.py",
    "scripts/phase8_playback.py",
    "scripts/phase8_release.py",
    "scripts/phase8_render.py",
    "scripts/phase8_review.py",
    "src/chrome_dino/cinema_final.py",
    "src/chrome_dino/cinema_sound.py",
    "tests/test_cinema_final.py",
)


def check_player_page(root):
    with ChromeDinoBrowser() as browser:
        require_build(browser.identity)
        browser._socket.settimeout(12)
        browser._cdp("Page.navigate", {"url": (root / "index.html").absolute().as_uri()})
        until = monotonic() + 4
        while not browser.evaluate("Boolean(document.querySelector('video'))"):
            if monotonic() >= until:
                raise TimeoutError("Phase 8 local player page did not open")
            sleep(0.05)
        result = async_eval(
            browser,
            """(async () => {
          const v = document.querySelector('video'); v.muted = true;
          function once(e) {
            return new Promise((ok, fail) => {
              const t = setTimeout(() => fail(Error(e)), 3500);
              v.addEventListener(e, () => {clearTimeout(t); ok()}, {once:true});
            });
          }
          const switches = [...document.querySelectorAll('[data-video]')];
          const auxiliary = once('loadedmetadata'); switches[1].click(); await auxiliary;
          const duration = v.duration;
          await v.play(); await new Promise(ok => v.requestVideoFrameCallback(ok)); v.pause();
          const chapters = [...document.querySelectorAll('[data-time]')];
          const seeked = once('seeked'); chapters[5].click(); await seeked; v.pause();
          return {auxiliary: duration, main: v.duration, achieved: v.currentTime,
                  requested: Number(chapters[5].dataset.time), chapters: chapters.length,
                  files: [...document.querySelectorAll('footer a')].map(a => a.getAttribute('href'))};
        })()""",
        )
    if (result["main"], result["auxiliary"], result["chapters"]) != (600, 300, 9):
        raise ValueError("local viewer metadata or chapter count differs")
    if abs(result["requested"] - result["achieved"]) > 0.2:
        raise ValueError("the local player did not seek after the chapter click")
    if any(not (root / path).is_file() for path in result["files"]):
        raise FileNotFoundError("the local player has a broken delivery link")
    return result


def collect_movies(root):
    _, main, shots = verify_edit(root, MAIN)
    _, preview, _ = verify_edit(root, PREVIEW)
    endurance = read(root / "verification" / f"{ENDURANCE}.json")
    if digest_file(root / "renders" / f"{ENDURANCE}.mp4") != endurance["sha256"]:
        raise ValueError("endurance delivery file differs from the reference")
    movies = {MAIN: main, ENDURANCE: endurance, PREVIEW: preview}
    for name in (MAIN, ENDURANCE):
        playback = read(root / "verification" / f"{name}-playback.json")
        if (
            playback["sha256"] != movies[name]["sha256"]
            or not playback["continuous"]["ended"]
            or playback["continuous"]["end_position"] != movies[name]["duration_s"]
            or not playback["windows_standard"]["validated"]
        ):
            raise ValueError(f"final playback check did not finish for {name}")
        movies[name]["playback"] = playback
    for name in (MAIN, PREVIEW):
        quality = read(root / "verification" / f"{name}-image-quality.json")
        if quality["sha256"] != movies[name]["sha256"]:
            raise ValueError("the image comparison belongs to another encode")
        movies[name]["image_quality"] = quality["frames"]
    main["audio_levels"]["chapter_boundaries"] = audio_boundaries(
        root / "renders" / f"{MAIN}.mp4", main
    )
    if len(main["playback"]["seeks"]) != 10:
        raise ValueError("documentary chapter seek coverage differs from nine chapters")
    labels = {track.asset for shot in shots.values() for track in shot.scene.tracks}
    archive = read(root / "manifests/materials.json")
    used = {label: archive["assets"][label] for label in sorted(labels)}
    return movies, {
        "archive_assets": 208,
        "phase7_prepared_assets": 24,
        "phase8_prepared_assets": len(archive["assets"]),
        "materials_used": used,
        "longitudinal": archive["longitudinal"],
    }


def audio_boundaries(video, proof):
    rows = []
    for chapter in proof["chapters"][1:]:
        seconds = chapter["frame"] / FPS
        decoded = subprocess.check_output(
            [
                tool("ffmpeg"),
                "-v",
                "error",
                "-xerror",
                "-ss",
                f"{seconds - 0.5:g}",
                "-i",
                str(video),
                "-map",
                "0:a:0",
                "-t",
                "1",
                "-f",
                "f32le",
                "pipe:1",
            ],
        )
        audio = np.frombuffer(decoded, dtype="<f4")
        if len(audio) != SAMPLE_RATE * 2:
            raise ValueError("encoded audio window has a sample gap at a chapter boundary")
        powers = [float(np.mean(np.square(x))) for x in np.split(audio, 2)]
        delta = 10 * np.log10(powers[1] / powers[0])
        if not np.isfinite(delta) or abs(delta) > 12:
            raise ValueError("abrupt audio level change at a chapter boundary")
        rows.append({"frame": chapter["frame"], "change_rms_db": round(float(delta), 2)})
    return rows


def report(root, videos, materials, preservation, tests, inventory):
    main, endurance, preview = (videos[name] for name in (MAIN, ENDURANCE, PREVIEW))
    chrome = main["playback"]["continuous"]
    bonus = endurance["playback"]["continuous"]
    intro = [
        "| 映像 | 時間 | フレーム | MiB | 描画・エンコード秒 | 全検証秒 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, proof in (("本編", main), ("番外編", endurance), ("720pプレビュー", preview)):
        render = "既存ファイル" if proof.get("verified_reuse") else f"{proof['render_seconds']:.1f}"
        check = (
            "Phase 7証跡" if proof.get("verified_reuse") else f"{proof['verification_seconds']:.1f}"
        )
        intro.append(
            f"| {label} | {minute_code(proof['frames'])} | {proof['frames']:,} | {proof['size_bytes'] / 1024**2:.2f} | {render} | {check} |"
        )
    table = "\n".join(intro)
    chapters = "\n".join(
        f"- {minute_code(row['frame'])}　{row['title']}" for row in main["chapters"]
    )
    peak_change = max(
        abs(row["change_rms_db"]) for row in main["audio_levels"]["chapter_boundaries"]
    )
    minimum_psnr = min(row["rgb_psnr_db"] for row in main["image_quality"])
    body = f"""# Phase 8 完成報告

保存済みモデルの実走行、行動・活性、開発時のグラフをつないだ10分の本編と、PER-Dの等速走行を完成させた。視聴入口は `outputs/phase8/index.html`。Dドライブに `renders/`、`previews/`、`subtitles/`、`thumbnails/`、`publishing/`、`verification/` を配置した。

{table}

本編・番外編の1080p60にはH.264 High、yuv420p、BT.709リミテッド、AAC-LCステレオ48 kHz、faststartを使用。本編の作業環境はWindows・RTX 4060のNVENC。720pプレビューは1080pの合成画像を各フレームで縮小したため、本編より描画に時間がかかった。番外編はPhase 7のMP4と同じSHA-256の再利用。

## 本編の章

{chapters}

Phase 6の208件の索引とPhase 7の24素材を引き継いだ。保存点10件を追加照合し、本編では {len(materials["materials_used"])} 素材を使用した。DQN-Cの初期・1万・2.5万・30万・50万・100万遷移のほか、PER-E、CNN-D、CNN-Fで同系統・同コース種の保存走行を照合した。CNN-Dの活性と画面は元の保存PNGから照合した。Phase 7の別起動時の21入力要素の画素差は再現比較の記録として残した。 [素材とSHA-256](results/phase8/materials.json)

本編の日本語字幕は52ショットの同一原稿から焼き込みとSRTを生成し、境界を全36,000フレームの対応表と照合した。BGMと効果音はローカル合成。効果音の時刻はゲームのジャンプ・衝突・上限到達または編集上の章切替に対応する。本編の真のピークは {main["audio_levels"]["true_peak_dbtp"]} dBTP、統合ラウドネスは {main["audio_levels"]["integrated_lufs"]} LUFS。章境界前後0.5秒ずつのRMS差の最大値は {peak_change:.2f} dB。番外編は無音。

## 再生・品質

- 全フレームをFFmpegでデコードし、FFprobeのフレーム数、CFR、表示PTSとデコード順DTS、色・画素形式、faststartを確認した。全収録フレームの欠落と意図しない重複は0。映像・音声終端差は両作品とも0サンプル。
- 本編の5か所のデコード画像を同じtickのRGB合成画像と比較した。RGB PSNRの最低値は {minimum_psnr:.2f} dB。720pプレビューのデコード画像を640×360に縮小し、字幕と主要数値を確認した。細かいノード番号やグラフ目盛りは全画面表示で読み取れる。
- 本編のWindows Chromeは {chrome["wallSeconds"]:.2f} 秒で最後まで再生し、章境界・中央・終端付近の計10点でシークした。Chrome再生品質APIの報告は {chrome["frames"]:,} フレーム、ドロップ {chrome["dropped"]:,}。収録フレーム数の検証はFFmpeg側の36,000フレーム。
- 番外編のWindows Chromeは {bonus["wallSeconds"]:.2f} 秒で最後まで再生、シーク4点、API報告 {bonus["frames"]:,} フレーム、ドロップ {bonus["dropped"]:,}。F001の5,238点、18,000 tick、終端は評価上限による打ち切り。終端の得点欄にはゲーム状態の記録値を表示し、公式Canvasには収録時の画面を使った。
- WPF MediaPlayerで両作品の再生・各3点シークを検証した。従来のActiveXでは再生開始が確認できず、Windows標準プレーヤーアプリの画面操作は検証範囲外。 [動画別受領証](results/phase8/videos.json)

## 成果物と公開準備

1280×720のサムネイルはPER-DのF001・tick 12,000のゲームとMLP可視化から制作した。公開準備物には日英タイトル、概要欄、本編の章、クレジット、素材ごとの出典と公開判断をまとめた。実際の一般公開・収益化を判断する際には、インストール済みChromeのゲーム画面で使われた素材の利用根拠の確認が残る。 [Chrome追加利用規約](https://www.google.com/chrome/terms/) · [制作手順](VIDEO_PRODUCTION.md)

## テスト・保全

- pytestは {tests["pytest"]}。Ruff静的・フォーマット検査とpip checkを通過した。
- 既存チェックポイント {preservation["checkpoints_hashed"]:,} 件をSHA-256照合。既存成果物 {preservation["historical_files"]:,} ファイルのパス・サイズ・更新時刻と、Phase 7の {preservation["phase7_artifacts_hashed"]} 受領証を照合した。 [保全監査](results/phase8/audit.json)
- 新規受領証は検証対象 {len(inventory)} ファイルのSHA-256を収録する。 [成果物台帳](results/phase8/delivery.json)

本編SHA-256 `{main["sha256"]}`

番外編SHA-256 `{endurance["sha256"]}`

視聴時は、冒頭の衝突から続くDQN-Cの変化、CNNの夜間切替、PER-Dの終端を確認できる。 [全Phaseの成果](PROJECT_COMPLETION.md)
"""
    atomic_text(Path("docs/PHASE_8_REPORT.md"), body)
    atomic_text(root / "reports/PHASE_8_REPORT.md", body)


def artifacts(root):
    targets = [
        root / "index.html",
        root / "renders" / f"{MAIN}.mp4",
        root / "renders" / f"{ENDURANCE}.mp4",
        root / "previews" / f"{PREVIEW}.mp4",
        root / "previews/E-endurance.png",
        root / "thumbnails/chrome-dino-ai.png",
        root / "subtitles/ja.srt",
        *sorted((root / "publishing").glob("*")),
        *sorted((root / "timeline").glob("*")),
        *sorted(path for path in (root / "audio").iterdir() if path.is_file()),
        *sorted((root / "verification").glob("*-image-quality.json")),
        root / "verification/preview-review.json",
    ]
    return [
        {
            "file": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": digest_file(path),
        }
        for path in targets
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase8"))
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    root = args.root
    movies, material = collect_movies(root)
    subprocess.run(
        [sys.executable, "-u", "scripts/phase8_release.py", "--root", str(root)], check=True
    )
    local_player = check_player_page(root)
    audit_file = root / "manifests/archive-after.json"
    if audit_file.exists():
        preserved = read(audit_file)
        current = audit(root, final=False)
        if any(preserved[key] != value for key, value in current.items()):
            raise ValueError("archive changed after the final checkpoint checksum pass")
    else:
        preserved = audit(root, final=True)
    tested = (
        read(root / "verification.json") if (root / "verification.json").exists() else verify(root)
    )
    items = artifacts(root)
    public = {
        "videos.json": movies,
        "materials.json": material,
        "audit.json": {"preservation": preserved, "tests": tested, "viewer": local_player},
        "delivery.json": {"files": items, "format": "Phase 8 documentary"},
    }
    verify_private_exports(public)
    for name, value in public.items():
        save_json(Path("docs/results/phase8") / name, value)
    save_json(root / "manifests/delivery.json", public["delivery.json"])
    report(root, movies, material, preserved, tested, items)
    if args.publish:
        publish(
            root,
            base=BASE,
            phase_files=FILES,
            message="Finish and verify the Chrome Dino AI documentary",
        )


if __name__ == "__main__":
    main()

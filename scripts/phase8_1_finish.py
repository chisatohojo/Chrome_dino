"""Package verified Phase 8.1 prototypes and publish their public receipts."""

import argparse
import html
from pathlib import Path
from time import monotonic, sleep

from phase4_0_finish import publish, verify
from phase7_playback import async_eval, player, standard_player
from phase7_report import verify_private_exports
from phase8_1_audit import BASE, ROOT, audit
from phase8_1_render import NAMES, paths
from phase8_1_review import review_original

from chrome_dino.chromium_browser import ChromeDinoBrowser
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import atomic_text, require_build, save_json
from chrome_dino.genetic_training import read

TITLES = ("集団サバイバル", "DQN-Cの学習段階", "GA・NEATの世代交代", "新しい冒頭90秒")
FILES = (
    "AGENTS.md",
    "README.md",
    "configs/cinema/ghost-prototypes.json",
    "docs/PHASE_8_1_REPORT.md",
    "docs/ROADMAP.md",
    "docs/VIDEO_PRODUCTION.md",
    "docs/results/phase8-1",
    "scripts/ghost_canvas.js",
    "scripts/phase8_1_audit.py",
    "scripts/phase8_1_capture.py",
    "scripts/phase8_1_finish.py",
    "scripts/phase8_1_render.py",
    "scripts/phase8_1_review.py",
    "src/chrome_dino/ghost.py",
    "src/chrome_dino/ghost_studio.py",
    "tests/test_ghost.py",
)


def playback(root, name, proof):
    destination = root / "verification" / f"{name}-playback.json"
    if destination.is_file():
        results = read(destination)
        if results["sha256"] == proof["sha256"] and results["continuous"]["ended"]:
            if results["windows_standard"]["validated"]:
                return results
        else:
            raise ValueError("playback receipt refers to a different prototype")
    else:
        results = player(root, name, proof, endurance=True)
        results["sha256"] = proof["sha256"]
    target, _ = paths(root, name)
    results["windows_standard"] = standard_player(
        target, root / "verification" / f"{name}-windows-engine.json", proof["sha256"]
    )
    save_json(destination, results)
    if not results["windows_standard"]["validated"]:
        raise ValueError(f"Windows native playback proof is missing: {name}")
    print("Prototype playback verified", name, results["continuous"], flush=True)
    return results


def viewer(root, rows):
    buttons = "".join(
        f'<button type="button" data-clip="{name}" aria-pressed="{str(i == 0).lower()}">'
        f"<span>{chr(i + 65)}　{html.escape(title)}</span><time>{row['duration_s']:g}秒</time></button>"
        for i, (name, title, row) in enumerate(zip(NAMES, TITLES, rows, strict=True))
    )
    direct = " · ".join(
        f'<a href="renders/{name}.mp4">{chr(i + 65)} MP4</a>' for i, name in enumerate(NAMES)
    )
    atomic_text(
        root / "index.html",
        f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chrome Dino – ゴースト試作</title>
<style>
:root {{color-scheme:dark;background:#0b1018;color:#f2f7fc;font-family:Meiryo,system-ui,sans-serif}}
body {{margin:auto;max-width:1290px;padding:28px clamp(16px,4vw,40px) 45px}}
h1 {{font-size:clamp(27px,4vw,47px);margin:0 0 8px}} p,footer {{color:#a9bbcb}}
main {{margin-top:21px;display:grid;grid-template-columns:minmax(0,1fr) 278px;gap:16px}}
video {{display:block;width:100%;aspect-ratio:16/9;background:#11151d;border-radius:12px;border:1px solid #354758}}
nav {{display:flex;flex-direction:column;gap:8px}}
button {{display:flex;justify-content:space-between;text-align:left;gap:6px;align-items:center;cursor:pointer;
font:inherit;color:inherit;background:#152031;border:1px solid #354758;border-radius:9px;padding:12px 10px}}
button:hover,button:focus-visible,button[aria-pressed=true] {{border-color:#54e1cc;color:#54e1cc}}
time {{font-size:12px;white-space:nowrap}} a {{color:#54e1cc}} footer {{margin-top:23px;line-height:1.9}}
@media(max-width:820px) {{main {{grid-template-columns:1fr}}nav {{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}}}}
</style>
<h1>Chrome Dino　ゴースト試作</h1>
<p>同じコースを走った独立したChromeの記録を、同じゲーム内時刻にそろえて合成しました。</p>
<main><video controls playsinline preload="metadata" id="prototype" src="renders/{NAMES[0]}.mp4"
poster="previews/{NAMES[0]}-decoded.png"></video><nav aria-label="試作を選ぶ">{buttons}</nav></main>
<footer>{direct}<br><a href="previews/comparison.png">4本の代表フレーム</a> ·
<a href="reports/PHASE_8_1_REPORT.md">実測報告</a></footer>
<script>
const player = document.querySelector('video');
const buttons = [...document.querySelectorAll('[data-clip]')];
for (const button of buttons) button.addEventListener('click', () => {{
  for (const item of buttons) item.setAttribute('aria-pressed', String(item === button));
  const key = button.dataset.clip;
  player.poster = 'previews/' + key + '-decoded.png';
  player.src = 'renders/' + key + '.mp4';
}});
</script></html>
""",
    )


def verify_viewer(root):
    with ChromeDinoBrowser() as browser:
        require_build(browser.identity)
        browser._socket.settimeout(12)
        browser._cdp("Page.navigate", {"url": (root / "index.html").absolute().as_uri()})
        until = monotonic() + 5
        while browser.evaluate("document.querySelectorAll('[data-clip]').length") != 4:
            if monotonic() > until:
                raise TimeoutError("the prototype comparison page did not load")
            sleep(0.05)
        result = async_eval(
            browser,
            """(async () => {
          const v = document.querySelector('video'); v.muted = true;
          const results=[];
          for (const b of document.querySelectorAll('[data-clip]')) {
            const ready=new Promise((ok,bad)=>{
              const t=setTimeout(()=>bad(Error('metadata timeout')),3000);
              v.addEventListener('loadedmetadata',()=>{clearTimeout(t);ok()}, {once:true});
            });
            b.click(); await ready;
            await v.play(); await new Promise(ok => v.requestVideoFrameCallback(ok)); v.pause();
            results.push([b.dataset.clip,v.duration,v.videoWidth,v.videoHeight]);
          }
          return results;
        })()""",
        )
    if result != [
        [key, seconds, 1920, 1080] for key, seconds in zip(NAMES, (44, 42, 44, 90), strict=True)
    ]:
        raise ValueError("prototype selector did not load every verified movie")
    return result


def public_materials(source):
    people = source["people"]
    groups = {}
    for name, members in source["groups"].items():
        rows = [people[key] for key in members]
        groups[name] = {
            "members": len(rows),
            "earliest_collision_tick": min(row["ticks"] for row in rows),
            "last_recorded_tick": max(row["ticks"] for row in rows),
            "last_common_live_tick": max(row["common_through_tick"] for row in rows),
        }
    return {
        **source,
        "verified_groups": groups,
        "terminal_rule": "geometry and night match at collision; score, distance and speed retain the participant's last live tick",
    }


def report(root, rows, materials, preserved, tests, prior):
    table = [
        "| 試作 | 尺 | フレーム | MiB | 描画・符号化秒 | Chrome連続再生秒 | Chromeドロップ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, (title, row) in enumerate(zip(TITLES, rows, strict=True)):
        continuous = row["playback"]["continuous"]
        table.append(
            f"| {chr(i + 65)} {title} | {row['duration_s']:g}秒 | {row['frames']:,} | {row['size_bytes'] / 1024**2:.2f} | {row['render_seconds']:.1f} | {continuous['wallSeconds']:.2f} | {continuous['dropped']} |"
        )
    groups = [
        "| グループ | 個体数 | 最初の衝突tick | 最後の走行tick | 生存中の照合が届いたtick |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, item in materials["verified_groups"].items():
        groups.append(
            f"| {name} | {item['members']} | {item['earliest_collision_tick']:,} | {item['last_recorded_tick']:,} | {item['last_common_live_tick']:,} |"
        )
    body = f"""# Phase 8.1 ゴースト集団走行の試作

視聴入口は `outputs/phase8-1/index.html`。実走行を中心にした4本の試作と、既存本編52ショットそれぞれの編集案を用意した。

{chr(10).join(table)}

すべて1920×1080・60 fps CFR・H.264 High・BT.709・AAC-LC 48 kHzステレオ・faststart。全フレームをFFmpegでデコードし、PTSとDTS、音声サンプル数を照合した。意図しない重複と映像・音声の終端差は全4本で0。Windows Chromeでは各4か所をシークし、全編を連続再生した。WPF MediaPlayerでは各3か所をシークした。Windows標準プレーヤーアプリ自体の画面操作は検証範囲外。 [動画別受領証](results/phase8-1/videos.json)

## 共通コースの照合

公式Chromeの固定60 Hz・同一公開開発コース `OPEN-01` で、独立した152走行を記録した。AとBで同じDQN-C走行を再利用している。生存中は、各tickの速度、累積距離、スコア、昼夜、障害物の位置・寸法・高度・速度補正・出現順が一致した。衝突tickでは障害物と昼夜を照合し、衝突個体の速度・距離・スコアが最後の生存tickで停止することを確認した。終端姿勢を18 tickで薄くして消す。衝突時刻・スコアは記録値を用いる。

{chr(10).join(groups)}

共通背景はPER-Dのカメラ役の実走行から採った。恐竜のネイティブ描画命令を観測し、座標、使われたスプライト矩形、透明度を取得した。カメラ側で恐竜の描画だけを差し引き、独立した元の映像と同じ状態・描画命令を4,038 tickで照合。昼夜を含む9フレームに恐竜を戻す検査でRGB画素差は0。映像の半透明・着色は合成時の処理。 [モデル・一致範囲・背景の証跡](results/phase8-1/materials.json)

書き込みバッファのため準備時に一部の暫定SHA-256が閉じる前のバイト列を指していた。既存の走行を再実行せず、暫定ハッシュと一致する接頭部分、全tickの連続性、最終得点を検証して確定後のSHA-256を記録した。

## 演出とレビュー

- Aは最初のサボテンで6体が同時に衝突し、記録に従って集団が絞られる。BのDQN-Cは保存済みの全14保存点を使用。30万遷移点は3,373 tick、100万遷移点は337 tick。同じC系統でも生存時間が学習順に伸びるとは限らない。
- Cは固定GA-Cの第93・94世代、NEAT-Bの第43・44世代を各32個体で再生した。走行中の脱落と世代の選択を表示上で区別し、GAのエリートと親子、NEATの種と個体1242に加わったノード240を表示する。
- Dは全90秒でゲーム画面を表示する。24体のゴーストで開始し、DQN-Cの比較、実際に保存されたHDDQN-Dの探索、同じ公開コースの高速帯に進む。章切替は18フレームの縁取りで示す。走行上のタイトルは恐竜の軌跡から離して3秒以内に収めた。
- Phase 8の52ショット中、ゲーム画面のなかった場面は {sum(not r["game_visible"] for r in prior)} ショット・{sum(r["seconds"] for r in prior if not r["game_visible"])} 秒。各場面への編集案を記録した。今回の映像レビューは試作4本を対象とする。 [全52ショットの確認](results/phase8-1/editorial-review.json)

## テストと保全

- pytest {tests["pytest"]}。Ruff静的・フォーマット検査、pip checkを通過した。
- 既存の {preserved["historical_files"]:,} ファイル、チェックポイント {preserved["checkpoints_hashed"]:,} 件、Phase 7の受領証 {preserved["phase7_artifacts_hashed"]} 件、Phase 8完成品の {preserved["phase8_delivery"]["files"]} 成果物を照合した。 [監査結果](results/phase8-1/audit.json)
"""
    atomic_text(Path("docs/PHASE_8_1_REPORT.md"), body)
    atomic_text(root / "reports/PHASE_8_1_REPORT.md", body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    root = args.root
    stills = read(root / "verification/decoded-representatives.json")
    rows = []
    for name in NAMES:
        target, receipt = paths(root, name)
        row = read(receipt)
        if digest_file(target) != row["sha256"]:
            raise ValueError(f"prototype file differs: {name}")
        row.update(playback=playback(root, name, row), representative=stills[name])
        rows.append(row)
    viewer(root, rows)
    switched = verify_viewer(root)
    seal = root / "manifests/preservation.json"
    preserved = read(seal) if seal.exists() else audit(root, final=True)
    if seal.exists():
        current = audit(root, final=False)
        if any(preserved[k] != v for k, v in current.items()):
            raise ValueError("earlier outputs changed since the final checksum review")
    proof = root / "verification.json"
    tests = read(proof) if proof.exists() else verify(root)
    materials = public_materials(read(root / "manifests/ghosts.json"))
    old = review_original()
    save_json(root / "manifests/editorial-review.json", old)
    export = {
        "videos.json": dict(zip(NAMES, rows, strict=True)),
        "materials.json": materials,
        "audit.json": {"preservation": preserved, "tests": tests, "viewer": switched},
        "editorial-review.json": old,
    }
    verify_private_exports(export)
    for name, value in export.items():
        save_json(Path("docs/results/phase8-1") / name, value)
    report(root, rows, materials, preserved, tests, old)
    handoff = [
        root / "index.html",
        root / "reports/PHASE_8_1_REPORT.md",
        root / "previews/comparison.png",
    ]
    for name in NAMES:
        handoff.extend(
            (
                root / "renders" / f"{name}.mp4",
                root / "previews" / f"{name}-decoded.png",
                root / "timeline" / f"{name}.jsonl",
                root / "verification" / f"{name}-playback.json",
            )
        )
    save_json(
        root / "manifests/delivery.json",
        {
            "files": [
                {
                    "file": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": digest_file(path),
                }
                for path in handoff
            ]
        },
    )
    if args.publish:
        publish(
            root,
            base=BASE,
            phase_files=FILES,
            message="Prototype synchronized Chrome Dino ghost cohorts",
        )


if __name__ == "__main__":
    main()

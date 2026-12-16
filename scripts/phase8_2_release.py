"""Build the local screening package from the final encoded recut."""

import argparse
import html
from pathlib import Path
from time import monotonic, sleep

from phase7_playback import async_eval
from phase7_render import assets
from phase8_2_audit import ENDURANCE, ROOT
from phase8_2_render import CONFIG, MAIN, PREVIEW, PROTOTYPES, compile_edit
from phase8_2_verify import verified_movie
from phase8_release import minute_code
from phase8_review import exact_frame
from PIL import Image, ImageDraw

from chrome_dino.chromium_browser import ChromeDinoBrowser
from chrome_dino.cinema import FPS
from chrome_dino.cinema_final import chapter_rows, subtitles
from chrome_dino.cinema_visuals import BG, MUTED, TEAL, WHITE, text
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import atomic_text, require_build, save_json
from chrome_dino.genetic_training import read

THUMBNAIL = "thumbnails/ghost-survival.png"
ARCHIVE_LINK = "https://github.com/chisatohojo/Chrome_dino"
PICKS = (
    ("opening-start", 30, "24体のスタート"),
    ("opening-start", 276, "最初の衝突・6体脱落"),
    ("opening-start", 318, "赤い残像は生存数の集計外"),
    ("dqn-early", 19, "DQN-Cの14保存点"),
    ("dqn-turn", -1, "DQN-C・30万遷移点の終端"),
    ("held-exploration", 185, "学習時の探索記録"),
    ("per-cohort", 650, "HDDQNとPERの共通コース"),
    ("ga93", 270, "GA-Cの32個体"),
    ("ga94", 150, "GA-Cの第94世代"),
    ("neat44", 120, "NEAT-Bの親子と構造変異"),
    ("cnn-success", 300, "CNNの画像入力と全層の反応"),
    ("cnn-night", -1, "CNNの夜間走行"),
    ("million", 680, "100万遷移枠"),
    ("double-budget", 300, "200万遷移枠"),
    ("f001-night", 400, "F001の高速走行"),
    ("f001-finish", -1, "5,238点・評価上限の結果表示"),
)


def metadata(root, proof, shots):
    chapter_text = "\n".join(f"{minute_code(c['frame'])} {c['title']}" for c in proof["chapters"])
    atomic_text(root / "publishing/chapters.txt", chapter_text + "\n")
    save_json(root / "publishing/chapters.json", proof["chapters"])
    atomic_text(root / "subtitles/ja.srt", subtitles(shots))
    atomic_text(
        root / "publishing/title.txt", "24体のAIが同時に走ったら？｜Chrome Dino学習の記録\n"
    )
    atomic_text(
        root / "publishing/description.txt",
        f"""24体のAIが同じコースでスタート。最初のサボテンで6体が脱落します。
固定60 Hzで採った独立した公式Chrome走行を、障害物・速度・昼夜が一致する範囲で同期合成しました。

DQN-Cの14保存点を追い、Double DQN、行動保持型探索、割引率、優先度付き経験再生を比較します。GAとNEATでは世代内の衝突と世代交代を追い、CNNでは公式画面の4枚の入力から特徴マップと行動までを可視化します。学習時の探索ログと、保存したモデルの評価走行は画面で識別できます。

最終128コースでは、学習済みモデルの最高中央値は100万遷移枠のPER-Eで853.5点でした。PER-Dの5,238点は、別モデルの単一走行が18,000 tick・300秒の評価上限に達した記録です。本編のPER-Dは等速の抜粋で、切り替えを字幕に示しています。終端のChrome内蔵メーターは5,200点到達時の点滅表示中で、画面下の5,238点が距離状態に基づく評価スコアです。連続走行は300秒の番外編で視聴できます。

{chapter_text}

研究方法、凍結評価、制作手順
{ARCHIVE_LINK}

ゲーム画面　Google Chrome 内蔵 Dinosaur Game・The Chromium Authors
研究、可視化、編集、合成音楽・効果音　Chrome_dinoプロジェクト
公式Chromeのゲーム画面を用いた独立研究です。
""",
    )
    old_rights = root.parent / "phase8/publishing/credits-and-rights.md"
    rights = old_rights.read_text(encoding="utf-8")
    atomic_text(
        root / "publishing/credits-and-rights.md",
        rights + "\n## Phase 8.2 改訂版\n\n"
        "承認済みの独立Chrome走行を合成。音楽とジャンプ・脱落・上限到達音は同じ合成音源を使う。"
        "300秒の番外編はPhase 8のMP4と同じバイト列。ゲーム画面・スプライトを含む公開や収益化の"
        "利用根拠は引き続き確認を要する。\n",
    )


def make_thumbnail(source, target):
    board = Image.new("RGB", (1280, 720), BG)
    draw = ImageDraw.Draw(board)
    draw.rectangle((42, 41, 60, 65), fill=TEAL)
    text(draw, 78, 40, "CHROME DINO", 26, TEAL, "mono")
    text(draw, 44, 105, "24体のAI", 94, WHITE, "bold")
    text(draw, 47, 229, "何体が跳べる？", 63, TEAL, "bold")
    text(draw, 49, 322, "同じコースで走った保存モデル", 25, MUTED)
    with Image.open(source) as movie:
        motion = movie.crop((68, 174, 1852, 620)).resize((1192, 298), Image.Resampling.LANCZOS)
        focus = movie.crop((1208, 655, 1860, 979)).resize((384, 191), Image.Resampling.LANCZOS)
    draw.rectangle((41, 385, 1238, 689), fill=TEAL)
    board.paste(motion, (44, 388))
    board.paste(focus, (850, 132))
    board.save(target, optimize=True)


def illustrations(root, movie, shots):
    section = root / "previews/frames"
    section.mkdir(exist_ok=True)
    used = {s.scene.id: s for s in shots}
    flags = []
    for i, (key, offset, label) in enumerate(PICKS, 1):
        shot = used[key]
        frame = shot.start + offset if offset >= 0 else shot.stop - 1
        output = section / f"{i:02}-{key}.png"
        if not output.exists():
            exact_frame(movie, frame, output)
        with Image.open(output) as image:
            if image.size != (1920, 1080):
                raise ValueError("representative still was not extracted from the main encode")
        flags.append(
            {
                "frame": frame,
                "label": label,
                "file": output.relative_to(root).as_posix(),
                "sha256": digest_file(output),
            }
        )
    make_thumbnail(root / flags[1]["file"], root / THUMBNAIL)
    save_json(
        root / "verification/frames.json",
        {
            "movie_sha256": digest_file(movie),
            "frames": flags,
            "thumbnail_sha256": digest_file(root / THUMBNAIL),
        },
    )
    return flags


STYLE = """
:root{color-scheme:dark;background:#0c111b;color:#f3f7ff;font-family:Meiryo,system-ui,sans-serif}
body{margin:auto;max-width:1310px;padding:22px clamp(12px,3vw,38px) 44px}
h1{font-size:clamp(25px,4vw,48px);margin:8px 0 12px}h2{font-size:18px}
nav,footer{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0 18px}
button{font:inherit;color:inherit;cursor:pointer;background:#141d2b;border:1px solid #354759;
border-radius:7px;padding:9px 12px}
button[aria-pressed=true],button:hover,button:focus-visible{border-color:#54e1cc;color:#54e1cc}
main{display:grid;grid-template-columns:minmax(0,1fr) 239px;gap:14px}
video{width:100%;display:block;aspect-ratio:16/9;background:#05090e;border-radius:9px}
aside button{display:flex;gap:8px;text-align:left;width:100%;font-size:13px;margin-bottom:4px}
time,a{color:#54e1cc}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,250px),1fr));gap:12px}
figure{margin:0;background:#141d2b;padding:6px;border-radius:7px}
figure img{display:block;width:100%;aspect-ratio:16/9;object-fit:cover}
figcaption{font-size:13px;padding:6px 3px}
@media(max-width:800px){main{grid-template-columns:1fr}aside{display:grid;gap:5px;
grid-template-columns:1fr 1fr}}
"""


def viewer(root, proof, flags):
    labels = (
        (f"renders/{MAIN}.mp4", f"本編  {minute_code(proof['frames'])}"),
        (f"previews/{PREVIEW}.mp4", "720p 確認用"),
        (f"renders/{ENDURANCE}.mp4", "番外編  05:00"),
    )
    nav = "".join(
        f'<button type="button" data-video="{name}" aria-pressed="{str(i == 0).lower()}">{label}</button>'
        for i, (name, label) in enumerate(labels)
    )
    chapters = "".join(
        f'<button type="button" data-time="{row["frame"] / FPS}"><time>{minute_code(row["frame"])}</time>'
        f"{html.escape(row['title'])}</button>"
        for row in proof["chapters"]
    )
    frames = "".join(
        f'<figure><a href="{row["file"]}"><img src="{row["file"]}" loading="lazy" alt=""></a>'
        f"<figcaption><time>{minute_code(row['frame'])}</time> {html.escape(row['label'])}</figcaption></figure>"
        for row in flags
    )
    files = (
        *labels,
        ("subtitles/ja.srt", "日本語SRT"),
        ("publishing/chapters.txt", "チャプター"),
        ("publishing/description.txt", "YouTube概要欄"),
        (THUMBNAIL, "サムネイル"),
        ("publishing/credits-and-rights.md", "クレジット・権利条件"),
    )
    links = " · ".join(f'<a href="{name}">{label}</a>' for name, label in files)
    atomic_text(
        root / "index.html",
        f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chrome Dino AI | 改訂版本編</title><style>{STYLE}</style>
<h1>24体のAIが同時に走ったら？</h1>
<nav aria-label="動画">{nav}</nav>
<main><video controls playsinline preload="metadata" src="{labels[0][0]}" poster="{THUMBNAIL}"></video>
<aside aria-label="本編チャプター">{chapters}</aside></main>
<footer>{links}</footer>
<h2>代表フレーム</h2><section class="gallery">{frames}</section>
<script>
const v = document.querySelector('video');
const picks = [...document.querySelectorAll('[data-video]')];
function select(path, start) {{
  for (const p of picks) p.setAttribute('aria-pressed', String(p.dataset.video === path));
  if (path !== v.getAttribute('src')) {{
    v.poster = path.endsWith('endurance.mp4') ? '' : '{THUMBNAIL}';
    v.src = path;
  }}
  if (start !== undefined) {{v.currentTime = start; v.play().catch(() => {{}});}}
}}
for (const p of picks) p.onclick = () => select(p.dataset.video);
for (const c of document.querySelectorAll('[data-time]')) c.onclick = () =>
  select(picks[v.getAttribute('src') === picks[1].dataset.video ? 1 : 0].dataset.video,
         Number(c.dataset.time));
</script></html>
""",
    )


def check_player_page(root, proof):
    with ChromeDinoBrowser() as browser:
        require_build(browser.identity)
        browser._socket.settimeout(12)
        browser._cdp("Page.navigate", {"url": (root / "index.html").absolute().as_uri()})
        until = monotonic() + 4
        while not browser.evaluate("Boolean(document.querySelector('video'))"):
            if monotonic() >= until:
                raise TimeoutError("local Chrome player page did not open")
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
          const picks = [...document.querySelectorAll('[data-video]')], movies = [];
          for (const i of [1, 2]) {
            const metadata = once('loadedmetadata'); picks[i].click(); await metadata;
            await v.play(); await new Promise(ok => v.requestVideoFrameCallback(ok)); v.pause();
            movies.push([v.videoWidth, v.videoHeight, v.duration]);
          }
          const chapters = [...document.querySelectorAll('[data-time]')];
          const seeked = once('seeked'); chapters[5].click(); await seeked; v.pause();
          return {movies, main: v.duration, reached: v.currentTime,
                  expected: Number(chapters[5].dataset.time), chapters: chapters.length,
                  stills: document.querySelectorAll('figure img').length,
                  links: [...document.querySelectorAll('footer a')].map(a => a.getAttribute('href'))};
        })()""",
        )
    if (
        result["movies"] != [[1280, 720, proof["duration_s"]], [1920, 1080, 300]]
        or result["main"] != proof["duration_s"]
        or abs(result["reached"] - result["expected"]) > 0.2
        or result["chapters"] != len(proof["chapters"])
        or result["stills"] != len(PICKS)
        or any(not (root / link).is_file() for link in result["links"])
    ):
        raise ValueError("local viewer failed a video, still, link or chapter check")
    save_json(root / "verification/local-viewer.json", result)


def release(root):
    movie, proof = verified_movie(root, MAIN)
    verified_movie(root, PREVIEW)
    shots, _ = compile_edit(read(CONFIG), read(PROTOTYPES), assets(root.parent / "phase8"))
    if chapter_rows(shots) != proof["chapters"]:
        raise ValueError("release metadata must follow the encoded edit")
    metadata(root, proof, shots)
    flags = illustrations(root, movie, shots)
    viewer(root, proof, flags)
    check_player_page(root, proof)
    print("Release and three local player choices verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    release(parser.parse_args().root)

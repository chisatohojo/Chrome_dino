"""Assemble the local documentary player and publication preparations."""

import argparse
import html
from pathlib import Path

from phase8_render import ENDURANCE, MAIN, PREVIEW, inputs
from phase8_review import verify_edit
from PIL import Image, ImageDraw

from chrome_dino.cinema import FPS
from chrome_dino.cinema_final import DocumentaryStudio
from chrome_dino.cinema_visuals import BG, MUTED, TEAL, WHITE, Research, panel, text
from chrome_dino.evaluation import atomic_text
from chrome_dino.genetic_training import read

TITLE_JA = "AIにChrome Dinoを3,600万ステップ学習させてみた"
TITLE_EN = "I Trained AI to Play Chrome Dino for 36 Million Steps"
REPO = "https://github.com/chisatohojo/Chrome_dino"
CHROME_TERMS = "https://www.google.com/chrome/terms/"
CHROMIUM_LICENSE = (
    "https://github.com/chromium/chromium/blob/0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c/LICENSE"
)
CHROMIUM_ART = "https://chromium.googlesource.com/chromium/src/+/refs/heads/main/components/neterror/resources/neterror.html"
GOOGLE_BRAND = "https://partnermarketinghub.withgoogle.com/brands/google/overview/"
FONT_FAQ = "https://learn.microsoft.com/en-us/typography/fonts/font-faq"
YOUTUBE_CHAPTERS = "https://support.google.com/youtube/answer/9884579?hl=en"


def minute_code(frames):
    minutes, seconds = divmod(frames // FPS, 60)
    return f"{minutes:02d}:{seconds:02d}"


def metadata(root, proof):
    publishing = root / "publishing"
    chapter_text = "\n".join(f"{minute_code(c['frame'])} {c['title']}" for c in proof["chapters"])
    atomic_text(publishing / "chapters.txt", chapter_text + "\n")
    atomic_text(
        publishing / "titles.txt",
        f"本編・日本語\n{TITLE_JA}\n\n本編・英語\n{TITLE_EN}\n\n"
        "番外編・日本語\nChrome Dino AIの300秒走行｜PER-D 5,238点\n\n"
        "番外編・英語\nChrome Dino AI — 300-Second PER-D Run, 5,238 Points\n",
    )
    atomic_text(
        publishing / "description.txt",
        f"""最初のサボテンで衝突するAIは、ニューラルネットワークのどこを変えながら、障害物を越えるようになるのでしょうか。保存済みのモデルを実際のChromeで再生し、入力・活性・選択行動を走行と並べて見ます。

3,600万学習遷移は、DQN、Double DQN、HDDQN、G995、PER、固定構造GA、NEAT、CNNの30独立学習系統の合計です。学習済み方策で最終128コースの最高中央値はPER-Eの853.5点でした。PER-Dの5,238点は、別モデルの1走行が18,000 tick・300秒の評価上限に達した記録です。固定ルールRule v2の中央値は3,283.5点でした。

研究方法、凍結した評価結果、映像の再現手順
{REPO}

{chapter_text}

映像出典　Google Chrome 内蔵 Dinosaur Game・The Chromium Authors
研究、可視化、編集、オリジナル音楽と効果音　Chrome_dinoプロジェクト
Google Chromeのゲーム画面を用いた独立研究です。
""",
    )
    atomic_text(
        publishing / "endurance-description.txt",
        f"""PER-Dを保存済みのコースF001で再生した300秒の等速走行です。18,000 tickの評価上限に達した時点で5,238点でした。本編とは別に、終端までの走行を収録しています。

評価結果と再現手順
{REPO}

ゲーム画面　Google Chrome 内蔵 Dinosaur Game・The Chromium Authors
Chrome_dinoプロジェクトによる独立研究です。
""",
    )
    atomic_text(
        publishing / "credits-and-rights.md",
        f"""# クレジットと利用条件

| 使用素材 | 出典・取り扱い |
| --- | --- |
| ゲーム画面とサムネイル内のゲーム部分 | インストール済みGoogle Chrome 158.0.8127.108のDinosaur Gameを収録。Chromium Authorsを映像と概要欄に記載。公開判断の項目は下記参照。 |
| NN可視化、グラフ、編集 | Chrome_dinoプロジェクトのコード、凍結した研究データ、保存済みネットワークを使用。 |
| 本編の音楽と効果音 | `cinema_sound.py` でプロジェクト用に合成。章切替・ジャンプ・衝突・上限到達の音を対応フレームに配置。 |
| 番外編の音声 | Phase 7の無音AAC-LCを再利用。 |
| 文字 | WindowsのMeiryoとConsolasを画像にラスタライズ。フォント本体の埋め込みと配布は対象外。 |
| エンコーダ | 利用環境にあるFFmpeg 9.1 essentials。FFmpeg実行ファイルとChromeの配布物は同梱対象外。 |

ChromiumのソースにはBSD形式のライセンスがあり、上流のオフラインページにゲーム用スプライトの参照を確認した。収録元はインストール済みGoogle Chromeで、上流ソースのライセンスだけから、そのChromeが表示した全素材の一般公開・収益化までの許諾は確定できなかった。動画とサムネイルはローカル完成品。公開版にはゲーム映像の利用根拠の確認を残す。Googleの名称は出典の識別に使い、本編と説明欄に独立研究と記載した。 [Chrome追加利用規約]({CHROME_TERMS}) · [Chromium LICENSE]({CHROMIUM_LICENSE}) · [上流のゲーム画像参照]({CHROMIUM_ART}) · [Googleブランドガイド]({GOOGLE_BRAND})

Windowsの書体は字幕・図表・サムネイル上の画素として出力した。 [MicrosoftのフォントFAQ]({FONT_FAQ})

チャプターは完成タイムラインから生成した。 [YouTubeチャプター仕様]({YOUTUBE_CHAPTERS})
""",
    )


def thumbnail(root):
    shots, media = inputs(root)
    shot = next(s for s in shots if s.scene.id == "cold-fast")
    track = shot.scene.tracks[0]
    material = media[track.asset]
    frame = 12000 - track.start
    actual = DocumentaryStudio(
        shot.scene, {track.asset: material}, Research(), "PER-D / F001"
    ).render(frame)
    pic = Image.new("RGB", (1280, 720), BG)
    draw = ImageDraw.Draw(pic)
    draw.rectangle((45, 43, 67, 71), fill=TEAL)
    text(draw, 84, 45, "CHROME DINO", 25, TEAL, "mono")
    text(draw, 51, 123, "AIはどう跳ぶ？", 90, WHITE, "bold")
    text(draw, 56, 249, "3,600万ステップ", 44, TEAL, "bold")
    text(draw, 57, 320, "保存モデルの実走行とNN活性", 21, MUTED)
    panel(draw, (816, 38, 1235, 377))
    actual_graph = actual.crop((1205, 189, 1850, 733)).resize((386, 326), Image.Resampling.LANCZOS)
    pic.paste(actual_graph, (831, 44))
    draw.rectangle((45, 396, 1235, 700), fill=TEAL)
    pic.paste(material.rgb(12000, (1184, 296)), (48, 400))
    folder = root / "thumbnails"
    folder.mkdir(exist_ok=True)
    pic.save(folder / "chrome-dino-ai.png", optimize=True)


def viewer(root, proof):
    picks = "".join(
        f'<button type="button" data-time="{row["frame"] / FPS:g}"><time>{minute_code(row["frame"])}</time>'
        f"<span>{html.escape(row['title'].split(' / ')[-1])}</span></button>"
        for row in proof["chapters"]
    )
    atomic_text(
        root / "index.html",
        f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chrome Dino AI — 完成映像</title>
<style>
:root {{color-scheme:dark;background:#0b1018;color:#f2f7fc;font-family:Meiryo,system-ui,sans-serif}}
body {{margin:auto;max-width:1320px;padding:29px clamp(15px,3vw,40px) 48px}}
h1 {{margin:3px 0 15px;font-size:clamp(26px,4vw,49px);line-height:1.22}} p {{color:#adbecf;margin:0 0 16px}}
nav {{display:flex;gap:9px;margin:15px 0;flex-wrap:wrap}}
button {{cursor:pointer;color:inherit;background:#141d2b;border:1px solid #33495a;border-radius:8px;padding:10px 12px;font:inherit}}
button[aria-pressed=true],button:hover,button:focus-visible {{border-color:#54e1cc;color:#54e1cc}}
main {{display:grid;gap:18px;grid-template-columns:minmax(0,1fr) 245px}}
video {{display:block;width:100%;aspect-ratio:16/9;background:#000;border:1px solid #324657;border-radius:12px}}
h2 {{font-size:15px;margin:0 0 8px;color:#adbecf}}
aside button {{display:flex;text-align:left;align-items:baseline;gap:13px;width:100%;margin-bottom:6px;font-size:13px}}
time {{color:#54e1cc;font-family:Consolas,monospace}}
a {{color:#54e1cc}} footer {{color:#adbecf;margin-top:22px;line-height:1.9}}
@media(max-width:850px) {{main {{grid-template-columns:1fr}} aside {{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px}} aside h2 {{grid-column:1/-1}}}}
</style>
<h1>AI Learns to Play Chrome Dino</h1>
<p>保存済みモデルのニューラルネットワークと公式Chromeの走行をたどる独立研究。</p>
<nav aria-label="動画を選択">
  <button type="button" data-video="{MAIN}" aria-pressed="true">本編　10:00</button>
  <button type="button" data-video="{ENDURANCE}" aria-pressed="false">番外編　5:00</button>
</nav>
<main><video id="screen" controls playsinline preload="metadata" src="renders/{MAIN}.mp4" poster="thumbnails/chrome-dino-ai.png"></video>
<aside id="chapters" aria-label="本編チャプター"><h2>本編の章</h2>{picks}</aside></main>
<footer><a href="renders/{MAIN}.mp4">本編MP4</a> · <a href="renders/{ENDURANCE}.mp4">番外編MP4</a> ·
<a href="previews/{PREVIEW}.mp4">720pプレビュー</a> · <a href="subtitles/ja.srt">日本語SRT</a> ·
<a href="thumbnails/chrome-dino-ai.png">サムネイル</a> · <a href="publishing/description.txt">概要欄</a> ·
<a href="publishing/credits-and-rights.md">クレジット・利用条件</a></footer>
<script>
const main = '{MAIN}', player = document.querySelector('video');
const picks = [...document.querySelectorAll('[data-video]')];
function setVideo(name, start) {{
  for (const pick of picks) pick.setAttribute('aria-pressed', String(pick.dataset.video === name));
  if (!player.getAttribute('src').endsWith('/' + name + '.mp4')) {{
    player.poster = name === main ? 'thumbnails/chrome-dino-ai.png' : 'previews/E-endurance.png';
    player.src = 'renders/' + name + '.mp4';
  }}
  if (start !== undefined) player.currentTime = start;
}}
for (const pick of picks) pick.addEventListener('click', () => setVideo(pick.dataset.video));
for (const marker of document.querySelectorAll('[data-time]')) {{
  marker.addEventListener('click', () => {{ setVideo(main, Number(marker.dataset.time)); player.play(); }});
}}
</script></html>
""",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase8"))
    parser.add_argument("--thumbnail-only", action="store_true")
    args = parser.parse_args()
    if args.thumbnail_only:
        thumbnail(args.root)
    else:
        _, proof, _ = verify_edit(args.root, MAIN)
        thumbnail(args.root)
        metadata(args.root, proof)
        viewer(args.root, proof)
        if not read(args.root / "verification" / f"{ENDURANCE}.json")["verified_reuse"]:
            raise ValueError("the local player requires the verified endurance master")

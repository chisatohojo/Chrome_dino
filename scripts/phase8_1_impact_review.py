"""Verify and package the A/D collision-effects review without rewriting the approved cuts."""

import argparse
import json
from pathlib import Path

from phase7_playback import player
from phase8_1_audit import ROOT
from phase8_1_render import IMPACT_NAMES, Sources, edit, events, paths, plan_line, source_tick
from phase8_review import exact_frame

from chrome_dino.cinema import SAMPLES_PER_FRAME
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import atomic_text, save_json
from chrome_dino.genetic_training import read

LABELS = ("A　集団サバイバル", "D　新しい冒頭90秒")
STILLS = (("A-first-impact.png", 273), ("D-late-impact.png", 4776))


def preserve(folder):
    items = read(folder / "manifests/delivery.json")["files"]
    for entry in items:
        target = folder / entry["file"]
        if target.stat().st_size != entry["bytes"] or digest_file(target) != entry["sha256"]:
            raise ValueError(f"prior deliverable changed: {entry['file']}")
    return len(items)


def verify_timeline(root, output, name):
    revised, receipt = paths(output, name)
    proof = read(receipt)
    timeline = output / "timeline" / f"{name}.jsonl"
    if digest_file(revised) != proof["sha256"] or digest_file(timeline) != proof["map_sha256"]:
        raise ValueError("impact movie or timeline differs from the render receipt")
    shots = edit(name, impact=True)
    sources = Sources(root, shots)
    offset = 0
    actual_events = []
    with (
        timeline.open(encoding="utf-8") as updated,
        (root / "timeline" / f"{name}.jsonl").open(encoding="utf-8") as prior,
    ):
        for shot in shots:
            view = sources.view(shot)
            last_tick = None
            for i in range(shot["frames"]):
                tick = source_tick(shot, i)
                old = json.loads(next(prior))
                new = json.loads(next(updated))
                if new != plan_line(view, shot, i, tick, offset):
                    raise ValueError(f"impact pose differs at frame {offset + i}")
                fields = ("frame", "sample", "shot", "tick", "rate", "alive", "out", "action")
                if any(new.get(key) != old.get(key) for key in fields):
                    raise ValueError(
                        f"game clock, actual input or survivor count changed at frame {offset + i}"
                    )
                event = view.collisions.get(tick)
                if event and tick != last_tick:
                    actual_events.append(
                        {
                            "frame": offset + i,
                            "tick": tick,
                            "count": event.count,
                            "markers": len(event.markers),
                            "survivors": new["alive"],
                        }
                    )
                last_tick = tick
            offset += shot["frames"]
        if (
            next(updated, None) is not None
            or next(prior, None) is not None
            or offset != proof["frames"]
        ):
            raise ValueError("prototype clock lengths differ")
    wav_cues = read(output / "audio" / f"{name}-cues.json")
    expected_cues = [
        {"frame": f, "sample": f * SAMPLES_PER_FRAME, "type": k, "shot": s, "tick": t}
        for f, k, s, t in events(shots, sources)
    ]
    if wav_cues != expected_cues:
        raise ValueError("dropout sound cues and first presentation frames disagree")
    audible = {entry["frame"] for entry in wav_cues if entry["type"] == "dropout"}
    for event in actual_events:
        event["sound"] = event["frame"] in audible
    if actual_events[0] != {
        "frame": 270,
        "tick": 270,
        "count": 6,
        "markers": 1,
        "survivors": 18,
        "sound": True,
    }:
        raise ValueError("the initial six-member dropout no longer matches its real collision")
    return proof, actual_events


def finish(root):
    output = root / "impact-review"
    previous = {"phase8-1": preserve(root), "phase8": preserve(root.parent / "phase8")}
    figures = []
    movies = {}
    for name, (filename, frame), title in zip(IMPACT_NAMES, STILLS, LABELS, strict=True):
        target, _ = paths(output, name)
        proof, dropout = verify_timeline(root, output, name)
        picture = output / "previews" / filename
        if not picture.is_file():
            exact_frame(target, frame, picture)
        receipt = output / "verification" / f"{name}-playback.json"
        if receipt.is_file():
            playback = read(receipt)
            if playback["sha256"] != proof["sha256"] or not playback["continuous"]["ended"]:
                raise ValueError("cached Chrome playback belongs to a different video")
        else:
            playback = player(output, name, proof, endurance=True)
            playback["sha256"] = proof["sha256"]
            save_json(receipt, playback)
        movies[name] = {
            **proof,
            "dropouts": dropout,
            "playback": playback,
            "representative": {
                "file": f"previews/{filename}",
                "frame": frame,
                "sha256": digest_file(picture),
            },
        }
        figures.append(f"""<section><h2>{title} <time>{proof["duration_s"]:g}秒</time></h2>
<video controls playsinline preload="metadata" poster="previews/{filename}" src="renders/{name}.mp4"></video>
<p><a href="renders/{name}.mp4">MP4</a> · <a href="previews/{filename}">衝突場面の静止画</a></p></section>""")
    if previous != {"phase8-1": preserve(root), "phase8": preserve(root.parent / "phase8")}:
        raise ValueError("the previous deliverable inventory changed during review")
    save_json(output / "verification/review.json", {"movies": movies, "preserved": previous})
    atomic_text(
        output / "index.html",
        f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chrome Dino　試作A・D 脱落演出</title>
<style>
:root {{color-scheme:dark;background:#0b1018;color:#eff5fc;font-family:Meiryo,system-ui,sans-serif}}
body {{max-width:1440px;margin:auto;padding:25px clamp(16px,4vw,46px)}}
h1 {{font-size:clamp(24px,4vw,47px);margin:0 0 9px}} p,time {{color:#acbdce}}
main {{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}}
h2 {{font-size:clamp(18px,2vw,25px)}} time {{font-size:.65em}} video {{width:100%;aspect-ratio:16/9;border-radius:10px}}
a {{color:#54e1cc}} @media(max-width:900px) {{main {{grid-template-columns:1fr}}}}
</style>
<h1>Chrome Dino　脱落演出のレビュー</h1>
<p>最初の6体の衝突はゲーム内4.50秒。生存数が24から18に切り替わります。</p>
<main>{"".join(figures)}</main>
<p><a href="verification/review.json">再生・同期の検証記録</a> · <a href="../index.html">元の試作A〜D</a></p>
<script>const clips=[...document.querySelectorAll('video')]; for(const v of clips) v.addEventListener('play',()=>{{for(const o of clips) if(o!==v)o.pause()}})</script></html>
""",
    )
    print("Impact A/D review complete", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    finish(args.root)

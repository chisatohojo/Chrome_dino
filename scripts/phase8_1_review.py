"""Cross-check source ticks and decoded prototype frames for editorial review."""

import argparse
import json
from pathlib import Path

import numpy as np
from phase8_1_audit import ROOT
from phase8_1_render import NAMES, Sources, edit, paths, plan_line, source_tick
from phase8_render import CONFIG as PHASE8
from phase8_review import exact_frame
from PIL import Image, ImageDraw

from chrome_dino.cinema_visuals import BG, TEAL, WHITE, text
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read

SAMPLES = {
    NAMES[0]: ("opening-pack", 296),
    NAMES[1]: ("dqn-cohort", 625),
    NAMES[2]: ("neat-44", 305),
    NAMES[3]: ("d-fast", 840),
}

EXPLANATION_EDITS = {
    "film-title": "最初の脱落前にゲーム上へ3秒のタイトルを重ねる",
    "decision-map": "ジャンプへ切り替わる場面で、27入力・隠れ層・Q値を並置する",
    "reward": "生存・距離・衝突の報酬を、対応する走行場面に短く重ねる",
    "hold-stats": "HDDQNの探索ログと、Warm-upの通過数・分母を並べる",
    "per-focus": "PER-Eの保存走行と、バッファ・抽選・補正の4指標を並べる",
    "eval-design": "評価走行を続けながら、開発選択・凍結・128コースを3行で示す",
    "eval-methods": "100万枠の8方式を比較する表を走行の隣へ置き、読み取り時間を確保する",
    "eval-per": "PER-Eの中央値とPER-Dの単一走行を、それぞれ該当する映像に添える",
    "eval-cost": "生存・回避・計算コストを走行に並べ、単位と評価枠を維持する",
    "eval-scale": "30系統と36M遷移の集計を1本の走行上に短く表示する",
    "endurance-outcome": "F001終端に得点、ゲーム内時刻、評価上限の説明を重ねる",
    "credits": "最後の走行の脇に短いクレジットを重ねる",
}


def review_original():
    result = []
    for chapter in read(PHASE8)["chapters"]:
        for shot in chapter["shots"]:
            graphic = shot.get("graph")
            if shot["id"] in EXPLANATION_EDITS:
                direction = EXPLANATION_EDITS[shot["id"]]
            elif graphic:
                direction = "走行に統計を並置する。最終集計と尺度が読める時間を確保する"
            elif not shot.get("tracks"):
                direction = "走行開始後にタイトルを重ねる"
            elif shot.get("layout") == "split":
                direction = "同期を照合済みの個体は合成する。各走行に個別表示も用意する"
            else:
                direction = "公式Chromeを大きく表示し、注目モデルの説明は隣接欄に置く"
            result.append(
                {
                    "chapter": chapter["id"],
                    "shot": shot["id"],
                    "title": shot["title"],
                    "seconds": shot["seconds"],
                    "game_visible": bool(shot.get("tracks")),
                    "edit": direction,
                }
            )
    if len(result) != 52:
        raise ValueError("approved Phase 8 edit no longer has 52 shots")
    return result


def validate(root, name):
    movie, received = paths(root, name)
    proof = read(received)
    timeline = root / "timeline" / f"{name}.jsonl"
    if proof["sha256"] != digest_file(movie) or proof["map_sha256"] != digest_file(timeline):
        raise ValueError(f"the render and the frame map disagree for {name}")
    shots = edit(name)
    sources = Sources(root, shots)
    offset = 0
    chosen, index = SAMPLES[name]
    file = root / "previews" / f"{name}-decoded.png"
    result = None
    with timeline.open(encoding="utf-8") as log:
        for shot in shots:
            view = sources.view(shot)
            for i in range(shot["frames"]):
                tick = source_tick(shot, i)
                printed = json.loads(next(log))
                if printed != plan_line(view, shot, i, tick, offset):
                    raise ValueError(
                        f"prototype map differs from the actual epoch at frame {offset + i}"
                    )
            if shot["id"] == chosen:
                if not file.exists():
                    exact_frame(movie, offset + index, file)
                reference = np.asarray(
                    view.render(index, source_tick(shot, index)), dtype=np.float32
                )
                with Image.open(file) as actual:
                    delta = reference - np.asarray(actual.convert("RGB"), dtype=np.float32)
                psnr = float(10 * np.log10(255**2 / max(float(np.square(delta).mean()), 1e-10)))
                if psnr < 31:
                    raise ValueError(
                        f"encoded frame differs from the composited state: {name} ({psnr:.2f} dB)"
                    )
                result = {
                    "frame": offset + index,
                    "file": file.relative_to(root).as_posix(),
                    "sha256": digest_file(file),
                    "rgb_psnr_db": round(psnr, 2),
                }
            offset += shot["frames"]
        if next(log, None) is not None or offset != proof["frames"] or not result:
            raise ValueError("prototype frame map or representative frame is incomplete")
    return result


def review(root):
    source = read(root / "manifests/ghosts.json")
    for cell, expected in source["sprites"].items():
        if digest_file(root / "assets/sprites" / f"{cell}.png") != expected:
            raise ValueError("local native sprite cell differs from capture evidence")
    original = review_original()
    save_json(root / "manifests/editorial-review.json", original)
    frames = {name: validate(root, name) for name in NAMES}
    canvas = Image.new("RGB", (1320, 824), BG)
    draw = ImageDraw.Draw(canvas)
    for i, (name, row) in enumerate(frames.items()):
        x, y = 16 + i % 2 * 653, 18 + i // 2 * 401
        text(draw, x, y, name, 23, TEAL, "mono")
        text(draw, x + 638, y + 2, f"frame {row['frame']:,}", 16, WHITE, "mono", "rt")
        with Image.open(root / row["file"]) as image:
            canvas.paste(image.resize((640, 360), Image.Resampling.LANCZOS), (x, y + 31))
    canvas.save(root / "previews/comparison.png")
    save_json(root / "verification/decoded-representatives.json", frames)
    print("Source timelines verified", frames, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    review(args.root)

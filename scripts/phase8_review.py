"""Verify the documentary edit, subtitle parity and review frames from the encoded preview."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from phase7_render import assets
from phase8_render import CONFIG, PREVIEW, inputs, media_for, output_paths
from PIL import Image, ImageDraw

from chrome_dino.cinema import FPS, SAMPLES_PER_FRAME
from chrome_dino.cinema_codec import tool
from chrome_dino.cinema_final import DocumentaryStudio, chapter_rows, documentary, subtitles
from chrome_dino.cinema_visuals import BG, MUTED, WHITE, Research, text
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read

REVIEW_SHOTS = (
    ("cold-start", "cold-fast"),
    ("observations", "decision-map"),
    ("dqn-twentyfive", "dqn-side"),
    ("hold-actual", "per-focus"),
    ("ga-generation", "neat-mutation"),
    ("cnn-success", "cnn-twilight"),
    ("eval-methods", "eval-per"),
    ("endurance-birds", "endurance-outcome"),
    ("ending-replay", "credits"),
)


def verify_edit(root, name):
    video, receipt = output_paths(root, name)
    proof = read(receipt)
    shots = documentary(read(CONFIG), assets(root))
    mapping = root / "timeline" / f"{name}.jsonl"
    srt = root / "subtitles/ja.srt"
    if (
        proof["sha256"] != digest_file(video)
        or proof["map_sha256"] != digest_file(mapping)
        or proof["config_sha256"] != digest_file(CONFIG)
        or proof["subtitle_sha256"] != digest_file(srt)
        or srt.read_text(encoding="utf-8") != subtitles(shots)
        or proof["chapters"] != chapter_rows(shots)
    ):
        raise ValueError(
            "documentary file, edit or burned-in subtitle sources differ from the receipt"
        )
    with mapping.open(encoding="utf-8") as rows:
        for shot in shots:
            for i in range(shot.scene.frames):
                row = json.loads(next(rows))
                expect = {
                    "frame": shot.start + i,
                    "audio_start_sample": (shot.start + i) * SAMPLES_PER_FRAME,
                    "chapter": shot.chapter,
                    "cut": shot.cut and i == 0,
                    **shot.scene.mapping(i),
                }
                if row != expect:
                    raise ValueError(
                        f"source tick/audio map differs at output frame {shot.start + i}"
                    )
        if next(rows, None) is not None or shots[-1].stop != proof["frames"]:
            raise ValueError("mapping has a different number of frames from the master")
    return video, proof, {shot.scene.id: shot for shot in shots}


def review_images(root):
    video, proof, shots = verify_edit(root, PREVIEW)
    folder = root / "verification/preview-frames"
    folder.mkdir(exist_ok=True)
    samples = {}
    for pair in REVIEW_SHOTS:
        for identifier in pair:
            shot = shots[identifier]
            offset = shot.scene.frames * (9 if identifier == "cnn-twilight" else 5) // 10
            frame = shot.start + offset
            target = folder / f"{identifier}.png"
            if not target.exists():
                exact_frame(video, frame, target)
            with Image.open(target) as picture:
                if picture.size != (1280, 720):
                    raise ValueError("review frame is not the encoded preview size")
            samples[identifier] = {"output_frame": frame, "sha256": digest_file(target)}
    for idx in range(0, len(REVIEW_SHOTS), 3):
        page = Image.new("RGB", (1320, 1260), BG)
        draw = ImageDraw.Draw(page)
        for line, pair in enumerate(REVIEW_SHOTS[idx : idx + 3]):
            for col, identifier in enumerate(pair):
                shot = shots[identifier]
                x, y = 16 + col * 651, 20 + line * 411
                text(draw, x, y, shot.scene.title, 24, WHITE, "bold")
                text(
                    draw,
                    x + 610,
                    y + 5,
                    f"{samples[identifier]['output_frame'] / FPS:.2f}s",
                    16,
                    MUTED,
                    "mono",
                    "rt",
                )
                with Image.open(folder / f"{identifier}.png") as source:
                    page.paste(source.resize((640, 360), Image.Resampling.LANCZOS), (x, y + 35))
        page.save(folder / f"contact-{idx // 3 + 1}.png")
    save_json(
        root / "verification/preview-samples.json", {"preview": proof["sha256"], "samples": samples}
    )


def exact_frame(video, frame, target):
    second, remainder = divmod(frame, FPS)
    subprocess.run(
        [
            tool("ffmpeg"),
            "-v",
            "error",
            "-xerror",
            "-ss",
            str(second),
            "-i",
            str(video),
            "-vf",
            f"select=eq(n\\,{remainder})",
            "-frames:v",
            "1",
            str(target),
        ],
        check=True,
    )


def compare_frames(root, name):
    video, proof, selected = verify_edit(root, name)
    _, media = inputs(root)
    folder = root / "verification" / f"{name}-samples"
    folder.mkdir(exist_ok=True)
    research = Research()
    checks = []
    for identifier in (
        "cold-fast",
        "dqn-alternate",
        "neat-mutation",
        "cnn-success",
        "endurance-finish",
    ):
        shot = selected[identifier]
        local = shot.scene.frames // 2
        frame = shot.start + local
        decoded = folder / f"{identifier}.png"
        if not decoded.exists():
            exact_frame(video, frame, decoded)
        reference = DocumentaryStudio(
            shot.scene, media_for(shot, media), research, shot.chapter_title
        ).render(local)
        with Image.open(decoded) as picture:
            if reference.size != picture.size:
                reference = reference.resize(picture.size, Image.Resampling.BILINEAR)
            delta = np.asarray(reference, dtype=np.float32) - np.asarray(picture, dtype=np.float32)
            error = float(np.square(delta).mean())
            psnr = float(10 * np.log10(255**2 / max(error, 1e-10)))
            if psnr < 29:
                raise ValueError(
                    f"decoded image differs from the expected source frame: {identifier} ({psnr:.1f} dB)"
                )
            checks.append({"shot": identifier, "frame": frame, "rgb_psnr_db": round(psnr, 2)})
    result = {"sha256": proof["sha256"], "frames": checks}
    save_json(root / "verification" / f"{name}-image-quality.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase8"))
    parser.add_argument("--compare", choices=(PREVIEW, "chrome-dino-ai-final"))
    args = parser.parse_args()
    if args.compare:
        print(compare_frames(args.root, args.compare), flush=True)
    else:
        review_images(args.root)

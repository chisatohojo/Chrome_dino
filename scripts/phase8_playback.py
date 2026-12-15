"""Verify the final Windows playback and promote the bit-identical endurance master."""

import argparse
from pathlib import Path
from shutil import copyfile

from phase7_playback import player, standard_player
from phase8_render import ENDURANCE, MAIN, audio_verification, output_paths
from phase8_review import verify_edit

from chrome_dino.cinema import FPS, SAMPLES_PER_FRAME
from chrome_dino.cinema_codec import probe
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read


def endurance(root):
    phase7 = root.parent / "phase7"
    original = phase7 / "renders/E-endurance.mp4"
    source = read(phase7 / "verification/E-endurance.json")
    target, receipt = output_paths(root, ENDURANCE)
    expected = source["sha256"]
    if digest_file(original) != expected:
        raise ValueError("the Phase 7 endurance master differs from its render receipt")
    previous_copy = root / "renders/E-endurance.mp4"
    if not target.exists():
        if previous_copy.exists() and digest_file(previous_copy) == expected:
            previous_copy.rename(target)
        else:
            with target.open("xb"):
                pass
            copyfile(original, target)
    if digest_file(target) != expected:
        raise ValueError("the final endurance file is not a bit-identical copy")
    played = read(root / "verification/E-endurance-playback.json")
    if played["sha256"] != expected or not played["continuous"]["ended"]:
        raise ValueError("the Phase 8 Chrome playback receipt differs from the endurance file")
    if played["continuous"]["end_position"] != 300 or len(played["seeks"]) != 4:
        raise ValueError("the endurance playback evidence is incomplete")
    if receipt.is_file():
        return read(receipt)
    state = read(phase7 / "replays/per-d-limit/verified.json")
    if (state["course"], state["score"], state["tick"], state["reason"]) != (
        "F001",
        5238,
        18000,
        "step_limit",
    ):
        raise ValueError("the endurance course or recorded end does not match")
    timeline = root / "timeline/E-endurance.jsonl"
    if digest_file(timeline) != source["map_sha256"]:
        raise ValueError("the endurance source clock differs from Phase 7")
    stream = probe(target, "-select_streams", "v:0", "-show_entries", "stream=profile,nb_frames")[
        "streams"
    ][0]
    if (stream["profile"], int(stream["nb_frames"])) != ("High", 18000):
        raise ValueError("the endurance encode does not meet the final profile")
    if source["audio_samples"] != source["frames"] * SAMPLES_PER_FRAME:
        raise ValueError("the endurance audio clock differs from the frame count")
    proof = {
        **source,
        "origin": "phase7/renders/E-endurance.mp4",
        "verified_reuse": True,
        "profile": stream["profile"],
        "ffprobe_frames": int(stream["nb_frames"]),
        "audio_levels": audio_verification(target),
        "run": state,
    }
    save_json(receipt, proof)
    save_json(root / "verification" / f"{ENDURANCE}-playback.json", played)
    print("Endurance confirmed", proof["sha256"], flush=True)
    return proof


def main_video(root):
    target, proof, _ = verify_edit(root, MAIN)
    evidence = root / "verification" / f"{MAIN}-playback.json"
    if evidence.is_file():
        received = read(evidence)
        if received["sha256"] != proof["sha256"] or not received["continuous"]["ended"]:
            raise ValueError("documentary playback report belongs to another file")
    else:
        positions = sorted(
            {c["frame"] / FPS for c in proof["chapters"][1:]} | {300, proof["duration_s"] - 0.5}
        )
        received = player(root, MAIN, proof, endurance=True, seek_times=positions)
        received["sha256"] = proof["sha256"]
        save_json(evidence, received)
    if not received.get("windows_standard", {}).get("validated"):
        windows = root / "verification" / f"{MAIN}-windows-engine.json"
        received["windows_standard"] = standard_player(target, windows, proof["sha256"])
        save_json(evidence, received)
    if not received["windows_standard"]["validated"]:
        raise RuntimeError("the WPF playback receipt is required")
    print("Main Chrome playback verified", received["continuous"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", choices=("endurance", "main"))
    parser.add_argument("--root", type=Path, default=Path("outputs/phase8"))
    args = parser.parse_args()
    (endurance if args.movie == "endurance" else main_video)(args.root)

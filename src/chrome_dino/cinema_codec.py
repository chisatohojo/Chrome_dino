"""Streaming 1080p60 MP4 encoding and independent frame/packet verification."""

import itertools
import json
import os
import shutil
import struct
import subprocess
from fractions import Fraction
from pathlib import Path

from .cinema import FPS, SAMPLE_RATE, SAMPLES_PER_FRAME

VIDEO_TIMESCALE = 60_000
ENCODERS = {
    "h264_nvenc": (
        "-preset",
        "p4",
        "-tune",
        "hq",
        "-rc",
        "vbr",
        "-cq",
        "19",
        "-b:v",
        "0",
        "-spatial-aq",
        "1",
    ),
    "libx264": ("-preset", "veryfast", "-crf", "18", "-threads", "6"),
}


def tool(name):
    supplied = os.environ.get(f"CHROME_DINO_{name.upper()}")
    if supplied:
        return supplied
    if executable := shutil.which(name):
        return executable
    path = Path.cwd().parent / "2048-Learning-AI/runs/cinema/tools" / f"{name}.exe"
    if path.is_file():
        return str(path)
    raise FileNotFoundError(f"{name} is required; set CHROME_DINO_{name.upper()}")


def versions():
    return {
        name: subprocess.check_output([tool(name), "-version"], encoding="utf-8").splitlines()[0]
        for name in ("ffmpeg", "ffprobe")
    }


def output_options(encoder):
    return [
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-filter_threads",
        "2",
        "-c:v",
        encoder,
        *ENCODERS[encoder],
        "-profile:v",
        "high",
        "-g",
        "120",
        "-bf",
        "2",
        "-fps_mode",
        "cfr",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-bsf:v",
        "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0",
        "-c:a",
        "aac",
        "-profile:a",
        "aac_low",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart+write_colr",
        "-video_track_timescale",
        str(VIDEO_TIMESCALE),
    ]


def encode_frames(dest, frames, size, wav, log, encoder):
    width, height = size
    command = [
        tool("ffmpeg"),
        "-hide_banner",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(wav),
        *output_options(encoder),
        str(dest),
    ]
    with (
        log.open("xb") as output,
        subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output, stderr=output) as process,
    ):
        try:
            for frame in frames:
                if frame.mode != "RGB" or frame.size != size:
                    raise ValueError("encoder frame must match the frozen RGB canvas")
                process.stdin.write(frame.tobytes())
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"FFmpeg encoding failed: {log.name}")
        except BaseException:
            process.kill()
            raise


def encode_png(dest, directory, wav, encoder):
    subprocess.run(
        [
            tool("ffmpeg"),
            "-hide_banner",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-framerate",
            str(FPS),
            "-i",
            str(directory / "%08d.png"),
            "-i",
            str(wav),
            *output_options(encoder),
            str(dest),
        ],
        check=True,
    )


def probe(path, *arguments):
    cmd = [tool("ffprobe"), "-v", "error", *arguments, "-of", "json", str(path)]
    return json.loads(subprocess.check_output(cmd))


def atoms(path):
    found = []
    end = path.stat().st_size
    with path.open("rb") as stream:
        while stream.tell() + 8 <= end:
            start = stream.tell()
            size, label = struct.unpack(">I4s", stream.read(8))
            if size == 1:
                size = struct.unpack(">Q", stream.read(8))[0]
            if size == 0:
                size = end - start
            if size < stream.tell() - start or start + size > end:
                raise ValueError("invalid MP4 atom size")
            found.append(label.decode("ascii"))
            stream.seek(start + size)
    return found


def verify_video(path, size, expected, repeated):
    summary = probe(path, "-show_streams", "-show_format")
    video, audio = summary["streams"]
    wanted = {
        "codec_name": "h264",
        "width": size[0],
        "height": size[1],
        "pix_fmt": "yuv420p",
        "avg_frame_rate": "60/1",
        "r_frame_rate": "60/1",
        "field_order": "progressive",
        "color_range": "tv",
        "color_space": "bt709",
        "color_transfer": "bt709",
        "color_primaries": "bt709",
    }
    if any(video.get(k) != v for k, v in wanted.items()):
        raise ValueError("MP4 video stream differs from the delivery format")
    if (audio["codec_name"], audio["profile"], int(audio["sample_rate"]), audio["channels"]) != (
        "aac",
        "LC",
        SAMPLE_RATE,
        2,
    ):
        raise ValueError("MP4 audio stream differs from AAC-LC stereo 48 kHz")
    quantum = Fraction(1, FPS) / Fraction(video["time_base"])
    pts = [i * quantum for i in range(expected)]
    if (
        quantum.denominator != 1
        or int(video["duration_ts"]) != expected * quantum
        or int(video["start_pts"]) != 0
    ):
        raise ValueError("video duration does not match integer frame times")
    audio_ticks = Fraction(audio["duration_ts"]) * Fraction(audio["time_base"]) * SAMPLE_RATE
    if audio_ticks != expected * SAMPLES_PER_FRAME or int(audio["start_pts"]) != 0:
        raise ValueError("audio and video start or end times differ")
    records = probe(
        path,
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp,duration,interlaced_frame",
    )["frames"]
    if [item["best_effort_timestamp"] for item in records] != pts or any(
        item["interlaced_frame"] or item.get("duration") != quantum for item in records
    ):
        raise ValueError("decoded frames contain a presentation-clock gap, repeat or interlace")
    packets = probe(
        path, "-select_streams", "v:0", "-show_packets", "-show_entries", "packet=pts,dts,duration"
    )["packets"]
    if sorted(r["pts"] for r in packets) != pts or any(r["duration"] != quantum for r in packets):
        raise ValueError("video packet presentation coverage differs from the frame timeline")
    dts = [r["dts"] for r in packets]
    if any(b - a != quantum for a, b in itertools.pairwise(dts)):
        raise ValueError("coded packet DTS is not strictly continuous")
    layout = atoms(path)
    if "moov" not in layout or "mdat" not in layout or layout.index("moov") > layout.index("mdat"):
        raise ValueError("MP4 faststart index is after the video data")
    decoded = subprocess.check_output(
        [
            tool("ffmpeg"),
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-f",
            "framemd5",
            "pipe:1",
        ],
        text=True,
    )
    hashes = [
        line.rsplit(",", 1)[-1].strip()
        for line in decoded.splitlines()
        if line and not line.startswith("#")
    ]
    if len(hashes) != expected:
        raise ValueError("full FFmpeg decode frame count differs from the timeline")
    unexpected = [
        i for i, (a, b) in enumerate(itertools.pairwise(hashes), 1) if a == b and i not in repeated
    ]
    if unexpected:
        raise ValueError(f"unexpected identical decoded frames starting at {unexpected[:5]}")
    subprocess.run(
        [
            tool("ffmpeg"),
            "-v",
            "error",
            "-xerror",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return {
        "frames": expected,
        "duration_s": float(Fraction(expected, FPS)),
        "fps": FPS,
        "width": size[0],
        "height": size[1],
        "video_codec": video["codec_name"],
        "pixel_format": video["pix_fmt"],
        "color": {
            k: video[k] for k in ("color_range", "color_space", "color_transfer", "color_primaries")
        },
        "audio_codec": "AAC-LC",
        "audio_samples": int(audio_ticks),
        "audio_channels": 2,
        "audio_rate": SAMPLE_RATE,
        "av_end_difference_samples": 0,
        "full_decode": True,
        "pts_start": pts[0].numerator,
        "pts_final": pts[-1].numerator,
        "pts_spacing": quantum.numerator,
        "dts_start": dts[0],
        "dts_final": dts[-1],
        "has_reordered_packets": [r["pts"] for r in packets] != pts,
        "faststart": True,
        "intentional_hold_or_repeat_frames": len(repeated),
        "identical_decoded_neighbors": sum(a == b for a, b in itertools.pairwise(hashes)),
        "unexpected_identical_frames": 0,
    }

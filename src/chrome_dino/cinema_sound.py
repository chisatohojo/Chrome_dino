"""Original stereo synthesis for the final documentary at the integer sample clock."""

from collections import Counter
from wave import open as wave_open

import numpy as np

from .cinema import SAMPLE_RATE, SAMPLES_PER_FRAME

TAU = 2 * np.pi
TEMPO = 28_800  # 0.6 seconds at 48 kHz
CHORDS = ((50, 57, 62, 65), (46, 53, 58, 65), (53, 60, 65, 69), (48, 55, 60, 64))
NOTES = (0, 2, 1, 3, 0, 1, 2, 1)
SOUND = {
    "jump": (0.11, 560, 1050, 0.09),
    "collision": (0.24, 270, -460, 0.16),
    "dropout": (0.13, 690, -1600, 0.18),
    "chapter": (0.36, 410, -210, 0.14),
    "limit": (0.42, 450, 730, 0.16),
}


def sound_events(shots, media):
    previous_chapter = None
    for shot in shots:
        if shot.chapter != previous_chapter:
            yield shot.start, "chapter", shot.scene.id, None
            previous_chapter = shot.chapter
        if not shot.scene.tracks:
            continue
        track = shot.scene.tracks[0]
        clip = media[track.asset]
        last_tick = track.start
        state = clip.state(last_tick)
        last_jump = -50
        for i in range(1, shot.scene.frames):
            tick = track.tick(i)
            if tick == last_tick:
                continue
            new = clip.state(tick)
            if new["crashed"] and not state["crashed"]:
                yield shot.start + i, "collision", shot.scene.id, tick
            elif tick == clip.last and clip.record["end_reason"] == "step_limit":
                yield shot.start + i, "limit", shot.scene.id, tick
            elif new["jumping"] and not state["jumping"] and i - last_jump >= 26:
                yield shot.start + i, "jump", shot.scene.id, tick
                last_jump = i
            last_tick, state = tick, new


def music(start, stop, total):
    sample = np.arange(start, stop, dtype=np.int64)
    beat, elapsed = np.divmod(sample, TEMPO)
    bar = (beat // 8) % len(CHORDS)
    attack = np.minimum(elapsed / 1_600, 1.0)
    release = np.minimum((TEMPO - elapsed) / 5_500, 1.0)
    note = np.asarray(CHORDS)[bar, np.asarray(NOTES)[beat % 8]]
    frequency = 440 * np.exp2((note - 69) / 12)
    cut = np.minimum(np.minimum(sample / SAMPLE_RATE, (total - sample) / (2 * SAMPLE_RATE)), 1)
    pulse = np.sin(TAU * frequency * elapsed / SAMPLE_RATE) * attack * release
    overtone = np.sin(TAU * (frequency * 2) * elapsed / SAMPLE_RATE) * attack * release
    bass_note = np.asarray(CHORDS)[bar, 0] - 12
    bass = (
        np.sin(TAU * 440 * np.exp2((bass_note - 69) / 12) * elapsed / SAMPLE_RATE)
        * attack
        * release
    )
    pan = np.where(beat % 2, 1, -1) * 0.004
    return (
        np.column_stack(
            (
                (0.031 + pan) * pulse + 0.008 * overtone + 0.019 * bass,
                (0.031 - pan) * pulse + 0.008 * overtone + 0.019 * bass,
            )
        )
        * cut[:, None]
    )


def effect(kind):
    duration, pitch, bend, volume = SOUND[kind]
    t = np.arange(round(duration * SAMPLE_RATE)) / SAMPLE_RATE
    env = np.minimum(t / 0.012, 1) * (1 - t / duration) ** 2
    wave = np.sin(TAU * (pitch * t + bend * t**2)) * env * volume
    return np.column_stack((0.94 * wave, wave))


def render_sound(destination, frames, events):
    total = frames * SAMPLES_PER_FRAME
    sounds = {kind: effect(kind) for kind in SOUND}
    peak = square = 0.0
    with wave_open(str(destination), "wb") as out:
        out.setparams((2, 2, SAMPLE_RATE, total, "NONE", "not compressed"))
        for start in range(0, total, SAMPLE_RATE * 3):
            stop = min(start + SAMPLE_RATE * 3, total)
            chunk = music(start, stop, total)
            for frame, kind, _, _ in events:
                offset = frame * SAMPLES_PER_FRAME
                sound = sounds[kind]
                low, high = max(start, offset), min(stop, offset + len(sound))
                if low < high:
                    chunk[low - start : high - start] += sound[low - offset : high - offset]
            peak = max(peak, float(np.max(np.abs(chunk))))
            square += float(np.square(chunk).sum())
            if peak >= 1:
                raise ValueError("documentary source audio clips")
            out.writeframesraw(np.rint(chunk * 32767).astype("<i2").tobytes())
    return {
        "samples_per_channel": total,
        "source_peak_dbfs": 20 * np.log10(peak),
        "source_rms_dbfs": 10 * np.log10(square / (total * 2)),
        "events": dict(Counter(item[1] for item in events)),
    }

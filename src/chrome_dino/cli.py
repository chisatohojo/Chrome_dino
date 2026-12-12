"""Keyboard play and verified replay export."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from .config import ExperimentConfig, end_reason
from .replay import ReplayMetadata, ReplayReader, ReplayWriter, export_png_frames
from .simulation import DT, FPS, Keys, Simulator


def play(args: argparse.Namespace) -> None:
    import pygame as pg

    from .rendering import Renderer

    config = ExperimentConfig.from_toml(args.config) if args.config else ExperimentConfig()
    jump_keys = {pg.K_SPACE, pg.K_UP}
    control_keys = jump_keys | {pg.K_DOWN}
    held, pending = set(), set()
    sim = Simulator(args.seed)
    high_score, episode = 0, 0
    active, debug, capture = False, args.debug, False
    reason, writer = None, None
    elapsed = 0.0
    previous = perf_counter()
    clock = pg.time.Clock()
    with Renderer(window=True) as renderer, ExitStack() as recording:
        running = True
        while running:
            now = perf_counter()
            elapsed += min(0.25, now - previous)
            previous = now
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    running = False
                elif event.type == pg.WINDOWFOCUSLOST:
                    held.clear()
                    pending.clear()
                elif event.type == pg.KEYUP:
                    held.discard(event.key)
                elif event.type == pg.KEYDOWN:
                    if event.key in control_keys and event.key not in held:
                        held.add(event.key)
                        pending.add(event.key)
                    if event.key == pg.K_F1:
                        debug = not debug
                    if event.key == pg.K_F12:
                        capture = True
                    if not active and event.key in jump_keys | {pg.K_RETURN}:
                        if episode:
                            sim.reset(args.seed)
                        episode += 1
                        active, reason, elapsed = True, None, 0
                        if args.record:
                            path = args.record
                            if episode > 1:
                                path = path.with_stem(f"{path.stem}-{episode:04d}")
                            metadata = ReplayMetadata(
                                args.experiment_id,
                                sim.seed,
                                config,
                                "keyboard",
                                args.snapshots,
                                high_score,
                            )
                            writer = recording.enter_context(ReplayWriter(path, metadata))
            if not running:
                break
            while active and elapsed >= DT:
                sampled = held | pending
                keys = Keys(bool(jump_keys & sampled), pg.K_DOWN in sampled)
                pending.clear()
                elapsed -= DT
                state = sim.step(keys)
                if writer is not None:
                    writer.append(keys, state)
                high_score = max(high_score, state.score)
                reason = end_reason(state, config)
                if reason:
                    active = False
                    if writer is not None:
                        writer.finish(reason)
                        recording.close()
                        writer = None
            if not active:
                pending.clear()
                elapsed = 0
            message = ""
            if reason:
                status = "Collision" if reason == "collision" else "Time limit"
                message = f"{status}  |  ENTER  Retry"
            elif not episode:
                message = "ENTER  Start"
            renderer.draw(sim.state, high_score, debug=debug, message=message, controls=True)
            renderer.present(pump=False)
            if capture:
                args.screenshots.mkdir(parents=True, exist_ok=True)
                name = (
                    f"play-{episode:04d}-{sim.state.frame:08d}-{'debug' if debug else 'game'}.png"
                )
                renderer.save(args.screenshots / name)
                capture = False
            # Input is polled more frequently than the fixed simulation tick.
            clock.tick(FPS * 2)
        if writer is not None:
            writer.finish("user_exit")


def replay(args: argparse.Namespace) -> None:
    reader = ReplayReader(args.path)
    if args.frames:
        count = export_png_frames(reader, args.frames, debug=args.debug)
    else:
        count = sum(1 for _ in reader.frames())
    print(
        json.dumps(
            {
                "experiment_id": reader.metadata.experiment_id,
                "frames": count,
                "end_reason": reader.reason,
                "fps": FPS,
                "reward_total": reader.reward_total,
            },
            ensure_ascii=False,
        )
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mesa-runner")
    commands = parser.add_subparsers(dest="mode", required=True)
    keyboard = commands.add_parser("play", help="play with keyboard controls")
    keyboard.add_argument("--seed", type=int)
    keyboard.add_argument("--config", type=Path)
    keyboard.add_argument("--debug", action="store_true")
    keyboard.add_argument("--record", type=Path)
    keyboard.add_argument("--snapshots", action="store_true", help="store every game state")
    keyboard.add_argument("--experiment-id", default="manual-play")
    keyboard.add_argument("--screenshots", type=Path, default=Path("outputs/screenshots"))
    keyboard.set_defaults(run=play)
    playback = commands.add_parser(
        "replay", help="verify a replay and optionally export PNG frames"
    )
    playback.add_argument("path", type=Path)
    playback.add_argument("--frames", type=Path)
    playback.add_argument("--debug", action="store_true")
    playback.set_defaults(run=replay)
    args = parser.parse_args(argv)
    if args.mode == "play" and args.snapshots and args.record is None:
        parser.error("--snapshots requires --record")
    if args.mode == "play" and args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    args.run(args)


if __name__ == "__main__":
    main()

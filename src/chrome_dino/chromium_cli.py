"""Manual play and replay export for the native Chrome adapter."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from .chromium_browser import FPS
from .chromium_env import ChromiumEnv
from .chromium_replay import record_episode, verify_replay
from .config import EpisodeConfig, ExperimentConfig
from .simulation import Keys


def play(args) -> None:
    import pygame as pg

    config = ExperimentConfig(episode=EpisodeConfig(args.max_steps))
    with ChromiumEnv(config, "human", args.chrome, args.debug) as env, ExitStack() as recordings:
        clock = pg.time.Clock()
        jump = {pg.K_SPACE, pg.K_UP}
        game_keys = jump | {pg.K_DOWN}
        keys: set[int] = set()
        pending: set[int] = set()
        episode = 0
        active = False
        env.reset(seed=args.seed)
        print("Enter: start/retry | Space/Up: jump | Down: duck/dive | F1: debug | F12: capture")
        while True:
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    return
                if event.type == pg.WINDOWFOCUSLOST:
                    keys.clear()
                    pending.clear()
                if event.type == pg.KEYUP:
                    keys.discard(event.key)
                if event.type != pg.KEYDOWN:
                    continue
                if event.key in game_keys and event.key not in keys:
                    keys.add(event.key)
                    pending.add(event.key)
                if event.key == pg.K_F1:
                    env.debug = not env.debug
                    env.render()
                if event.key == pg.K_F12:
                    args.screenshots.mkdir(parents=True, exist_ok=True)
                    name = f"episode-{episode:03d}-tick-{env.state['tick']:05d}"
                    suffix = "-debug" if env.debug else ""
                    (args.screenshots / f"{name}{suffix}.png").write_bytes(env.png(debug=env.debug))
                if event.key == pg.K_RETURN and not active:
                    if episode:
                        env.reset(seed=args.seed)
                    episode += 1
                    if args.record:
                        path = args.record
                        if episode > 1:
                            path = path.with_stem(f"{path.stem}-{episode:04d}")
                        step = recordings.enter_context(
                            record_episode(path, env, snapshots=args.snapshots)
                        )
                    else:
                        step = env.step_keys
                    active = True
            if active:
                sampled = keys | pending
                _, _, terminated, truncated, info = step(
                    Keys(bool(jump & sampled), pg.K_DOWN in sampled)
                )
                if terminated or truncated:
                    recordings.close()
                    active = False
                    print(f"Score {info['score']} · {info['end_reason']} · Enter to retry")
            pending.clear()
            clock.tick(FPS)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="chromium-dino")
    parser.add_argument("--chrome", type=Path, help="path to the installed Chrome executable")
    commands = parser.add_subparsers(dest="command", required=True)
    keyboard = commands.add_parser("play", help="open a keyboard-controlled native episode")
    keyboard.add_argument("--seed", type=int, default=27)
    keyboard.add_argument("--max-steps", type=int, default=18_000)
    keyboard.add_argument("--debug", action="store_true")
    keyboard.add_argument("--record", type=Path)
    keyboard.add_argument("--snapshots", action="store_true")
    keyboard.add_argument("--screenshots", type=Path, default=Path("outputs/chromium/screenshots"))
    playback = commands.add_parser(
        "replay", help="verify a native replay and optionally export PNGs"
    )
    playback.add_argument("path", type=Path)
    playback.add_argument("--frames", type=Path)
    playback.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "play":
        play(args)
    else:
        print(
            json.dumps(
                verify_replay(
                    args.path,
                    executable=args.chrome,
                    frames=args.frames,
                    debug=args.debug,
                )
            )
        )


if __name__ == "__main__":
    main()

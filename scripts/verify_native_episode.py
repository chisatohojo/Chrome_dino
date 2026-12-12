"""Run an isolated, fixed-input acceptance episode and export its evidence."""

import argparse
import json
from pathlib import Path

import gymnasium as gym

from chrome_dino import CHROMIUM_ENV_ID, register_env
from chrome_dino.chromium_replay import record_episode, verify_replay
from chrome_dino.controls import ACTION_KEYS, Action


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    path = root / "native-episode.jsonl"
    register_env()
    with gym.make(CHROMIUM_ENV_ID) as wrapper:
        env = wrapper.unwrapped
        observation, _ = wrapper.reset(seed=7)
        assert wrapper.observation_space.contains(observation)
        wrapper.step(Action.DUCK)
        assert env.state["ducking"]
        wrapper.reset(seed=7)

        first_pass = None
        saw_dive = False
        with record_episode(path, env, snapshots=True) as record:
            for tick in range(1, 601):
                action = Action.NOOP
                if tick <= 4 or 254 <= tick <= 292:
                    action = Action.JUMP
                elif 5 <= tick <= 15:
                    action = Action.DUCK
                _, _, terminated, truncated, info = record(ACTION_KEYS[action])
                saw_dive |= env.state["diving"]
                if tick == 265:
                    assert env.state["jumping"] and env.state["obstacles"]
                    (root / "normal.png").write_bytes(env.png())
                    (root / "debug.png").write_bytes(env.png(debug=True))
                obstacles = env.state["obstacles"]
                if (
                    first_pass is None
                    and obstacles
                    and obstacles[0]["x"] + obstacles[0]["width"] < 50
                ):
                    first_pass = tick
                if terminated or truncated:
                    break
            assert saw_dive and first_pass is not None and terminated and not truncated

        identity = env.backend.identity
        print(json.dumps({"browser": identity, "first_pass": first_pass, **info}))

        # Capture the native palette at the reference night transition in isolation.
        wrapper.reset(seed=7)
        env.backend._call_runner("function () { this.horizon.updateObstacles = () => {}; }")
        night = env.backend.evaluate(
            "(() => { let state; for(let i=0;i<3635;i++)"
            " state = chromeDinoResearch.advance([false,false]); return state.night; })()"
        )
        assert night
        (root / "night-reference.png").write_bytes(env.png())
    result = verify_replay(path, frames=root / "frames")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

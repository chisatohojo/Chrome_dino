"""Read Phase 1–3.3 comparisons and fill missing pass rates on the original courses."""

from collections import Counter
from pathlib import Path

from phase4_0_train import ARCHIVES

from chrome_dino.ddqn_diagnostics import EncounterTracker, resolved_pass_rates
from chrome_dino.dqn_evaluation import evaluate_model
from chrome_dino.dqn_training import digest_file
from chrome_dino.evaluation import EXPECTED_BUILD, run_episode, save_json
from chrome_dino.evaluation_seeds import phase1_seeds
from chrome_dino.genetic_training import read

FAMILIES = ("DQN", "DDQN", "HDDQN", "G995", "PER")
BASELINES = ("noop", "random", "rule_v1", "rule_v2")
DOCS = Path("docs/results")


def prior_runs():
    result = {}
    for phase in ARCHIVES:
        artifact = read(DOCS / phase / "metrics.json")
        for name, row in artifact.get("runs", artifact).items():
            if name.split("-")[0] in FAMILIES and name not in result:
                result[name] = phase, row
    if len(result) != 21:
        raise ValueError("historical main-run inventory differs")
    return result


def original_endpoints():
    endpoints = {}
    for name, (phase, row) in prior_runs().items():
        (final,) = [
            item for item in row.get("splits", row)["validation64"] if item["step"] == 1_000_000
        ]
        endpoints[name] = {
            "phase": phase,
            "summary": final["summary"],
            "step": final["step"],
            "sha256": final["weights_sha256"],
        }
    return endpoints


def references():
    result = {}
    for name, (phase, row) in prior_runs().items():
        family = name.split("-")[0]
        for episode_set in row.get("splits", row)["validation64"]:
            public = episode_set["summary"]
            if public["episodes"] != 64:
                raise ValueError("reference validation split differs")
            key = public["median"], public["mean"], -episode_set["step"]
            old = result.get(family)
            if (
                old is None
                or (old["summary"]["median"], old["summary"]["mean"], -old["step"]) < key
            ):
                runtime = row.get("runtime", {}).get("progress", {})
                if not runtime and row.get("progress"):
                    runtime = row["progress"][-1]
                result[family] = {
                    "run": name,
                    "phase": phase,
                    "step": episode_set["step"],
                    "sha256": episode_set["weights_sha256"],
                    "summary": public,
                    "training_seconds": runtime.get("seconds"),
                }
    historical = read(DOCS / "phase1/validation.json")["agents"]
    result.update(
        {
            name: {
                "run": name,
                "phase": "phase1",
                "step": None,
                "summary": historical[name],
                "training_seconds": None,
            }
            for name in BASELINES
        }
    )
    return result


def assess_rules(root, browser):
    phase1 = root.parent / "phase1-eval"
    manifest = read(phase1 / "frozen.json")
    if manifest["browser"] != EXPECTED_BUILD:
        raise ValueError("historical rule browser differs")
    seeds = phase1_seeds()["validation"]
    jobs = [(name, index, seed) for name in BASELINES[-2:] for index, seed in enumerate(seeds)]

    def run_group(slot):
        env = browser.envs[slot]
        for name, index, seed in jobs[slot :: browser.n]:
            destination = root / "history" / name / f"{index:03d}.json"
            if destination.exists():
                continue
            tracker = EncounterTracker()
            observation = env.reset(seed=seed)[0]
            tracker.advance(env.state)

            def advance(keys, tracker=tracker):
                tracker.observe(env.state)
                reply = env.step_keys(keys)
                tracker.advance(env.state)
                return reply

            actual = run_episode(
                env, manifest, "validation", name, index, seed, initial=observation, capture=advance
            )
            expected = read(phase1 / "validation/episodes" / name / f"{index:03d}.json")
            if any(
                actual[key] != expected[key]
                for key in ("course_entries", "inputs_sha256", "steps", "score", "reason")
            ):
                raise ValueError(f"rule trajectory differs: {name}/{index}")
            save_json(
                destination,
                {
                    "seed": seed,
                    "score": actual["score"],
                    "steps": actual["steps"],
                    "obstacles": [
                        {k: v for k, v in event.items() if k != "samples"}
                        for event in tracker.encounters
                    ],
                },
            )

    jobs_running = [browser.pool.submit(run_group, slot) for slot in range(browser.n)]
    for future in jobs_running:
        future.result()
    return {
        name: resolved_pass_rates(
            Counter(
                (row["kind"], row["outcome"])
                for filename in sorted((root / "history" / name).glob("*.json"))
                for row in read(filename)["obstacles"]
            )
        )
        for name in BASELINES[-2:]
    }


def complete_references(root, browser):
    path = root / "history" / "comparison.json"
    if path.is_file():
        return read(path)
    history = references()
    for family in FAMILIES:
        row = history[family]
        weights = root.parent / row["phase"] / row["run"] / "weights" / f"{row['step']:07d}.pt"
        if digest_file(weights) != row["sha256"]:
            raise ValueError("reference checkpoint differs")
        evaluation = evaluate_model(
            browser,
            weights,
            "validation",
            64,
            root / "history" / f"{family}.json",
            track_obstacles=True,
        )
        if any(
            evaluation["summary"][key] != row["summary"][key]
            for key in ("median", "mean", "max", "mean_steps", "limit_rate")
        ):
            raise ValueError(f"reference evaluation differs: {family}")
        row["summary"]["obstacles"] = evaluation["summary"]["obstacles"]
    for rule, encounters in assess_rules(root, browser).items():
        history[rule]["summary"]["obstacles"] = encounters
    save_json(path, history)
    return history

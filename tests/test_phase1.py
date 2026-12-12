import json
import os

import numpy as np
import pytest

from chrome_dino import evaluation, evaluation_seeds
from chrome_dino.agents import AGENTS, RuleV1, RuleV2
from chrome_dino.controls import Action
from chrome_dino.evaluation import EXPECTED_BUILD, aggregate, representatives, require_build
from scripts.parallel_phase1 import trial


def observation(*, gap=42, width=25, height=50, flying=False, altitude=0):
    obs = np.zeros(27, dtype=np.float32)
    obs[0] = 9 / 14
    obs[9:18] = [
        1,
        gap / 600,
        width / 600,
        height / 150,
        altitude / 150,
        9 / 14,
        0,
        int(not flying),
        int(flying),
    ]
    return obs


@pytest.mark.parametrize("name", list(AGENTS))
def test_actors_are_repeatable_across_episode_reset(name):
    agent = AGENTS[name]()
    obs = observation()
    agent.reset(5341)
    first = [agent.act(obs) for _ in range(64)]
    agent.reset(5341)
    assert first == [agent.act(obs) for _ in range(64)]
    assert all(item in Action for item in first)
    assert agent.spec()["id"] == name


def test_random_hold_matches_seeded_uniform_durations():
    agent = AGENTS["random_hold"](min_ticks=6, max_ticks=6)
    agent.reset(547)
    actions = [agent.act(observation()) for _ in range(30)]
    assert all(len(set(actions[offset : offset + 6])) == 1 for offset in range(0, 30, 6))
    assert len(set(actions)) > 1


@pytest.mark.parametrize("actor", [RuleV1, RuleV2])
def test_bird_height_selects_different_actions(actor):
    agent = actor()
    assert agent.act(observation(flying=True, height=40, altitude=0)) == Action.JUMP
    assert agent.act(observation(flying=True, height=40, altitude=25)) == Action.DUCK
    assert agent.act(observation(flying=True, height=40, altitude=50)) == Action.NOOP


def test_rule_v2_releases_holds_and_ignores_an_already_passed_obstacle():
    agent = RuleV2()
    obs = observation(height=30, width=17)
    assert agent.act(obs) == Action.JUMP
    obs[3] = obs[6] = 1
    obs[2] = 7 / 16
    assert agent.act(obs) == Action.JUMP
    obs[8] = 1
    assert agent.act(obs) == Action.NOOP
    already_passed = observation(gap=-70)
    assert agent.act(already_passed) == Action.NOOP
    already_passed[18:27] = observation()[9:18]
    assert agent.act(already_passed) == Action.JUMP


def test_phase1_sets_and_final_isolation(tmp_path):
    vault = tmp_path / "private" / "final.json"
    public = evaluation_seeds.prepare_vault(vault)
    secret = json.loads(vault.read_text())
    assert set(public["phase1"]) == {"development", "validation"}
    assert {split: len(seeds) for split, seeds in public["phase1"].items()} == {
        "development": 32,
        "validation": 64,
    }
    assert public["final_count"] == len(secret["final"]) == 128
    assert secret["salt"] not in json.dumps(public)
    assert not any(str(seed) in json.dumps(public) for seed in secret["final"])
    assert evaluation_seeds.prepare_vault(vault) == public
    all_eval = [*public["phase1"]["development"], *public["phase1"]["validation"], *secret["final"]]
    training = evaluation_seeds.training_seeds(100, all_eval)
    evaluation_seeds.check_distinct([*all_eval, *training])
    with pytest.raises(ValueError, match="only run"):
        evaluation.evaluate(tmp_path, {}, "final")


def test_effective_32bit_duplicate_is_rejected(monkeypatch):
    monkeypatch.setattr(evaluation_seeds, "chrome_seed", lambda _: 7)
    with pytest.raises(ValueError, match="effective"):
        evaluation_seeds.check_distinct([1, 2])


def row(score, index, reason, collision):
    return {
        "score": score,
        "episode": index,
        "agent": {"id": "rule_v2"},
        "steps": 60,
        "seconds": 0.25,
        "reward": 2.3,
        "reached_maximum_speed": False,
        "reason": reason,
        "collision_estimate": collision,
        "action_counts": [36, 20, 4],
        "jumps": 2,
        "ducks": 1,
    }


def test_aggregation_separates_collision_from_limit_and_replay_selection():
    rows = [
        row(10, 1, "collision", "cactusSmall"),
        row(23, 2, "collision", "pterodactyl"),
        row(35, 3, "step_limit", None),
    ]
    result = aggregate(rows)
    assert result["median"] == 23
    assert result["iqr"] == 12.5
    assert result["limit_rate"] == pytest.approx(1 / 3)
    assert sum(result["collisions"].values()) == 2
    assert result["action_ratios"] == pytest.approx([0.6, 1 / 3, 1 / 15])
    selected = representatives(rows)
    assert [selected[k]["score"] for k in ("low", "median", "high", "failure", "limit")] == [
        10,
        23,
        35,
        23,
        35,
    ]


def test_resume_skips_written_episode_and_validation_requires_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(
        evaluation, "phase1_seeds", lambda: {"development": [1, 2], "validation": [3]}
    )
    monkeypatch.setattr(evaluation, "AGENTS", {"noop": AGENTS["noop"]})
    called = []

    def worker(root, meta, split, jobs):
        for name, index, seed in jobs:
            called.append(seed)
            evaluation.save_json(evaluation.episode_path(root, split, name, index), {"seed": seed})

    monkeypatch.setattr(evaluation, "_worker", worker)
    evaluation.save_json(evaluation.episode_path(tmp_path, "development", "noop", 0), {"seed": 1})
    assert evaluation.evaluate(tmp_path, {}, "development") == [{"seed": 1}, {"seed": 2}]
    assert called == [2]
    evaluation.evaluate(tmp_path, {}, "development")
    assert called == [2]
    with pytest.raises(ValueError, match="freeze"):
        evaluation.evaluate(tmp_path, {}, "validation")
    evaluation.save_json(tmp_path / "frozen.json", {})
    assert evaluation.evaluate(tmp_path, {}, "validation") == [{"seed": 3}]


def test_build_guard_rejects_wrong_revision_or_product():
    assert require_build(EXPECTED_BUILD) == "pinned"
    for field in ("product", "revision"):
        changed = {**EXPECTED_BUILD, field: "different"}
        with pytest.raises(ValueError, match="Unvalidated"):
            require_build(changed)
        assert require_build(changed, allow_unvalidated=True) == "unvalidated"


@pytest.mark.skipif(os.getenv("CHROME_DINO_TEST") != "1", reason="requires native Chrome")
def test_spawn_benchmark_releases_children_and_profiles_on_failure():
    result = trial(1, 0.5, inject_failure=True)
    assert any("injected benchmark fault" in error["error"] for error in result["errors"])
    assert not result["remaining_pids"]
    assert not result["remaining_profiles"]

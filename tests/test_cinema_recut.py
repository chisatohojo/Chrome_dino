import pytest

from chrome_dino.cinema_final import chapter_rows, subtitles
from chrome_dino.genetic_training import read


@pytest.fixture
def edit(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from phase8_2_render import CONFIG, PROTOTYPES, compile_edit

    document = read(CONFIG)
    prototypes = read(PROTOTYPES)
    catalog = {
        track["asset"]: {"verified_ticks": 18000}
        for chapter in document["chapters"]
        for scene in chapter["shots"]
        for track in scene.get("tracks", [])
    }
    return compile_edit, document, prototypes, catalog


def test_recut_clock_preserves_ghost_continuity_and_reads_climax(edit):
    compile_edit, document, prototypes, catalog = edit
    shots, ghosts = compile_edit(document, prototypes, catalog)
    assert len(shots) == 33
    assert len(chapter_rows(shots)) == 8
    assert shots[-1].stop == 31380
    assert all(not shot.cut for shot in shots[:3])
    assert shots[3].cut and not shots[4].cut
    assert all(spec["rate"] == "1" for spec in ghosts.values() if spec["impact"])
    assert all(s.scene.tracks or s.scene.id in ghosts for s in shots)
    finish = next(s.scene for s in shots if s.scene.id == "f001-finish")
    assert finish.tracks[0].tick(1439) == 18000
    assert finish.tracks[0].tick(1559) == 18000
    assert finish.tracks[0].holding(1559)
    assert "00:08:43,000" in subtitles(shots)


def test_recut_rejects_retimed_cohort_or_source_exhaustion(edit):
    compile_edit, document, prototypes, catalog = edit
    opening = document["chapters"][0]["shots"][0]
    opening["rate"] = "3/4"
    with pytest.raises(ValueError, match="collisions must play at native speed"):
        compile_edit(document, prototypes, catalog)
    del opening["rate"]
    catalog["dqn-c"]["verified_ticks"] = 3300
    with pytest.raises(ValueError, match="tail_hold"):
        compile_edit(document, prototypes, catalog)


def test_recut_keeps_frozen_budget_groups_separate():
    from chrome_dino.cinema_recut import comparisons, model_median
    from chrome_dino.cinema_visuals import Research

    current = Research()
    million = comparisons(current, 1_000_000)
    double = comparisons(current, 2_000_000)
    assert len({group for group, _, _ in million}) == 8
    assert {group for group, _, _ in double} == {"GA", "NEAT"}
    assert ("PER", "selected", 722.5) in million
    assert model_median(current, "PER-E", "selected") == 853.5

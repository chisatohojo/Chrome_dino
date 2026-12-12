"""Plot measured Chromium reference trajectories beside Mesa Runner trajectories."""

import argparse
import json
from pathlib import Path

from chrome_dino.controls import ACTION_KEYS, Action
from chrome_dino.simulation import FPS, Simulator

SCENARIOS = (
    ("hold", "Hold jump", None, Action.JUMP),
    ("release_1", "Release after 1 tick", 1, Action.NOOP),
    ("release_4", "Release after 4 ticks", 4, Action.NOOP),
    ("release_8", "Release after 8 ticks", 8, Action.NOOP),
    ("dive_4", "Dive after 4 ticks", 4, Action.DUCK),
)
REFERENCE_SHA = "0bd2dbe406066b94c9ab9b34fa19f00cfc4aea0c"


def mesa_heights(change_at: int | None, until_landing: Action) -> list[float]:
    sim = Simulator(0)
    heights = [0.0]
    for frame in range(FPS * 2):
        action = Action.JUMP if change_at is None or frame < change_at else until_landing
        state = sim.step(ACTION_KEYS[action])
        heights.append(state.runner.height)
        if not state.runner.jumping:
            return heights
    raise RuntimeError("Mesa Runner jump did not land in the probe window")


def compare(report: dict) -> dict[str, tuple[list[float], list[float]]]:
    measurements = report.get("measurements", {})
    if (
        report.get("chromium") != REFERENCE_SHA
        or measurements.get("format") != "chromium-method-measurements-v1"
        or measurements.get("fps") != FPS
    ):
        raise ValueError("expected 60 Hz trace data from the pinned Chromium reference")
    return {
        name: (
            [point["height_px"] for point in measurements["jump"][name]["samples"]],
            mesa_heights(change_at, action),
        )
        for name, _, change_at, action in SCENARIOS
    }


def plot(trajectories: dict[str, tuple[list[float], list[float]]], output: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MultipleLocator

    figure = Figure(figsize=(10.8, 6.7), facecolor="#f7f9fc", layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle("Jump trajectory at 60 Hz", fontsize=20, weight="bold", color="#182638")
    axes = figure.subplots(2, 3, sharex=True, sharey=True)
    max_tick = max(len(curve) - 1 for pair in trajectories.values() for curve in pair)
    for axis, (name, title, change_at, _) in zip(axes.flat, SCENARIOS):
        reference, mesa = trajectories[name]
        axis.plot(reference, color="#345fa6", lw=2.3, label="Chromium source")
        axis.plot(mesa, color="#b35328", lw=2.1, ls="--", label="Mesa Runner")
        if change_at is not None:
            axis.axvline(change_at, color="#5c6775", lw=1, alpha=0.65, ls=":")
        axis.set_title(title, loc="left", weight="bold", fontsize=11)
        axis.set_xlim(0, max_tick + 1)
        axis.set_ylim(0, 101)
        axis.xaxis.set_major_locator(MultipleLocator(10))
        axis.yaxis.set_major_locator(MultipleLocator(25))
        axis.set_axisbelow(True)
        axis.grid(color="#dbe3ec", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].axis("off")
    axes[1, 2].legend(handles, labels, loc="center left", frameon=False, fontsize=11)
    figure.supxlabel("Ticks after jump input (1 tick = 1/60 s)")
    figure.supylabel("Height above standing position (px)")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.reference.read_text(encoding="utf-8-sig"))
    trajectories = compare(report)
    plot(trajectories, args.output)
    summary = {
        key: {
            "chromium": {"apex_px": max(reference), "ticks": len(reference) - 1},
            "mesa": {"apex_px": max(mesa), "ticks": len(mesa) - 1},
        }
        for key, (reference, mesa) in trajectories.items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

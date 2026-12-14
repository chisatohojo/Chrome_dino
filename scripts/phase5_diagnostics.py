"""Recompute feature and Q diagnostics from recorded images and a native night fixture."""

import json

import numpy as np
from PIL import Image

from chrome_dino.cnn_replay import LAYERS, activations, frame_file, load_pixels
from chrome_dino.evaluation import save_json
from chrome_dino.genetic_training import read
from chrome_dino.pixel_env import OFFSETS, locked_pixel_env, png_frame


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(row) for row in stream]


def stack_at(path, tick):
    return np.stack(
        [png_frame(frame_file(path, max(0, tick - offset)).read_bytes()) for offset in OFFSETS]
    )


def capture_night(path):
    with locked_pixel_env() as env:
        env.reset(seed=7)
        env.backend._call_runner("function () { this.horizon.updateObstacles = () => {}; }")
        previous = None
        for _ in range(4500):
            stack, *_ = env.step(0)
            if env.state["night"]:
                if previous is None:
                    raise ValueError("missing day frame before inversion")
                night = stack, env.state["tick"], env.png()
                for name, item in (("before", previous), ("after", night)):
                    (path / f"night-{name}.png").write_bytes(item[2])
                return {"night_before": previous[:2], "night_after": night[:2]}
            if env.state["score"] >= 680:
                previous = stack, env.state["tick"], env.png()
        raise ValueError("native night transition was not reached in diagnostic fixture")


def find_ticks(replay):
    ticks = {"initial": 0}
    states = [row["state"] for row in replay if row["record"] == "step"]
    for state in states:
        tick = state["tick"]
        if state["jumping"]:
            ticks.setdefault("jump", tick)
        if state["ducking"]:
            ticks.setdefault("duck", tick)
        x = state["x"] + state["width"]
        if any(0 < ob["x"] - x < 110 for ob in state["obstacles"]):
            ticks.setdefault("approach", tick)
        if state["night"] and tick > 1 and not states[tick - 2]["night"]:
            ticks.setdefault("night_before", tick - 1)
            ticks.setdefault("night_after", tick)
        if state["crashed"]:
            ticks.setdefault("collision", tick)
    return ticks


def masks(model, image, expected):
    results = []
    for row in range(2):
        for col in range(5):
            masked = image.copy()
            y, x = row * 25, col * 40
            masked[:, y : y + 25, x : x + 40] = np.median(image)
            scores = activations(model, masked)[-1]
            results.append({"x": x, "y": y, "q_delta": (scores - expected).tolist()})
    return results


def store_feature(path, label, model, stack, tick):
    layers = activations(model, stack)
    pieces = dict(zip(LAYERS, layers, strict=True))
    np.savez_compressed(path / f"{label}.npz", observation=stack, **pieces)
    Image.fromarray(stack[-1]).save(path / f"{label}-input.png")
    result = {}
    for name, features in pieces.items():
        result[name] = {
            "shape": list(features.shape),
            "mean": float(features.mean()),
            "nonzero_fraction": float(np.count_nonzero(features) / features.size),
            "quantiles": np.quantile(features, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        }
    q = pieces["q"]
    reversed_scores = activations(model, np.ascontiguousarray(stack[::-1]))[-1]
    return {
        "tick": tick,
        "layers": result,
        "q": q.tolist(),
        "action": int(q.argmax()),
        "reversed_q": reversed_scores.tolist(),
        "reverse_action_changed": bool(reversed_scores.argmax() != q.argmax()),
        "masks": masks(model, stack, q)
        if label in ("approach", "night_before", "night_after")
        else [],
    }


def examine(root, summary):
    path = root / "diagnostics"
    path.mkdir(exist_ok=True)
    if (path / "summary.json").is_file():
        return read(path / "summary.json")
    result = {}
    fixture = None
    for name, stages in summary.items():
        destination = path / name
        destination.mkdir(exist_ok=True)
        selected = stages["selected"]
        replay = root / selected["directory"]
        model, _ = load_pixels(root / selected["weight"])
        provenance = {}
        details = {}
        for stage in ("selected", "success_exemplar", "early"):
            source = root / stages[stage]["directory"]
            for label, tick in find_ticks(jsonl(source / "replay.jsonl")).items():
                if label not in details:
                    details[label] = store_feature(
                        destination, label, model, stack_at(source, tick), tick
                    )
                    provenance[label] = {
                        "stage": stage,
                        "weight": selected["weights_sha256"],
                        "source_weight": stages[stage]["weights_sha256"],
                    }
        if "night_after" not in details:
            if fixture is None:
                fixture = capture_night(path)
            for label, (stack, tick) in fixture.items():
                details[label] = store_feature(destination, label, model, stack, tick)
                provenance[label] = {
                    "stage": "native_fixture_obstacles_disabled",
                    "weight": selected["weights_sha256"],
                }
        trace = [row for row in jsonl(replay / "trace.jsonl") if row["kind"] == "frame"]
        result[name] = {
            "frames": details,
            "provenance": provenance,
            "selected_q": [{"tick": r["frame"], "q": r["q"], "night": r["night"]} for r in trace],
        }
    feature_plot(root, result)
    save_json(path / "summary.json", result)
    return result


def feature_plot(root, result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = root / "diagnostics"
    for name, run in result.items():
        directory = path / name
        labels = [
            label
            for label in ("approach", "jump", "duck", "night_before", "night_after")
            if label in run["frames"]
        ]
        fig, axes = plt.subplots(
            len(labels), 4, figsize=(10, 2.1 * len(labels)), squeeze=False, layout="constrained"
        )
        for label, row in zip(labels, axes, strict=True):
            with np.load(directory / f"{label}.npz") as data:
                row[0].imshow(data["observation"][-1], cmap="gray", vmin=0, vmax=255)
                row[0].set_title(label, fontsize=9)
                for ax, layer in zip(row[1:], LAYERS[:3], strict=True):
                    ax.imshow(np.mean(data[layer], axis=0), cmap="magma")
                    ax.set_title(f"{layer} channel mean", fontsize=9)
            for ax in row:
                ax.axis("off")
        fig.savefig(directory / "feature-maps.png", dpi=160)
        plt.close(fig)

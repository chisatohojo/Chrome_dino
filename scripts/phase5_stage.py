"""Official Chrome pixel acceptance and CPU/CUDA experiment benchmarks."""

import json
import subprocess
from dataclasses import replace
from statistics import median
from time import perf_counter

import numpy as np
import torch
from phase3_train import resource_samples
from phase4_0_train import resources
from PIL import Image

from chrome_dino.cnn import PARAMETERS, PixelQNetwork
from chrome_dino.cnn_training import PixelTraining
from chrome_dino.dqn_training import train
from chrome_dino.evaluation import locked_env, save_json
from chrome_dino.genetic_training import read
from chrome_dino.pixel_env import STACK, decode, locked_pixel_env, png_frame


def capture(path, env, image):
    raw = env.png()
    np.testing.assert_array_equal(png_frame(raw), image)
    (path.with_suffix(".png")).write_bytes(raw)
    Image.fromarray(image).save(path.with_name(path.name + "-gray.png"))


def check_low_bird(root):
    proof = root / "native-low-bird.json"
    if proof.is_file():
        return read(proof)
    path = root / "native-evidence"
    path.mkdir(exist_ok=True)

    def prepare(env):
        env.reset(seed=71)
        env.backend._call_runner("""function() {
            this.currentSpeed = 8.5;
            this.runningTime = this.config.clearTime + 1;
            const horizon = this.horizon, old = Math.random;
            const fixture = [0.9, 0, 0, 0.2, 0.4];
            horizon.obstacles = []; horizon.obstacleHistory = [];
            Math.random = () => fixture.shift() ?? 0.4;
            try { horizon.addNewObstacle(8.5); horizon.obstacles[0].xPos = 300; }
            finally { Math.random = old; }
        }""")

    with locked_pixel_env() as pixels:
        prepare(pixels)
        bird, *reply = pixels.step(0)
        state = pixels.state
    with locked_env() as numeric:
        prepare(numeric)
        _, *control = numeric.step(0)
        assert state == numeric.state and reply == control
        obstacle = state["obstacles"][0]
        assert (obstacle["kind"], obstacle["altitude"]) == ("pterodactyl", 0)
        left = int(obstacle["x"]) // 3
        right = (int(obstacle["x"] + obstacle["width"]) + 2) // 3
        extent = bird[-1, 33:44, left:right]
        dark_pixels = int(np.count_nonzero(extent < 180))
        if dark_pixels < 12:
            raise ValueError("the low pterodactyl sprite is absent from the shrunk image")
        capture(path / "pterodactyl-low", numeric, bird[-1])
    result = {"obstacle": obstacle, "dark_pixels": dark_pixels, "maximum_abs_pixel_difference": 0}
    save_json(proof, result)
    return result


def check_native(root):
    check_low_bird(root)
    proof = root / "native.json"
    if proof.is_file():
        return read(proof)
    path = root / "native-evidence"
    path.mkdir(exist_ok=True)
    covered = {"day"}
    with locked_pixel_env() as pixels, locked_env() as numeric:
        initial, _ = pixels.reset(seed=7)
        numeric.reset(seed=7)
        assert pixels.state == numeric.state
        assert np.all(initial == initial[0])
        capture(path / "day", numeric, initial[-1])
        assert not np.array_equal(png_frame(numeric.png(debug=True)), initial[-1])
        states = 0
        recorded = [initial[-1]]
        for tick in range(1, 601):
            action = 1 if tick <= 4 or 254 <= tick <= 292 else 2 if 5 <= tick <= 15 else 0
            stack, *reply = pixels.step(action)
            _, *control = numeric.step(action)
            assert pixels.state == numeric.state and reply == control
            np.testing.assert_array_equal(stack[-1], png_frame(numeric.png()))
            recorded.append(stack[-1])
            for age, frame in zip((12, 8, 4, 0), stack, strict=True):
                np.testing.assert_array_equal(frame, recorded[max(0, tick - age)])
            state = pixels.state
            labels = ["collision"] if state["crashed"] else []
            if state["jumping"] and state["height"] > 8:
                labels.append("jump")
            if state["ducking"]:
                labels.append("duck")
            labels.extend(row["kind"] for row in state["obstacles"] if row["x"] < 550)
            for label in set(labels) - covered:
                capture(path / label, numeric, stack[-1])
                covered.add(label)
            states += 1
            if any(reply[1:3]):
                break
        covered.add("pterodactyl")
        for env in (pixels, numeric):
            env.reset(seed=7)
            env.backend._call_runner("function () { this.horizon.updateObstacles = () => {}; }")
        fast = pixels.backend.evaluate(
            "(() => { for(let i=0;i<3634;i++) chromeDinoResearch.advance([false,false]);"
            "return chromeDinoResearch.advanceWithPixels([false,false]);})()"
        )
        slow = numeric.backend.evaluate(
            "(() => { let s; for(let i=0;i<3635;i++) s=chromeDinoResearch.advance([false,false]); return s;})()"
        )
        assert fast["state"] == slow and slow["night"]
        capture(path / "night", numeric, decode(fast["frame"]))
        covered.add("night")
    required = {"day", "night", "duck", "jump", "collision", "pterodactyl", "cactusSmall"}
    if not required <= covered:
        raise ValueError(f"incomplete native PNG evidence: {required - covered}")
    result = {
        "matched_ticks": states,
        "maximum_abs_pixel_difference": 0,
        "conditions": sorted(covered),
    }
    save_json(proof, result)
    return result


def gpu_info():
    fields = "name,driver_version,memory.total,memory.used,utilization.gpu"
    line = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        encoding="utf-8",
    ).splitlines()[0]
    name, driver, total, used, activity = (text.strip() for text in line.split(","))
    return {
        "name": name,
        "driver": driver,
        "total_mib": int(total),
        "used_mib": int(used),
        "utilization_pct": int(activity),
    }


def network_benchmark():
    model = PixelQNetwork().eval()
    assert sum(p.numel() for p in model.parameters()) == PARAMETERS
    data = torch.from_numpy(
        np.random.default_rng(521).integers(256, size=(64, *STACK), dtype=np.uint8)
    )
    result = {}
    with torch.inference_mode():
        cpu = model(data).cpu()
        for device in ("cpu", "cuda"):
            local = PixelQNetwork().to(device).eval()
            local.load_state_dict(model.state_dict())
            values = data.to(device)
            output = local(values).cpu()
            torch.testing.assert_close(output, cpu, atol=2e-6, rtol=1e-4)
            samples = {}
            for batch in (1, 2, 64):
                durations = []
                for _ in range(3):
                    for _ in range(12):
                        local(values[:batch])
                    if device == "cuda":
                        torch.cuda.synchronize()
                    start = perf_counter()
                    for _ in range(80):
                        local(values[:batch])
                    if device == "cuda":
                        torch.cuda.synchronize()
                    durations.append((perf_counter() - start) * 1000 / 80)
                samples[batch] = median(durations)
            result[device] = {
                "inference_ms": samples,
                "max_output_difference": float((output - cpu).abs().max()),
            }
    return result


def capture_benchmark():
    values = {}
    for method, factory in (("png", locked_env), ("gray_rle", locked_pixel_env)):
        ticks = 500
        with factory() as env:
            env.reset(seed=7)
            elapsed = 0.0
            for frame in range(ticks):
                if env._needs_reset:
                    env.reset(seed=frame + 7)
                start = perf_counter()
                env.step(0)
                if method == "png":
                    png_frame(env.png())
                elapsed += perf_counter() - start
        values[method] = {"ticks": ticks, "steps_per_second": ticks / elapsed}
    return values


def benchmark(root, config, seeds):
    path = root / "performance.json"
    if path.exists():
        return read(path)
    network = network_benchmark()
    modes = (("cpu", "cpu"), ("cpu", "cuda"), ("cuda", "cuda"))
    rows = {}
    for actor, device in modes:
        for workers in (1, 2, 4):
            key = f"{actor}-{device}-{workers}"
            folder = root / "benchmark" / key
            report = folder / "result.json"
            if report.exists():
                rows[key] = read(report)
                continue
            settings = replace(
                config, environments=workers, capacity=2_000, warmup=128, epsilon_initial=0.5
            )
            torch.cuda.reset_peak_memory_stats()
            with PixelTraining(folder, settings, seeds["sampling"], actor, profile=True) as variant:
                start = perf_counter()
                with resource_samples() as samples:
                    result = train(
                        folder,
                        key,
                        seeds,
                        settings,
                        1200,
                        device=device,
                        light_steps=(),
                        full_every=1200,
                        variant=variant,
                    )
                elapsed = perf_counter() - start
                profile = variant.timings
            transfer = profile.pop("replay_sample_transfer_ms")
            process = resources(samples)
            report_data = {
                "actor": actor,
                "learner": device,
                "workers": workers,
                "steps": result["step"],
                "updates": result["updates"],
                "steps_per_second": result["step"] / elapsed,
                "resources": process,
                "cuda_peak_mib": torch.cuda.max_memory_allocated() / 1024**2,
                "gpu": gpu_info(),
                "timings_ms": {
                    name: median(items) if items else None for name, items in profile.items()
                }
                | {
                    "replay_sample": median([a for a, _ in transfer]),
                    "transfer": median([b for _, b in transfer]),
                },
            }
            save_json(report, report_data)
            rows[key] = report_data
            print(json.dumps({"benchmark": key, **report_data}), flush=True)
    selected = max(
        (item for item in rows.values() if item["workers"] == 2),
        key=lambda item: item["steps_per_second"],
    )
    result = {
        "capture": capture_benchmark(),
        "network": network,
        "runs": rows,
        "selected": selected,
    }
    save_json(path, result)
    return result

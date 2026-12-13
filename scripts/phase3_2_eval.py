"""Evaluate frozen matched discount runs and emit Phase 3.2 diagnostic summaries."""

import argparse
from dataclasses import asdict
from pathlib import Path
from statistics import median, stdev

import numpy as np
import torch
from phase3_2_train import session
from phase3_eval import greedy_diagnostics, growth, load, metric_set, score_pairs, snapshots
from plot_phase2 import events

from chrome_dino.ddqn_diagnostics import replay_distribution
from chrome_dino.ddqn_pairing import tensor_digest
from chrome_dino.discount_diagnostics import bellman_panel, distribution, grouped_return_errors
from chrome_dino.discount_experiment import PAIRS, RUNS
from chrome_dino.dqn import Batch, DQNConfig, QNetwork
from chrome_dino.dqn_evaluation import assess_run, load_weights
from chrome_dino.dqn_training import ChromeBatch, digest_file
from chrome_dino.evaluation import save_json
from chrome_dino.exploration_metrics import decision_summary, first_attainment, warmup_summary


def evaluate(root, runs=RUNS):
    if not (root / "trained.json").is_file():
        raise ValueError("complete the fixed training budgets before evaluating")
    with ChromeBatch(2) as browser:
        for name in runs:
            assess_run(root, browser, name, finalize=True)


def common_batch(baseline):
    rng = np.random.default_rng(320995)
    rows = []
    for name, _ in PAIRS:
        checkpoint = torch.load(
            baseline / name / "full/1000000.pt", map_location="cpu", weights_only=True
        )
        replay = checkpoint["replay"]
        ids = rng.choice(replay["size"], 1024, replace=False)
        rows.append(Batch(*(replay["arrays"][key][ids] for key in Batch._fields)))
    return Batch(*(torch.cat(group) for group in zip(*rows, strict=True)))


def inspect_buffers(root, baseline, pairs=PAIRS):
    panel = common_batch(baseline)
    models = QNetwork().eval(), QNetwork().eval()
    result = {}
    out = root / "bellman"
    out.mkdir(exist_ok=True)
    for old, new in pairs:
        for source, name in ((baseline, old), (root, new)):
            result[name] = {}
            for path in snapshots(source, name):
                data = torch.load(path, map_location="cpu", weights_only=True)
                models[0].load_state_dict(data["online"])
                models[1].load_state_dict(data["target"])
                step = data["step"]
                report, raw = bellman_panel(*models, panel, data["manifest"]["dqn"]["gamma"])
                result[name][str(step)] = {
                    "panel": report,
                    "replay": replay_distribution(data["replay"]),
                }
                if step == 1_000_000:
                    np.savez_compressed(out / f"{name}.npz", **raw)
    return result


def learning_diagnostics(source, name, clip):
    raw = events(source / name)
    logged = [r for r in raw if r["kind"] == "update"]
    gradients = [r for r in raw if r["kind"] == "gradients"]
    windows = [r for r in raw if r["kind"] == "exploration"]
    counts = {
        "sampled_updates": len(logged),
        "sampled_clipping": sum(row["grad_norm"] > clip for row in logged),
    }
    if gradients:
        counts.update(
            all_updates=sum(row["updates"] for row in gradients),
            all_clipped=sum(row["clipped"] for row in gradients),
        )
    summary = {
        "counts": counts,
        "grad_norm": distribution([r["grad_norm"] for r in logged]),
        "loss": distribution([r["loss"] for r in logged]),
        "exploration": decision_summary(windows),
        "tail_exploration": decision_summary(windows[-1:]),
    }
    if "batch_q" in logged[0]:
        for key in ("batch_q", "bellman", "td_error"):
            summary[key] = distribution([value for row in logged for value in row[key]])
    if "unweighted_loss" in logged[0]:
        summary["unweighted_loss"] = distribution([row["unweighted_loss"] for row in logged])
    return summary


def comparisons(metrics, pairs=PAIRS):
    changes = {}
    for key in (
        "selected_validation_median",
        "final_validation_median",
        "retention",
        "drawdown",
        "late_development_median",
        "auc_mean_score",
    ):
        before = [metrics[old][2][key] for old, _ in pairs]
        after = [metrics[new][2][key] for _, new in pairs]
        deltas = [b - a for a, b in zip(before, after, strict=True)]
        changes[key] = {
            "deltas": dict(zip("DEF", deltas, strict=True)),
            "median_delta": median(deltas),
            "improved": sum(delta < 0 if key == "drawdown" else delta > 0 for delta in deltas),
            "control_sd": stdev(before),
            "experiment_sd": stdev(after),
        }
    return {
        "training_seed_comparison": changes,
        "evaluation_seed_pairs": {
            new[-1]: score_pairs(metrics[old], metrics[new]) for old, new in pairs
        },
    }


def return_diagnostics(root, baseline, metrics, runs=RUNS, gamma=0.995):
    rows = greedy_diagnostics(baseline, root, metrics, current=runs)
    for name, models in rows.items():
        for step, data in models.items():
            with np.load(root / "diagnostics" / name / f"{int(step):07d}.npz") as archive:
                values = archive["rows"]
            data["gamma"] = gamma if name in runs else 0.99
            data["error_with_scale"] = grouped_return_errors(values)
    return rows


def publish(
    root, baseline, output, config, *, pairs=PAIRS, auxiliary=(), history=("phase3", "phase3-1")
):
    runs = tuple(new for _, new in pairs)
    report = {}
    metrics = {}
    for old, new in pairs:
        for source, name in ((baseline, old), (root, new)):
            splits, choice, summary = metric_set(source, name)
            metrics[name] = splits, choice, summary
            report[name] = {
                "splits": {
                    key: [
                        {k: row[k] for k in ("step", "summary", "weights_sha256")} for row in values
                    ]
                    for key, values in splits.items()
                },
                "decision": choice,
                "stability": summary,
                "attainment": first_attainment(splits["development8"]),
                "runtime": load(source / name / "resources-1000000.json"),
            }
    pairing = load(root / "pairing.json")
    portfolio = {}
    for name in ("smoke", *runs, *auxiliary):
        settings = load(root / name / "manifest.json")["dqn"]
        portfolio[name] = [
            {
                "path": f.relative_to(root).as_posix(),
                "bytes": f.stat().st_size,
                "sha256": digest_file(f),
                "step": int(f.stem.split("-")[0]),
                "gamma": settings["gamma"],
                "replay_mode": settings.get("replay_mode", "uniform"),
            }
            for f in sorted((root / name).glob("*/*.pt"))
        ]
        if name in runs:
            model, saved = load_weights(root / name / "weights/0000000.pt")
            if (
                saved["manifest"]["dqn"] != asdict(config)
                or tensor_digest(model.state_dict()) != pairing[name]["initial_tensor_sha256"]
            ):
                raise ValueError(f"paired initial conditions changed for {name}")
            pairing[name]["warmup"] = load(root / name / "warmup-proof.json")
            pairing[name]["warmup"]["summary"] = warmup_summary(events(root / name), config.warmup)
    learning = {
        name: learning_diagnostics(root if name in runs else baseline, name, config.clip_norm)
        for name in metrics
    }
    result = {
        "runs": report,
        **comparisons(metrics, pairs),
        "historical": {
            "phase1": load(Path("docs/results/phase1/validation.json"))["agents"],
            **{
                phase: {
                    name: data["stability"]
                    for name, data in load(Path(f"docs/results/{phase}/metrics.json"))[
                        "runs"
                    ].items()
                }
                for phase in history
            },
        },
        "final_evaluation_count": 0,
        "config": asdict(config),
    }
    for label, data in (
        ("metrics", result),
        ("learning", learning),
        ("checkpoints", portfolio),
        ("pairing", pairing),
        ("smoke", load(root / "smoke.json")),
    ):
        save_json(output / f"{label}.json", data)
    save_json(output / "buffers.json", inspect_buffers(root, baseline, pairs))
    save_json(output / "growth.json", growth(root, metrics, runs))
    save_json(
        output / "returns.json", return_diagnostics(root, baseline, metrics, runs, config.gamma)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path("outputs/phase3-2"), type=Path)
    parser.add_argument("--control", default=Path("outputs/phase3-1"), type=Path)
    parser.add_argument("--out", default=Path("docs/results/phase3-2"), type=Path)
    parser.add_argument("--config", default=Path("configs/phase3_2.toml"), type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with session(args.root):
        evaluate(args.root)
        publish(args.root, args.control, args.out, DQNConfig.load(args.config))


if __name__ == "__main__":
    main()

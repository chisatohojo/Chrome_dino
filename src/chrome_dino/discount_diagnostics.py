"""Scale-aware return and Bellman diagnostics for frozen policies."""

from itertools import pairwise

import numpy as np
import torch
from torch.nn import functional as F

from .ddqn_diagnostics import KIND_LABELS, SPEED_EDGES, errors
from .dqn import double_dqn_target


def distribution(values):
    values = np.asarray(values)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("distribution requires finite samples")
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "max_abs": float(np.abs(values).max()),
        "quantiles": np.quantile(values, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]).tolist(),
    }


def scaled_error(q, returns):
    q, returns = np.asarray(q), np.asarray(returns)
    summary = errors(q - returns)
    if not len(q):
        return summary
    denominator = float(np.abs(returns).mean())
    summary.update(
        mean_return=float(returns.mean()),
        mean_absolute_return=denominator,
        normalized={
            key: summary[key] / denominator if denominator else None
            for key in ("signed_mean", "mae", "rmse")
        },
    )
    return summary


def grouped_return_errors(rows):
    q, observed, action, speed, obstacle = rows.T
    return {
        "overall": scaled_error(q, observed),
        "action": {
            name: scaled_error(q[action == i], observed[action == i])
            for i, name in enumerate(("NOOP", "JUMP", "DUCK"))
        },
        "obstacle": {
            name: scaled_error(q[obstacle == i], observed[obstacle == i])
            for i, name in enumerate(KIND_LABELS)
        },
        "speed": {
            f"{low}–{high}": scaled_error(
                q[(speed >= low) & (speed < high)], observed[(speed >= low) & (speed < high)]
            )
            for low, high in pairwise(SPEED_EDGES)
        },
    }


@torch.inference_mode()
def bellman_panel(online, target, batch, gamma):
    q = online(batch.obs)
    values = q.gather(1, batch.actions[:, None]).squeeze(1)
    predicted = double_dqn_target(online, target, batch, gamma)
    td = values - predicted
    online_actions = online(batch.next_obs).argmax(dim=1)
    target_actions = target(batch.next_obs).argmax(dim=1)
    tensors = {"q": q.flatten().numpy(), "bellman": predicted.numpy(), "td_error": td.numpy()}
    valid = ~batch.terminated
    agreement = (online_actions[valid] == target_actions[valid]).float().mean()
    return {
        **{key: distribution(value) for key, value in tensors.items()},
        "gamma": gamma,
        "huber_loss": float(F.smooth_l1_loss(values, predicted)),
        "nonterminated_actions": int(valid.sum()),
        "argmax_agreement": float(agreement) if valid.any() else None,
    }, tensors

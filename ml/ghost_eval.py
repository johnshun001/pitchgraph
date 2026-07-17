"""Comparable causal baselines, metrics, and release-gate checks."""

from __future__ import annotations

import numpy as np

from .slot_association import PlayerObservation, StableSlotAssociator

AGE_BUCKETS = ((0, 1), (1, 2), (2, 5), (5, 10), (10, np.inf))


def baseline_rollouts(
    observations: np.ndarray,
    visible: np.ndarray,
    active: np.ndarray,
    fps: float,
    prior: np.ndarray,
) -> dict[str, np.ndarray]:
    """Freeze, damped velocity, alpha-beta Kalman, and formation baselines."""
    T, N, _ = observations.shape
    methods = {name: np.empty((T, N, 2), dtype=np.float32) for name in (
        "freeze", "damped_velocity", "kalman", "formation_prior"
    )}
    states = {name: prior.astype(np.float32).copy() for name in methods}
    velocities = {name: np.zeros((N, 2), dtype=np.float32) for name in methods}
    formation_offsets = prior.copy()
    dt = 1.0 / fps
    for t in range(T):
        seen = visible[t] & active[t] & np.isfinite(observations[t]).all(axis=1)
        for name in methods:
            p, v = states[name], velocities[name]
            if name == "freeze":
                prediction = p
            elif name == "damped_velocity":
                v = v * 0.93
                prediction = p + v * dt
            elif name == "kalman":
                v = v * 0.985
                prediction = p + v * dt
            else:
                prediction = p.copy()
                for team_slice in (slice(0, 11), slice(11, 22)):
                    team_seen = seen[team_slice]
                    if team_seen.any():
                        obs_team = observations[t, team_slice][team_seen]
                        prior_team = formation_offsets[team_slice][team_seen]
                        shift = np.nanmean(obs_team - prior_team, axis=0)
                        prediction[team_slice] = formation_offsets[team_slice] + shift
            if name == "kalman" and seen.any():
                innovation = observations[t, seen] - prediction[seen]
                prediction[seen] += 0.85 * innovation
                v[seen] += 0.35 * innovation / dt
            else:
                if seen.any():
                    v[seen] = (observations[t, seen] - p[seen]) / dt
                    prediction[seen] = observations[t, seen]
            states[name], velocities[name] = prediction, v
            methods[name][t] = prediction
    return methods


def _ages(visible: np.ndarray) -> np.ndarray:
    age = np.zeros_like(visible, dtype=np.float32)
    for t in range(1, len(visible)):
        age[t] = np.where(visible[t], 0, age[t - 1] + 1)
    return age


def hidden_metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
    visible: np.ndarray,
    active: np.ndarray,
    fps: float,
    pitch_width: float,
    pitch_length: float,
    log_std: np.ndarray | None = None,
) -> dict:
    finite = np.isfinite(truth).all(axis=2)
    hidden = active & finite & ~visible
    error = np.linalg.norm(prediction - np.nan_to_num(truth), axis=2)
    age_s = _ages(visible) / fps
    values = error[hidden]
    result = {
        "hidden_ade_yd": round(float(values.mean()), 4) if len(values) else None,
        "hidden_frames": int(hidden.sum()),
        "by_age": {},
    }
    for lo, hi in AGE_BUCKETS:
        mask = hidden & (age_s >= lo) & (age_s < hi)
        label = f"{lo:g}-{hi:g}s" if np.isfinite(hi) else f"{lo:g}s+"
        result["by_age"][label] = {
            "ade_yd": round(float(error[mask].mean()), 4) if mask.any() else None,
            "n": int(mask.sum()),
        }
    # Error immediately before a hidden player reappears.
    reappears = np.zeros_like(hidden)
    reappears[:-1] = hidden[:-1] & visible[1:]
    result["reappearance_fde_yd"] = (
        round(float(error[reappears].mean()), 4) if reappears.any() else None
    )
    outside = (
        (prediction[..., 0] < 0) | (prediction[..., 0] > pitch_width)
        | (prediction[..., 1] < 0) | (prediction[..., 1] > pitch_length)
    ) & active
    result["boundary_violation_pct"] = round(100 * float(outside.sum()) / max(int(active.sum()), 1), 5)
    velocity = np.diff(prediction, axis=0) * fps
    acceleration = np.diff(velocity, axis=0) * fps
    jerk = np.diff(acceleration, axis=0) * fps
    result["mean_jerk_yd_s3"] = round(float(np.linalg.norm(jerk, axis=2).mean()), 4) if len(jerk) else 0.0
    if log_std is not None and hidden.any():
        std = np.exp(log_std)
        normalized = np.abs(prediction - np.nan_to_num(truth)) / np.maximum(std, 1e-6)
        # Per-axis 1.96 sigma interval coverage.
        result["uncertainty_95_coverage_pct"] = round(
            100 * float((normalized[hidden] <= 1.96).all(axis=1).mean()), 3
        )
    return result


def identity_metrics(
    truth: np.ndarray,
    visible: np.ndarray,
    teams: np.ndarray,
    prior: np.ndarray | None = None,
    seed: int = 0,
) -> dict:
    """Evaluate slot recovery from shuffled, intermittently visible detections."""
    rng = np.random.default_rng(seed)
    associator = StableSlotAssociator()
    predicted = (
        np.asarray(prior, dtype=float).copy()
        if prior is not None else np.nan_to_num(truth[0], nan=0.0).copy()
    )
    previous_assignment: dict[int, int] = {}
    correct = total = switches = continuity_opportunities = 0
    for t in range(len(truth)):
        slots = np.where(visible[t] & np.isfinite(truth[t]).all(axis=1))[0]
        shuffled = rng.permutation(slots)
        observations = [
            PlayerObservation(
                float(truth[t, slot, 0]), float(truth[t, slot, 1]), int(teams[slot]),
                tracker_id=int(slot), player_id=str(slot),
            )
            for slot in shuffled
        ]
        assigned = associator.assign(predicted, observations)
        for item in assigned:
            true_slot = int(item.observation.tracker_id)
            correct += int(item.slot == true_slot)
            total += 1
            if true_slot in previous_assignment:
                continuity_opportunities += 1
                if previous_assignment[true_slot] != item.slot:
                    switches += 1
            previous_assignment[true_slot] = item.slot
            predicted[item.slot] = [item.observation.x, item.observation.y]
    return {
        # Dataset slot numbers are arbitrary at cold start; continuity after
        # first assignment is the operational identity metric.
        "dataset_slot_accuracy_pct": round(100 * correct / max(total, 1), 3),
        "identity_continuity_pct": round(
            100 * (continuity_opportunities - switches) / max(continuity_opportunities, 1), 3
        ),
        "continuity_opportunities": continuity_opportunities,
        "assigned_detections": total,
        "id_switches": switches,
    }


def release_gate(seed_reports: list[dict], minimum_improvement: float = 0.20) -> dict:
    """Apply the documented three-seed acceptance policy."""
    if len(seed_reports) < 3:
        return {"passed": False, "reason": "three seed reports are required"}
    improvements, bucket_wins, long_ok, boundaries = [], [], [], []
    for report in seed_reports:
        model = report["model"]
        baselines = report["baselines"]
        best = min(v["hidden_ade_yd"] for v in baselines.values() if v["hidden_ade_yd"] is not None)
        improvements.append((best - model["hidden_ade_yd"]) / best)
        best_by_bucket = {}
        for label in model["by_age"]:
            vals = [v["by_age"][label]["ade_yd"] for v in baselines.values()]
            vals = [v for v in vals if v is not None]
            best_by_bucket[label] = min(vals) if vals else np.inf
        bucket_wins.append(sum(
            item["ade_yd"] is not None and item["ade_yd"] < best_by_bucket[label]
            for label, item in model["by_age"].items()
        ))
        freeze_long = baselines["freeze"]["by_age"]["10s+"]["ade_yd"]
        model_long = model["by_age"]["10s+"]["ade_yd"]
        long_ok.append(model_long is not None and freeze_long is not None and model_long <= freeze_long)
        boundaries.append(model["boundary_violation_pct"])
    passed = (
        min(improvements) >= minimum_improvement
        and min(bucket_wins) >= 3
        and all(long_ok)
        and max(boundaries) < 0.1
    )
    return {
        "passed": bool(passed),
        "minimum_improvement_pct": round(100 * min(improvements), 2),
        "minimum_bucket_wins": int(min(bucket_wins)),
        "long_gap_not_worse_than_freeze": bool(all(long_ok)),
        "maximum_boundary_violation_pct": float(max(boundaries)),
    }

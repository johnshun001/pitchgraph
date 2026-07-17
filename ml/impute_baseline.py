"""Baselines for off-screen player imputation — the bar the model must clear.

Under simulated broadcast occlusion, every hidden player still has a known true
position (the GNSS/Metrica truth). The dumbest useful guesses are:

  freeze : "they're where I last saw them"      (last visible position)
  linear : "they kept going"                    (last visible position + v*dt,
           physics-capped at MAX_PLAYER_SPEED so a stale velocity can't fling a
           ghost off the pitch)

We walk time forward causally — at each frame only past visibility is known —
tracking each player's last-seen position, velocity, and how long they've been
hidden. Error is mean Euclidean distance (yards) between guess and truth on
hidden player-frames, bucketed by occlusion age: the longer someone's been off
camera, the harder the guess, and that curve is exactly what a memoryful model
should bend down.

Run:
    python -m pitchgraph.ml.impute_baseline
"""

from __future__ import annotations

import numpy as np

from .features import MAX_PLAYER_SPEED
from .occlusion import CameraConfig, calibrate_half_len, visible_mask
from .soccertrack_match import load_match

# occlusion-age buckets in seconds -> labels
_BUCKETS_S = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 1e9)]


def _bucket_label(age_s: float) -> str:
    for lo, hi in _BUCKETS_S:
        if lo <= age_s < hi:
            return f"{lo:g}-{hi:g}s" if hi < 1e9 else f"{lo:g}s+"
    return "?"


def baseline_errors(pos: np.ndarray, is_ball: np.ndarray, vis: np.ndarray,
                    fps: float) -> dict:
    """Causal freeze/linear errors on hidden player-frames, bucketed by age.

    pos[T,N,2] truth, vis[T,N] visibility (from `visible_mask`). Returns per-
    method overall mean error and per-age-bucket means (yards).
    """
    T, N, _ = pos.shape
    dt = 1.0 / fps
    players = np.where(~is_ball)[0]

    last_pos = {i: None for i in players}     # last seen position
    last_vel = {i: np.zeros(2) for i in players}
    hidden_since = {i: None for i in players}  # frame index when occlusion began

    rec = {"freeze": [], "linear": []}        # (age_s, err) tuples

    for t in range(T):
        for i in players:
            seen = vis[t, i] and np.isfinite(pos[t, i]).all()
            if seen:
                if last_pos[i] is not None:
                    last_vel[i] = (pos[t, i] - last_pos[i]) * fps  # yd/s
                last_pos[i] = pos[t, i].copy()
                hidden_since[i] = None
                continue
            # hidden this frame
            if last_pos[i] is None or not np.isfinite(pos[t, i]).all():
                continue                       # never seen yet / truly absent
            if hidden_since[i] is None:
                hidden_since[i] = t
            age_s = (t - hidden_since[i] + 1) * dt
            truth = pos[t, i]

            freeze = last_pos[i]
            v = last_vel[i]
            sp = np.linalg.norm(v)
            if sp > MAX_PLAYER_SPEED:          # cap a stale velocity
                v = v * (MAX_PLAYER_SPEED / sp)
            linear = last_pos[i] + v * age_s

            rec["freeze"].append((age_s, float(np.linalg.norm(freeze - truth))))
            rec["linear"].append((age_s, float(np.linalg.norm(linear - truth))))

    out = {}
    for method, rows in rec.items():
        if not rows:
            out[method] = {"overall": float("nan"), "n": 0, "by_age": {}}
            continue
        ages = np.array([r[0] for r in rows])
        errs = np.array([r[1] for r in rows])
        by_age = {}
        for lo, hi in _BUCKETS_S:
            m = (ages >= lo) & (ages < hi)
            if m.any():
                label = f"{lo:g}-{hi:g}s" if hi < 1e9 else f"{lo:g}s+"
                by_age[label] = {"mean_yd": round(float(errs[m].mean()), 3),
                                 "n": int(m.sum())}
        out[method] = {
            "overall_mean_yd": round(float(errs.mean()), 3),
            "n_hidden_frames": int(len(errs)),
            "by_age": by_age,
        }
    return out


def main():
    import json

    cfg, pos, team, is_ball, fps = load_match(fps_out=10)
    cam = calibrate_half_len(pos, is_ball, target_fraction=0.48)
    vis = visible_mask(pos, is_ball, cam)
    import sys
    print(f"match pos{pos.shape} fps={fps:.1f}  camera half_len={cam.half_len:.1f}yd",
          file=sys.stderr)
    res = baseline_errors(pos, is_ball, vis, fps)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

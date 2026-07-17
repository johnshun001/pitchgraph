"""Measurement harness so 'better' is provable.

Reports ADE (avg displacement error over the horizon) and FDE (final error) in
yards, at 1s/2s/4s, for the GNN vs two physics baselines:
  - constant velocity     (keep last step)
  - constant acceleration (keep last step + last accel)
Broken down by players vs ball. Lower is better.
"""

from __future__ import annotations

import numpy as np
import torch

from ..config import PitchConfig
from .dataset import build_arrays
from .features import knn_index, node_features, edge_features


def _stable_windows(pos, horizon, max_windows=400, seed=0):
    """Yield (start_t, node_idx) where the same nodes exist over [t-1, t+horizon]."""
    T = pos.shape[0]
    rng = np.random.default_rng(seed)
    starts = list(range(1, T - horizon - 1))
    rng.shuffle(starts)
    out = []
    for t in starts:
        block = pos[t - 1:t + horizon + 1]
        valid = np.isfinite(block).all(axis=(0, 2))
        if valid.sum() >= 6:
            out.append((t, np.where(valid)[0]))
        if len(out) >= max_windows:
            break
    return out


def gnn_step_fn(model, cfg, device):
    def step(p, v, a, team, is_ball):
        pt = torch.tensor(p, dtype=torch.float)
        vt = torch.tensor(v, dtype=torch.float)
        at = torch.tensor(a, dtype=torch.float)
        tm = torch.tensor(team); ib = torch.tensor(is_ball)
        ei = knn_index(pt, 6)
        x = node_features(pt, vt, at, tm, ib, cfg).to(device)
        ea = edge_features(pt, vt, tm, ei).to(device)
        with torch.no_grad():
            dv = model.predict_mean(x, ei.to(device), ea)
        return dv.cpu().numpy()
    return step


def const_velocity_step(p, v, a, team, is_ball):
    return v


def const_accel_step(p, v, a, team, is_ball):
    return v + a


def _rollout_errors(pos, windows, step_fn, horizon, is_ball, team):
    """Return (player_ade, player_fde, ball_ade, ball_fde) in yards."""
    p_errs, b_errs = [], []   # each: list of per-step mean errors over horizon
    for t, idx in windows:
        sub_isball = is_ball[idx]
        sub_team = team[idx]
        p = pos[t, idx].copy()
        v = (pos[t, idx] - pos[t - 1, idx]).copy()
        a = v - (pos[t - 1, idx] - pos[t - 2, idx]) if t >= 2 else np.zeros_like(v)
        step_err_p, step_err_b = [], []
        for h in range(1, horizon + 1):
            dv = step_fn(p, v, a, sub_team, sub_isball)
            a = dv - v
            v = dv
            p = p + dv
            gt = pos[t + h, idx]
            err = np.linalg.norm(p - gt, axis=1)
            step_err_p.append(err[~sub_isball].mean())
            if sub_isball.any():
                step_err_b.append(err[sub_isball].mean())
        p_errs.append(step_err_p)
        if step_err_b:
            b_errs.append(step_err_b)
    p_errs = np.array(p_errs); b_errs = np.array(b_errs) if b_errs else None
    pa, pf = p_errs.mean(), p_errs[:, -1].mean()
    ba = bf = float("nan")
    if b_errs is not None:
        ba, bf = b_errs.mean(), b_errs[:, -1].mean()
    return pa, pf, ba, bf


def evaluate(model, players, ball, cfg: PitchConfig, device="cpu",
             horizons=(5, 10, 20), fps=5.0, model_name="GNN"):
    pos, team, is_ball = build_arrays(players, ball)
    if model is not None:
        model.eval()
    preds = {"constant-velocity": const_velocity_step,
             "constant-accel": const_accel_step}
    if model is not None:
        preds[model_name] = gnn_step_fn(model, cfg, device)

    print(f"{'horizon':>8} {'predictor':>18} {'player ADE':>11} {'player FDE':>11} "
          f"{'ball ADE':>9} {'ball FDE':>9}")
    results = {}
    for H in horizons:
        windows = _stable_windows(pos, H)
        for name, fn in preds.items():
            pa, pf, ba, bf = _rollout_errors(pos, windows, fn, H, is_ball, team)
            results[(H, name)] = (pa, pf, ba, bf)
            print(f"{H/fps:>6.0f}s {name:>18} {pa:>11.2f} {pf:>11.2f} "
                  f"{ba:>9.2f} {bf:>9.2f}")
        print()
    return results

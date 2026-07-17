"""Learned threat value + a credible 'best move'.

With Metrica events available, V(state) is an outcome-grounded xT-style value:
the predicted probability of a shot in the next short horizon. Without events,
we fall back to the original self-supervised proxy: expected ball progress
toward the attacking goal over the next H frames (yards).

`recommend_best_move` then rolls everyone one step with the trajectory GNN and,
for each candidate move of the chosen player, scores the resulting state with V —
choosing the move that most increases the team's expected threat. We report the
predicted value gain and validate V (Pearson r + sign accuracy) on held-out data.
"""

from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn as nn

from ..config import PitchConfig
from .dataset import build_arrays
from . import predict as P

VAL_DIM = 10


def infer_attack_dirs(pos, team, is_ball):
    """Sign per team for the length axis: +1 attacks y=L, -1 attacks y=0.

    Heuristic: the team whose players sit at smaller mean y defends y=0, so it
    attacks +y.
    """
    ys = pos[..., 1]
    m0 = np.nanmean(ys[:, (team == 0) & ~is_ball])
    m1 = np.nanmean(ys[:, (team == 1) & ~is_ball])
    if m0 <= m1:
        return {0: 1.0, 1: -1.0}
    return {0: -1.0, 1: 1.0}


def possessing_team(pos, t, team, is_ball):
    bi = int(np.where(is_ball)[0][0])
    d = np.linalg.norm(pos[t] - pos[t, bi], axis=1)
    d[is_ball] = np.inf
    valid = np.isfinite(d)
    if not valid.any():
        return 0
    return int(team[np.nanargmin(np.where(valid, d, np.inf))])


def state_features(p, v, team, is_ball, sign, cfg: PitchConfig, poss):
    """Direction-agnostic global state vector (length VAL_DIM)."""
    bi = int(np.where(is_ball)[0][0])
    L, W = cfg.length_yards, cfg.width_yards

    def prog(y):  # signed progress coordinate in [0,1]
        return (y / L) if sign > 0 else ((L - y) / L)

    bx, by = p[bi]
    bvy = v[bi, 1] * sign
    pmask = (team == poss) & ~is_ball
    omask = (team == (1 - poss)) & ~is_ball
    pc = p[pmask]; oc = p[omask]
    pcx = pc[:, 0].mean() / W if len(pc) else 0.5
    pcy = prog(pc[:, 1].mean()) if len(pc) else 0.5
    ocy = prog(oc[:, 1].mean()) if len(oc) else 0.5
    dball = np.linalg.norm(pc - p[bi], axis=1).mean() / L if len(pc) else 1.0
    ahead = (np.array([prog(y) for y in pc[:, 1]]) > prog(by)).mean() if len(pc) else 0.0
    nopp = np.linalg.norm(oc - p[bi], axis=1).min() / L if len(oc) else 1.0
    return np.array([bx / W, prog(by), v[bi, 0] / 5, bvy / 5,
                     pcx, pcy, ocy, dball, ahead, nopp], dtype=np.float32)


class VModel(nn.Module):
    def __init__(self, dim=VAL_DIM, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build_value_data(players, ball, cfg, H=15):
    pos, team, is_ball = build_arrays(players, ball)
    dirs = infer_attack_dirs(pos, team, is_ball)
    bi = int(np.where(is_ball)[0][0])
    X, Y = [], []
    T = pos.shape[0]
    for t in range(1, T - H - 1):
        if not (np.isfinite(pos[t, bi]).all() and np.isfinite(pos[t + H, bi]).all()):
            continue
        poss = possessing_team(pos, t, team, is_ball)
        sign = dirs[poss]
        v = pos[t] - pos[t - 1]
        X.append(state_features(pos[t], v, team, is_ball, sign, cfg, poss))
        Y.append((pos[t + H, bi, 1] - pos[t, bi, 1]) * sign)   # signed ball progress (yd)
    return np.array(X), np.array(Y, dtype=np.float32), dirs


def train_value(players, ball, cfg, H=15, epochs=120, device="cpu",
                prefer_outcomes=True, outcome_events="data/metrica/Sample_Game_2_Events.csv",
                fps_out=5.0):
    if prefer_outcomes and os.path.exists(outcome_events):
        from .outcomes import train_outcome_value
        return train_outcome_value(players, ball, cfg, events_path=outcome_events,
                                   fps_out=fps_out, horizon_s=H / fps_out,
                                   epochs=epochs, device=device)

    X, Y, dirs = build_value_data(players, ball, cfg, H)
    n = len(X); ntr = int(0.8 * n)
    Xt = torch.tensor(X[:ntr]); Yt = torch.tensor(Y[:ntr])
    Xv = torch.tensor(X[ntr:]); Yv = torch.tensor(Y[ntr:])
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    model = VModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    lossf = nn.SmoothL1Loss()
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        pred = model(((Xt - mu) / sd).to(device))
        loss = lossf(pred, Yt.to(device)); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pv = model(((Xv - mu) / sd).to(device)).cpu().numpy()
    yv = Yv.numpy()
    r = float(np.corrcoef(pv, yv)[0, 1]) if len(yv) > 2 else float("nan")
    sign_acc = float(((pv > 0) == (yv > 0)).mean())
    print(f"[value] trained on {ntr} frames | val Pearson r={r:.3f} | "
          f"sign-acc={sign_acc:.2f} (predicting {H}-frame ball progress)")
    return {"kind": "progress", "model": model, "mu": mu.to(device), "sd": sd.to(device),
            "dirs": dirs, "H": H, "value_label": "expected ball progress",
            "value_unit": "yd"}


def value_of(vm, p, v, team, is_ball, cfg, poss):
    if vm.get("kind") == "outcome":
        from .outcomes import predict_outcomes
        return predict_outcomes(vm, p, v, team, is_ball, cfg, poss)["shot_prob"]

    sign = vm["dirs"][poss]
    x = torch.tensor(state_features(p, v, team, is_ball, sign, cfg, poss))[None].to(vm["mu"].device)
    with torch.no_grad():
        return float(vm["model"]((x - vm["mu"]) / vm["sd"]).item())


def describe_value(vm, p, v, team, is_ball, cfg, poss):
    if vm.get("kind") == "outcome":
        from .outcomes import predict_outcomes
        return predict_outcomes(vm, p, v, team, is_ball, cfg, poss)
    return {"value": value_of(vm, p, v, team, is_ball, cfg, poss)}


def recommend_best_move(gnn, vm, pos, team, is_ball, cfg, t, node,
                        device="cpu", n_dirs=8, speed=None):
    """Best move for `node`: maximize learned threat after a 1-step GNN rollout."""
    poss = int(team[node])
    v_now = pos[t] - pos[t - 1]
    if speed is None:
        sp = np.linalg.norm(v_now[~is_ball], axis=1)
        speed = float(np.nanmean(sp)) or 0.5

    # GNN one-step prediction for everyone (the "what's happening" baseline)
    nxt = P.rollout(gnn, pos, team, is_ball, cfg, t, 1, device)[-1]
    v_base = nxt - pos[t]
    v_now_val = value_of(vm, pos[t], v_now, team, is_ball, cfg, poss)
    now_detail = describe_value(vm, pos[t], v_now, team, is_ball, cfg, poss)
    decimals = 4 if vm.get("value_unit") == "prob" else 3

    here = pos[t, node]
    cands = []
    for a in np.linspace(0, 2 * np.pi, n_dirs, endpoint=False):
        d = np.array([np.cos(a), np.sin(a)]) * speed
        p2 = nxt.copy(); v2 = v_base.copy()
        p2[node] = np.clip(here + d, [0, 0], [cfg.width_yards, cfg.length_yards])
        v2[node] = p2[node] - here
        val = value_of(vm, p2, v2, team, is_ball, cfg, poss)
        cands.append({"dir_deg": round(np.degrees(a)), "value": round(val, decimals),
                      "gain": round(val - v_now_val, decimals), "next": p2[node]})
    best = max(cands, key=lambda c: c["value"])
    return {"player_node": node, "team": "home" if poss == 0 else "away",
            "here": here, "value_now": round(v_now_val, decimals),
            "value_label": vm.get("value_label", "expected ball progress"),
            "value_unit": vm.get("value_unit", "yd"),
            "now": now_detail,
            "best": best, "candidates": cands}

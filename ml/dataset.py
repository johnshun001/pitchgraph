"""Build GNN datasets from a loaded game (players + ball paths in yards).

Two products:
  - `make_samples`  : one graph per frame for single-step velocity prediction.
                      Variable membership -> substitutions handled naturally.
  - `make_sequences`: short windows of stable membership for multi-step rollout
                      training (lets the model learn to not drift).

`augment=True` adds pitch-mirrored copies (width flip, length flip) — cheap
generalization, since soccer dynamics are symmetric.
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from ..config import PitchConfig
from .features import knn_index, node_features, edge_features


def build_arrays(players, ball):
    """pos[T,P,2] with NaN where absent, ball appended as last node."""
    T = len(ball.path)
    pos_p = np.stack([[p.position(t) for t in range(T)] for p in players], axis=1)
    team = np.array([0 if p.team == "home" else 1 for p in players])
    bpos = np.array(ball.path).reshape(T, 1, 2)
    pos = np.concatenate([pos_p, bpos], axis=1)
    team = np.concatenate([team, [-1]])
    is_ball = np.concatenate([np.zeros(len(players), bool), [True]])
    return pos, team, is_ball


def _flips(cfg: PitchConfig):
    """Return list of (name, fn) position transforms; fn maps pos[...,2]->pos."""
    W, L = cfg.width_yards, cfg.length_yards
    out = [("id", lambda p: p)]
    out.append(("flipW", lambda p: np.stack([W - p[..., 0], p[..., 1]], -1)))
    out.append(("flipL", lambda p: np.stack([p[..., 0], L - p[..., 1]], -1)))
    return out


def _frame_graph(p_now, p_prev, p_prev2, p_next, team, is_ball, cfg, k):
    """Build one Data for a frame given raw position rows (numpy [N,2])."""
    valid = np.isfinite(p_now).all(1) & np.isfinite(p_prev).all(1) & np.isfinite(p_next).all(1)
    if valid.sum() < 4:
        return None
    idx = np.where(valid)[0]
    p = torch.tensor(p_now[idx], dtype=torch.float)
    v = torch.tensor((p_now - p_prev)[idx], dtype=torch.float)
    pv2 = np.where(np.isfinite(p_prev2).all(1, keepdims=True), p_prev2, p_prev)
    a = torch.tensor(((p_now - p_prev) - (p_prev - pv2))[idx], dtype=torch.float)
    tm = torch.tensor(team[idx])
    ib = torch.tensor(is_ball[idx])
    y = torch.tensor((p_next - p_now)[idx], dtype=torch.float)

    ei = knn_index(p, k)
    ea = edge_features(p, v, tm, ei)
    d = Data(x=node_features(p, v, a, tm, ib, cfg), edge_index=ei, edge_attr=ea, y=y)
    d.is_ball = ib
    d.team = tm
    return d


def make_samples(players, ball, cfg: PitchConfig, k: int = 6, augment: bool = False,
                 stride: int = 1):
    """One graph per frame. `stride`>1 keeps every Nth frame (near-free speedup:
    consecutive frames barely differ at 5fps)."""
    pos0, team, is_ball = build_arrays(players, ball)
    T = pos0.shape[0]
    flips = _flips(cfg) if augment else [("id", lambda p: p)]
    samples = []
    for _, fn in flips:
        pos = fn(pos0)
        for t in range(2, T - 1, max(1, stride)):
            d = _frame_graph(pos[t], pos[t - 1], pos[t - 2], pos[t + 1],
                             team, is_ball, cfg, k)
            if d is not None:
                d.frame = t
                samples.append(d)
    return samples


def make_sequences(players, ball, cfg: PitchConfig, length: int = 6,
                   k: int = 6, augment: bool = False, stride: int = 1):
    """Windows where the SAME nodes are present for `length` consecutive frames."""
    pos0, team, is_ball = build_arrays(players, ball)
    T = pos0.shape[0]
    flips = _flips(cfg) if augment else [("id", lambda p: p)]
    seqs = []
    for _, fn in flips:
        pos = fn(pos0)
        for t in range(1, T - length - 1, max(1, stride)):
            block = pos[t - 1:t + length + 1]              # need t-1 for velocity
            valid = np.isfinite(block).all(axis=(0, 2))    # nodes present throughout
            if valid.sum() < 6:
                continue
            idx = np.where(valid)[0]
            seqs.append({
                "pos": torch.tensor(pos[t - 1:t + length + 1, idx], dtype=torch.float),
                "team": torch.tensor(team[idx]),
                "is_ball": torch.tensor(is_ball[idx]),
                "k": k,
            })
    return seqs

"""Central featurization shared by dataset / training / rollout / value.

Keeping this in one place guarantees the GNN sees identical features whether it's
training, being evaluated, or rolling out autoregressively (where positions are
the model's own predictions).

Node features (F=15):
    x/W, y/L, vx, vy, speed, ax, ay,
    dist_ball, ball_dir_x, ball_dir_y, dist_end0, dist_endL,
    is_ball, is_home, is_away

Edge features (De=6), src->dst:
    rel_x, rel_y, rel_vx, rel_vy, same_team, dist
Edges are kNN by position (built with cdist+topk; no torch-cluster needed).
"""

from __future__ import annotations

import numpy as np
import torch

from ..config import PitchConfig

NODE_DIM = 15
EDGE_DIM = 6

# Realistic motion envelopes (yards/second and yards/second^2). Shared by the
# in-architecture integrator (model.py) and the inference-time clamp (predict.py)
# so "what's physically possible" is defined in exactly one place.
MAX_PLAYER_SPEED = 9.5       # ~elite sprint
MAX_BALL_SPEED = 34.0        # ~driven pass/shot
MAX_PLAYER_ACCEL = 7.0       # ~human burst (forward/braking)
MAX_BALL_ACCEL = 60.0        # kicks change ball velocity fast
# Lateral-accel budget sets the turning radius: max heading change per step is
# ~ lat_accel * dt / speed, so fast players turn wide, slow players can pivot.
MAX_PLAYER_LAT_ACCEL = 8.0   # ~hard cut at speed
MAX_BALL_LAT_ACCEL = 1.0e4   # ball heading is set by contacts, not inertia -> ~free


def knn_index(xy: torch.Tensor, k: int) -> torch.Tensor:
    n = xy.shape[0]
    k = min(k, n - 1)
    d = torch.cdist(xy, xy)
    d.fill_diagonal_(float("inf"))
    idx = d.topk(k, largest=False).indices            # [n,k]
    src = idx.reshape(-1)
    dst = torch.arange(n).repeat_interleave(k)
    return torch.stack([src, dst], dim=0)


def node_features(p, v, a, team, is_ball, cfg: PitchConfig) -> torch.Tensor:
    """p,v,a: [N,2] tensors (pos, vel, accel, yards). team:[N] (0/1/-1). is_ball:[N] bool."""
    N = p.shape[0]
    ball_i = int(torch.where(is_ball)[0][0]) if is_ball.any() else 0
    ball_xy = p[ball_i]
    to_ball = ball_xy[None, :] - p
    dist_ball = torch.linalg.vector_norm(to_ball, dim=1, keepdim=True)
    ball_dir = to_ball / (dist_ball + 1e-6)
    speed = torch.linalg.vector_norm(v, dim=1, keepdim=True)
    feats = torch.cat([
        (p[:, :1] / cfg.width_yards), (p[:, 1:2] / cfg.length_yards),
        v, speed, a,
        dist_ball / cfg.length_yards, ball_dir,
        p[:, 1:2] / cfg.length_yards, (cfg.length_yards - p[:, 1:2]) / cfg.length_yards,
        is_ball.float().view(N, 1),
        (team == 0).float().view(N, 1), (team == 1).float().view(N, 1),
    ], dim=1)
    return feats


def edge_features(p, v, team, edge_index) -> torch.Tensor:
    src, dst = edge_index[0], edge_index[1]
    rel = p[src] - p[dst]
    relv = v[src] - v[dst]
    same = (team[src] == team[dst]).float().view(-1, 1)
    dist = torch.linalg.vector_norm(rel, dim=1, keepdim=True)
    return torch.cat([rel, relv, same, dist / 50.0], dim=1)

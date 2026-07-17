"""Use the trained GNN to recreate play and anticipate movement.

`anticipate(t)`  -> predicted next position for every node at frame t.
`rollout(t0,H)`  -> autoregressively reconstruct the next H frames.
`sample_futures` -> draw K multimodal next-steps per node from the MDN head.

By default rollout follows the deterministic mean head for metric stability.
Pass mode="mode", "committed", or "sample" to use the MDN futures when the
visual should feel like a player choosing a branch instead of averaging them.
"""

from __future__ import annotations

import numpy as np
import torch

from ..config import PitchConfig
from .features import (node_features, edge_features, knn_index,
                       MAX_PLAYER_SPEED, MAX_BALL_SPEED,
                       MAX_PLAYER_ACCEL, MAX_BALL_ACCEL,
                       MAX_PLAYER_LAT_ACCEL, MAX_BALL_LAT_ACCEL)
from .model import HierarchicalTwoLayerGNN, TrajectoryGNN
from .dataset import build_arrays


def load_model(path="data/ml/model.pt", device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = PitchConfig(**ck["cfg"])
    model_type = ck.get("model_type", "single")
    # Old checkpoints predate the accel head -> default to the legacy velocity
    # head so they load and behave exactly as before.
    kw = dict(head_space=ck.get("head_space", "velocity"),
              integrate=ck.get("integrate", False),
              fps=ck.get("fps", 5.0))
    model = (HierarchicalTwoLayerGNN(**kw) if model_type == "two_layer"
             else TrajectoryGNN(**kw)).to(device)
    model.load_state_dict(ck["state_dict"]); model.eval()
    return model, cfg


def _state_tensors(p_now, p_prev, p_prev2, team, is_ball):
    p = torch.tensor(p_now, dtype=torch.float)
    v = torch.tensor(p_now - p_prev, dtype=torch.float)
    a = torch.tensor((p_now - p_prev) - (p_prev - p_prev2), dtype=torch.float)
    return p, v, a, torch.tensor(team), torch.tensor(is_ball)


def _predict(model, p, v, a, team, is_ball, cfg, device):
    ei = knn_index(p, 6).to(device)
    x = node_features(p, v, a, team, is_ball, cfg).to(device)
    ea = edge_features(p, v, team, ei).to(device)
    with torch.no_grad():
        mean, mdn, emb = model(x, ei, ea)
    return mean.cpu().numpy(), mdn, emb.cpu().numpy()


def _mdn_velocity(model, mdn, mode="mode", committed_modes=None, temperature=1.0):
    logit, mean, log_std = model.mdn_unpack(mdn)
    n = mean.shape[0]
    rows = torch.arange(n, device=mean.device)
    mode = mode.lower()

    if mode in ("mode", "modal", "committed"):
        if committed_modes is None:
            idx = torch.argmax(logit, dim=1)
        else:
            idx = committed_modes.to(device=mean.device, dtype=torch.long).clamp(0, mean.shape[1] - 1)
        return mean[rows, idx], idx

    if mode in ("sample", "stochastic"):
        weights = torch.softmax(logit / max(float(temperature), 1e-6), dim=1)
        idx = torch.multinomial(weights, 1).squeeze(1)
        sd = torch.exp(log_std[rows, idx])
        return mean[rows, idx] + sd * torch.randn_like(sd), idx

    raise ValueError(f"unknown MDN prediction mode: {mode}")


# Motion envelopes are defined once in features.py and shared with the
# in-architecture integrator so the numpy (inference) and torch (training)
# paths can never drift apart.


def _turn_clamp_np(v_prev, v_next, is_ball, dt):
    """Numpy mirror of model._turn_clamp: cap heading change by turning radius."""
    s_prev = np.linalg.norm(v_prev, axis=1, keepdims=True) / dt          # yd/s
    lat = np.where(is_ball, MAX_BALL_LAT_ACCEL, MAX_PLAYER_LAT_ACCEL)[:, None]
    phi_max = np.minimum(lat * dt / (s_prev + 1e-6), np.pi)              # rad/step
    ang_prev = np.arctan2(v_prev[:, 1], v_prev[:, 0])
    ang_next = np.arctan2(v_next[:, 1], v_next[:, 0])
    d = np.arctan2(np.sin(ang_next - ang_prev), np.cos(ang_next - ang_prev))[:, None]
    ang = (ang_prev[:, None] + np.clip(d, -phi_max, phi_max)).squeeze(1)
    mag = np.linalg.norm(v_next, axis=1, keepdims=True)
    rotated = np.stack([np.cos(ang), np.sin(ang)], axis=1) * mag
    moving = (s_prev > 0.5)
    return np.where(moving, rotated, v_next)


def _physics_clamp(dv, v_prev, is_ball, dt):
    """Clamp a proposed per-step displacement to plausible accel/turn/speed limits.

    Keeps ghosts moving with momentum (no teleporting, no super-human bursts, no
    instant reversals) instead of gliding toward the averaged mean. Works in
    per-step units; the limits are in yd/s and yd/s^2, converted via `dt`. This
    mirrors model.integrate_step for paths (sampled/legacy) the architecture's
    own integrator doesn't already cover.
    """
    dv = dv.astype(float).copy()
    max_acc = np.where(is_ball, MAX_BALL_ACCEL, MAX_PLAYER_ACCEL)   # yd/s^2
    max_speed = np.where(is_ball, MAX_BALL_SPEED, MAX_PLAYER_SPEED)  # yd/s

    # acceleration limit: bound the change in (per-step) velocity
    max_dstep = (max_acc * dt * dt)[:, None]
    delta = dv - v_prev
    dn = np.linalg.norm(delta, axis=1, keepdims=True)
    dv = v_prev + delta * np.minimum(1.0, max_dstep / (dn + 1e-9))

    # turn-rate limit: no instantaneous reversals at speed
    dv = _turn_clamp_np(v_prev, dv, is_ball, dt)

    # speed limit
    max_step = (max_speed * dt)[:, None]
    sp = np.linalg.norm(dv, axis=1, keepdims=True)
    dv = dv * np.minimum(1.0, max_step / (sp + 1e-9))
    return dv


def anticipate(model, pos, team, is_ball, cfg, t, device="cpu", mode="mean"):
    p, v, a, tm, ib = _state_tensors(pos[t], pos[t - 1], pos[t - 2], team, is_ball)
    dv, mdn, _ = _predict(model, p, v, a, tm, ib, cfg, device)
    if mode.lower() != "mean":
        dv, _ = _mdn_velocity(model, mdn, mode=mode)
        dv = dv.cpu().numpy()
    return pos[t] + dv


def rollout(model, pos, team, is_ball, cfg, t0, horizon, device="cpu",
            mode="mean", temperature=1.0, physics=False, bounds=False, fps=5.0):
    """Autoregressively reconstruct the next `horizon` frames.

    physics=True clamps each step to realistic speed/acceleration (momentum, no
    teleporting); bounds=True keeps nodes on the pitch and kills the velocity
    component that would push them through a touchline. Both default OFF so the
    eval/value paths use the raw mean for fair, comparable metrics; the ghost
    visualization turns them on.
    """
    is_ball = np.asarray(is_ball, dtype=bool)
    dt = 1.0 / float(fps)
    W, L = cfg.width_yards, cfg.length_yards
    p = pos[t0].copy(); v = (pos[t0] - pos[t0 - 1]).copy()
    a = v - (pos[t0 - 1] - pos[t0 - 2])
    traj = [p.copy()]
    committed_modes = None
    for _ in range(horizon):
        pt = torch.tensor(p, dtype=torch.float)
        vt = torch.tensor(v, dtype=torch.float)
        at = torch.tensor(a, dtype=torch.float)
        dv, mdn, _ = _predict(model, pt, vt, at, torch.tensor(team),
                              torch.tensor(is_ball), cfg, device)
        if mode.lower() == "committed":
            dv_t, committed_modes = _mdn_velocity(
                model, mdn, mode="committed", committed_modes=committed_modes)
            dv = dv_t.cpu().numpy()
        elif mode.lower() != "mean":
            dv_t, _ = _mdn_velocity(model, mdn, mode=mode, temperature=temperature)
            dv = dv_t.cpu().numpy()

        if physics:
            dv = _physics_clamp(dv, v, is_ball, dt)

        p_new = p + dv
        if bounds:
            clipped = np.clip(p_new, [0.0, 0.0], [W, L])
            hit = clipped != p_new
            dv = np.where(hit, 0.0, dv)      # stop pushing through the line
            p_new = clipped
        a = dv - v; v = dv; p = p_new
        traj.append(p.copy())
    return np.array(traj)


def sample_futures(model, pos, team, is_ball, cfg, t, k=5, device="cpu"):
    """Draw k multimodal next-step samples per node from the MDN head."""
    p, v, a, tm, ib = _state_tensors(pos[t], pos[t - 1], pos[t - 2], team, is_ball)
    _, mdn, _ = _predict(model, p, v, a, tm, ib, cfg, device)
    logit, mean, log_std = model.mdn_unpack(mdn)
    w = torch.softmax(logit, dim=1)                          # [N,K]
    comp = torch.multinomial(w, k, replacement=True)         # [N,k]
    out = np.zeros((k, mean.shape[0], 2))
    for s in range(k):
        idx = comp[:, s]
        m = mean[torch.arange(mean.shape[0]), idx]
        sd = torch.exp(log_std[torch.arange(mean.shape[0]), idx])
        draw = (m + sd * torch.randn_like(sd)).detach().cpu().numpy()
        out[s] = pos[t] + draw
    return out                                                # [k, N, 2]

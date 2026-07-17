"""Attention GNNs that anticipate per-node next-step movement.

GATv2 layers with edge features let each player *attend* to the players and ball
that matter (and know teammate vs opponent via the `same_team` edge feature).
The penultimate hidden vector is the per-node embedding ("the numbers").

Two prediction heads:
  - `mean`: deterministic (vx, vy)  -> used for rollout / recreate / best-move.
  - `mdn` : K-component Gaussian mixture over (vx, vy) -> honest multimodal
            futures (a player can cut left OR right). Trained with NLL.

`TrajectoryGNN` is the original single coupled graph. `HierarchicalTwoLayerGNN`
keeps the same public API while splitting the computation into a player-bottom
layer and a ball-top layer:
  - players exchange messages with players only;
  - the ball attends over pooled and nearest player embeddings.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv

from .features import (NODE_DIM, EDGE_DIM,
                       MAX_PLAYER_SPEED, MAX_BALL_SPEED,
                       MAX_PLAYER_ACCEL, MAX_BALL_ACCEL,
                       MAX_PLAYER_LAT_ACCEL, MAX_BALL_LAT_ACCEL)

IS_BALL_IDX = 12
HOME_IDX = 13
AWAY_IDX = 14

# Node feature layout (see features.node_features): vx,vy live at columns 2:4
# in per-step (yards/frame) units — the integrator reads the incoming velocity
# straight from the node features, no extra plumbing.
VEL_SLICE = slice(2, 4)


def _per_node(is_ball, player_val, ball_val, device, dtype):
    """[N,1] tensor picking the player or ball constant per node."""
    return torch.where(is_ball.view(-1, 1),
                       torch.as_tensor(ball_val, device=device, dtype=dtype),
                       torch.as_tensor(player_val, device=device, dtype=dtype))


def _turn_clamp(v_prev, v_next, is_ball, dt):
    """Cap the per-step heading change to a speed-dependent turning radius.

    A body moving fast can't whip around — its lateral acceleration is bounded,
    so the max heading change this step is ~ lat_accel * dt / speed. Standing
    still (speed ~ 0) it may pivot freely. Differentiable; preserves |v_next|.
    """
    dev, dt_t = v_prev.device, v_prev.dtype
    s_prev = v_prev.norm(dim=-1, keepdim=True) / dt                # yd/s
    lat = _per_node(is_ball, MAX_PLAYER_LAT_ACCEL, MAX_BALL_LAT_ACCEL, dev, dt_t)
    phi_max = (lat * dt / (s_prev + 1e-6)).clamp(max=math.pi)      # rad/step
    ang_prev = torch.atan2(v_prev[:, 1], v_prev[:, 0])
    ang_next = torch.atan2(v_next[:, 1], v_next[:, 0])
    d = (ang_next - ang_prev).unsqueeze(-1)
    d = torch.atan2(torch.sin(d), torch.cos(d))                    # wrap to [-pi,pi]
    ang = (ang_prev.unsqueeze(-1) + d.clamp(-phi_max, phi_max)).squeeze(-1)
    mag = v_next.norm(dim=-1, keepdim=True)
    rotated = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1) * mag
    # only meaningful where there is a prior heading to turn from
    moving = (s_prev > 0.5).to(v_prev.dtype)
    return moving * rotated + (1 - moving) * v_next


def integrate_step(v_prev, accel, is_ball, fps, turn_clamp=True):
    """Semi-implicit Euler with biomechanical limits, in per-step velocity units.

    Predicting *acceleration* and adding it to the incoming velocity bakes
    momentum into the architecture: the default behaviour is "keep going"
    (constant velocity) and the network only has to learn the deviation. The
    clamps then forbid teleporting, super-human bursts, and instantaneous
    reversals — the things that make generated motion read as fake.
    """
    dev, dtype = v_prev.device, v_prev.dtype
    dt = 1.0 / float(fps)
    v_next = v_prev + accel

    # acceleration limit: bound the change in per-step velocity to a_max * dt^2
    max_acc = _per_node(is_ball, MAX_PLAYER_ACCEL, MAX_BALL_ACCEL, dev, dtype)
    max_dstep = max_acc * dt * dt
    delta = v_next - v_prev
    dn = delta.norm(dim=-1, keepdim=True)
    v_next = v_prev + delta * torch.clamp(max_dstep / (dn + 1e-9), max=1.0)

    if turn_clamp:
        v_next = _turn_clamp(v_prev, v_next, is_ball, dt)

    # speed limit: |v_next| <= s_max * dt
    max_speed = _per_node(is_ball, MAX_PLAYER_SPEED, MAX_BALL_SPEED, dev, dtype)
    max_step = max_speed * dt
    sp = v_next.norm(dim=-1, keepdim=True)
    return v_next * torch.clamp(max_step / (sp + 1e-9), max=1.0)


def _shift_mdn_means(raw, v_prev, n_modes):
    """Re-centre every MDN component from accel space to velocity space (+v_prev).

    The head emits a mixture over *accelerations*; shifting each component mean by
    the incoming velocity turns it into a mixture over next-step velocities, so
    everything downstream (NLL target, sampling) stays in velocity space and is
    unchanged. Each mode is still a residual-to-constant-velocity correction.
    """
    N = raw.shape[0]
    r = raw.view(N, n_modes, 5).clone()
    r[..., 1:3] = r[..., 1:3] + v_prev.unsqueeze(1)
    return r.view(N, n_modes * 5)


def _apply_accel_head(mean, mdn, x, n_modes, fps, integrate):
    """Turn raw accel-space head outputs into integrated velocity-space outputs."""
    v_prev = x[:, VEL_SLICE]
    is_ball = x[:, IS_BALL_IDX] > 0.5
    mean_v = integrate_step(v_prev, mean, is_ball, fps) if integrate else v_prev + mean
    return mean_v, _shift_mdn_means(mdn, v_prev, n_modes)


def turn_penalty(v_prev, v_next, is_ball, fps):
    """Soft penalty for predicted heading changes beyond the turning budget.

    Shapes the *pre-clamp* head so it learns smooth turns instead of leaning on
    the hard clamp; mirrors `_turn_clamp`'s budget. Players only (the ball is
    free to deflect). Returns a scalar.
    """
    dt = 1.0 / float(fps)
    s_prev = v_prev.norm(dim=-1, keepdim=True) / dt
    phi_max = (MAX_PLAYER_LAT_ACCEL * dt / (s_prev + 1e-6)).clamp(max=math.pi)
    ang_prev = torch.atan2(v_prev[:, 1], v_prev[:, 0])
    ang_next = torch.atan2(v_next[:, 1], v_next[:, 0])
    d = (ang_next - ang_prev).unsqueeze(-1)
    d = torch.atan2(torch.sin(d), torch.cos(d)).abs()
    over = torch.relu(d - phi_max)
    moving = ((s_prev > 0.5) & (~is_ball.view(-1, 1))).to(v_prev.dtype)
    denom = moving.sum().clamp(min=1.0)
    return ((over ** 2) * moving).sum() / denom


def _mdn_unpack(raw, n_modes):
    N = raw.shape[0]
    raw = raw.view(N, n_modes, 5)
    logit = raw[..., 0]
    mean = raw[..., 1:3]
    log_std = raw[..., 3:5].clamp(-4, 2)
    return logit, mean, log_std


def _mdn_nll(raw, target, n_modes):
    logit, mean, log_std = _mdn_unpack(raw, n_modes)
    logw = torch.log_softmax(logit, dim=1)                 # [N,K]
    var = torch.exp(2 * log_std)
    diff = target.unsqueeze(1) - mean                      # [N,K,2]
    log_prob = -0.5 * (diff ** 2 / var + 2 * log_std + math.log(2 * math.pi))
    log_prob = log_prob.sum(-1) + logw                     # [N,K]
    return -torch.logsumexp(log_prob, dim=1).mean()


class TrajectoryGNN(nn.Module):
    def __init__(self, in_dim=NODE_DIM, edge_dim=EDGE_DIM, hidden=64,
                 layers=3, heads=4, n_modes=3, head_space="accel",
                 integrate=True, fps=5.0):
        super().__init__()
        self.n_modes = n_modes
        # head_space="accel": heads emit acceleration, integrated onto the
        # incoming velocity (momentum-aware). "velocity": legacy direct head,
        # kept so old checkpoints load and behave identically.
        self.head_space = head_space
        self.integrate = integrate
        self.fps = fps
        self.convs = nn.ModuleList()
        self.convs.append(GATv2Conv(in_dim, hidden, heads=heads, edge_dim=edge_dim,
                                    concat=False))
        for _ in range(layers - 1):
            self.convs.append(GATv2Conv(hidden, hidden, heads=heads,
                                        edge_dim=edge_dim, concat=False))
        self.mean_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                       nn.Linear(hidden, 2))
        # mdn: per mode -> [logit(1), mean(2), log_std(2)]
        self.mdn_head = nn.Linear(hidden, n_modes * 5)

    def embed(self, x, edge_index, edge_attr):
        h = x
        for conv in self.convs:
            h = torch.relu(conv(h, edge_index, edge_attr))
        return h

    def forward(self, x, edge_index, edge_attr, batch=None):
        h = self.embed(x, edge_index, edge_attr)
        mean, mdn = self.mean_head(h), self.mdn_head(h)
        if self.head_space == "accel":
            mean, mdn = _apply_accel_head(mean, mdn, x, self.n_modes,
                                          self.fps, self.integrate)
        return mean, mdn, h

    def predict_mean(self, x, edge_index, edge_attr, batch=None):
        return self.forward(x, edge_index, edge_attr, batch=batch)[0]

    # --- MDN helpers ----------------------------------------------------------
    def mdn_unpack(self, raw):
        return _mdn_unpack(raw, self.n_modes)

    def mdn_nll(self, raw, target):
        return _mdn_nll(raw, target, self.n_modes)


class HierarchicalTwoLayerGNN(nn.Module):
    """Player-bottom / ball-top trajectory model with the TrajectoryGNN API."""

    def __init__(self, in_dim=NODE_DIM, edge_dim=EDGE_DIM, hidden=64,
                 layers=3, heads=4, n_modes=3, player_k=6, ball_k=6,
                 head_space="accel", integrate=True, fps=5.0):
        super().__init__()
        self.n_modes = n_modes
        self.hidden = hidden
        self.player_k = player_k
        self.ball_k = ball_k
        self.head_space = head_space
        self.integrate = integrate
        self.fps = fps

        self.player_convs = nn.ModuleList()
        self.player_convs.append(GATv2Conv(in_dim, hidden, heads=heads,
                                           edge_dim=edge_dim, concat=False))
        for _ in range(layers - 1):
            self.player_convs.append(GATv2Conv(hidden, hidden, heads=heads,
                                               edge_dim=edge_dim, concat=False))
        self.player_mean_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                              nn.Linear(hidden, 2))
        self.player_mdn_head = nn.Linear(hidden, n_modes * 5)

        self.ball_state = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                        nn.Linear(hidden, hidden), nn.ReLU())
        self.ball_key = nn.Linear(hidden, hidden, bias=False)
        self.ball_fuse = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.ReLU(),
                                       nn.Linear(hidden, hidden), nn.ReLU())
        self.ball_mean_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                            nn.Linear(hidden, 2))
        self.ball_mdn_head = nn.Linear(hidden, n_modes * 5)

    def _batch_vector(self, x, batch):
        if batch is None:
            return torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        return batch.to(device=x.device, dtype=torch.long)

    def _edge_attr_from_x(self, x, edge_index):
        if edge_index.numel() == 0:
            return x.new_zeros((0, EDGE_DIM))
        src, dst = edge_index[0], edge_index[1]
        rel = x[src, :2] - x[dst, :2]
        relv = x[src, 2:4] - x[dst, 2:4]
        same = (((x[src, HOME_IDX] > 0.5) & (x[dst, HOME_IDX] > 0.5)) |
                ((x[src, AWAY_IDX] > 0.5) & (x[dst, AWAY_IDX] > 0.5)))
        same = same.float().view(-1, 1)
        dist = torch.linalg.vector_norm(rel, dim=1, keepdim=True)
        return torch.cat([rel, relv, same, dist], dim=1)

    def _player_graph(self, x, player_mask, batch):
        device = x.device
        player_nodes = torch.where(player_mask)[0]
        if player_nodes.numel() == 0:
            return player_nodes, torch.empty((2, 0), dtype=torch.long, device=device), x.new_zeros((0, EDGE_DIM))

        local_of_global = torch.empty(x.size(0), dtype=torch.long, device=device)
        local_of_global[player_nodes] = torch.arange(player_nodes.numel(), device=device)
        edge_chunks, attr_chunks = [], []
        for g in torch.unique(batch[player_nodes]):
            idx = torch.where(player_mask & (batch == g))[0]
            n = idx.numel()
            if n < 2:
                continue
            k = min(self.player_k, n - 1)
            d = torch.cdist(x[idx, :2], x[idx, :2])
            d.fill_diagonal_(float("inf"))
            nbr = d.topk(k, largest=False).indices
            dst_l = torch.arange(n, device=device).repeat_interleave(k)
            src_l = nbr.reshape(-1)
            src_g = idx[src_l]
            dst_g = idx[dst_l]
            edge_g = torch.stack([src_g, dst_g], dim=0)
            edge_l = torch.stack([local_of_global[src_g], local_of_global[dst_g]], dim=0)
            edge_chunks.append(edge_l)
            attr_chunks.append(self._edge_attr_from_x(x, edge_g))
        if not edge_chunks:
            return player_nodes, torch.empty((2, 0), dtype=torch.long, device=device), x.new_zeros((0, EDGE_DIM))
        return player_nodes, torch.cat(edge_chunks, dim=1), torch.cat(attr_chunks, dim=0)

    def _encode_players(self, x, player_mask, batch):
        player_nodes, edge_index, edge_attr = self._player_graph(x, player_mask, batch)
        h_full = x.new_zeros((x.size(0), self.hidden))
        if player_nodes.numel() == 0:
            return h_full, player_nodes, h_full.new_zeros((0, self.hidden))

        h = x[player_nodes]
        for conv in self.player_convs:
            h = torch.relu(conv(h, edge_index, edge_attr))
        h_full[player_nodes] = h
        return h_full, player_nodes, h

    def _encode_balls(self, x, h_full, player_mask, ball_mask, batch):
        ball_nodes = torch.where(ball_mask)[0]
        if ball_nodes.numel() == 0:
            return ball_nodes, h_full.new_zeros((0, self.hidden))

        q_all = self.ball_state(x[ball_nodes])
        ball_embs = []
        for i, node in enumerate(ball_nodes):
            pidx = torch.where(player_mask & (batch == batch[node]))[0]
            q = q_all[i]
            if pidx.numel() == 0:
                context = torch.zeros_like(q)
                pooled = torch.zeros_like(q)
            else:
                hp = h_full[pidx]
                pooled = hp.mean(dim=0)
                k = min(self.ball_k, pidx.numel())
                dist = torch.linalg.vector_norm(x[pidx, :2] - x[node, :2], dim=1)
                near = dist.topk(k, largest=False).indices
                hn = hp[near]
                score = (self.ball_key(hn) * q.view(1, -1)).sum(dim=1) / math.sqrt(self.hidden)
                w = torch.softmax(score, dim=0).view(-1, 1)
                context = (w * hn).sum(dim=0)
            ball_embs.append(self.ball_fuse(torch.cat([q, context, pooled], dim=0)))
        return ball_nodes, torch.stack(ball_embs, dim=0)

    def embed(self, x, edge_index, edge_attr, batch=None):
        batch = self._batch_vector(x, batch)
        ball_mask = x[:, IS_BALL_IDX] > 0.5
        player_mask = ~ball_mask
        h_full, _, _ = self._encode_players(x, player_mask, batch)
        ball_nodes, ball_h = self._encode_balls(x, h_full, player_mask, ball_mask, batch)
        if ball_nodes.numel():
            h_full[ball_nodes] = ball_h
        return h_full

    def forward(self, x, edge_index, edge_attr, batch=None):
        batch = self._batch_vector(x, batch)
        ball_mask = x[:, IS_BALL_IDX] > 0.5
        player_mask = ~ball_mask
        h, player_nodes, player_h = self._encode_players(x, player_mask, batch)
        ball_nodes, ball_h = self._encode_balls(x, h, player_mask, ball_mask, batch)
        if ball_nodes.numel():
            h[ball_nodes] = ball_h

        mean = x.new_zeros((x.size(0), 2))
        mdn = x.new_zeros((x.size(0), self.n_modes * 5))
        if player_nodes.numel():
            mean[player_nodes] = self.player_mean_head(player_h)
            mdn[player_nodes] = self.player_mdn_head(player_h)
        if ball_nodes.numel():
            mean[ball_nodes] = self.ball_mean_head(ball_h)
            mdn[ball_nodes] = self.ball_mdn_head(ball_h)
        if self.head_space == "accel":
            mean, mdn = _apply_accel_head(mean, mdn, x, self.n_modes,
                                          self.fps, self.integrate)
        return mean, mdn, h

    def predict_mean(self, x, edge_index, edge_attr, batch=None):
        mean, _, _ = self.forward(x, edge_index, edge_attr, batch=batch)
        return mean

    def mdn_unpack(self, raw):
        return _mdn_unpack(raw, self.n_modes)

    def mdn_nll(self, raw, target):
        return _mdn_nll(raw, target, self.n_modes)

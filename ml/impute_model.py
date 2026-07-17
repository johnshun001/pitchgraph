"""Recurrent graph imputer: place the players the broadcast camera hid.

Task (vs. the forecasting TrajectoryGNN): given who is *visible right now*, infer
where *everyone* is right now — including off-screen players. We run a causal
predict-correct loop over a window of frames, exactly like deployment:

  predict : a GATv2 message-passing step (+ optional per-node GRU memory) moves
            every node from its last believed position; visible neighbours act as
            truth anchors, so a hidden player is pulled into formation.
  correct : nodes the camera shows this frame are snapped to their observation;
            hidden nodes keep the prediction. Loss is measured on hidden nodes.

Why a GNN + GRU: off-ball position is constrained by teammates, the offside line
and the ball, which message passing reads off the visible anchors (the spatial
prior). But a player can stay hidden for many seconds (in our broadcast sim, 82%
of hidden-frames are 4s+), and freeze/linear baselines blow up there — so a
per-node recurrent state carries belief through the gap (the temporal prior).

Physics (`integrate_step`, shared with the forecaster) caps speed/accel/turn so a
ghost never teleports. Players-only here (SoccerTrack has no ball); is_ball is
carried in the schema so Metrica ball-coupling can slot in later.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv

from .features import knn_index
from .model import integrate_step

# Node feature layout (yards normalised by pitch where noted; vel in yd/frame):
#   0 x/W  1 y/L  2 vx  3 vy  4 is_visible  5 age_norm
#   6 lastseen_x/W  7 lastseen_y/L  8 is_home  9 is_away  10 is_ball
IMP_NODE_DIM = 11
IMP_EDGE_DIM = 6
AGE_CAP_FRAMES = 50.0          # frames_since_seen saturates here for the feature


def imp_node_features(p, v, vis, age, last_seen, team, is_ball, W, L):
    """Assemble [N, IMP_NODE_DIM] from current belief + occlusion state."""
    N = p.shape[0]
    return torch.cat([
        p[:, :1] / W, p[:, 1:2] / L,
        v,
        vis.view(N, 1).float(),
        (age.view(N, 1) / AGE_CAP_FRAMES).clamp(max=1.0),
        last_seen[:, :1] / W, last_seen[:, 1:2] / L,
        (team == 0).view(N, 1).float(), (team == 1).view(N, 1).float(),
        is_ball.view(N, 1).float(),
    ], dim=1)


def imp_edge_features(p, v, team, edge_index):
    src, dst = edge_index[0], edge_index[1]
    rel = p[src] - p[dst]
    relv = v[src] - v[dst]
    same = (team[src] == team[dst]).float().view(-1, 1)
    dist = torch.linalg.vector_norm(rel, dim=1, keepdim=True)
    return torch.cat([rel, relv, same, dist / 50.0], dim=1)


class RecurrentGraphImputer(nn.Module):
    """GATv2 encoder + optional per-node GRU + physics-integrated position head.

    forward() runs the whole window and returns per-frame believed positions and
    the imputation loss on hidden nodes. Built to mirror deployment: it only ever
    feeds itself observations for visible nodes and its own belief for hidden
    ones, so there's no train/test distribution gap on the hidden set.
    """

    def __init__(self, in_dim=IMP_NODE_DIM, edge_dim=IMP_EDGE_DIM, hidden=64,
                 layers=2, heads=4, k=8, fps=10.0, use_memory=True, damp=0.9):
        super().__init__()
        self.hidden = hidden
        self.k = k
        self.fps = fps
        self.use_memory = use_memory
        # Friction on a hidden node's carried velocity: absent active GNN drive a
        # ghost coasts to a stop near its last-seen spot (~freeze) instead of
        # extrapolating off the pitch. Bounds long-occlusion drift structurally,
        # so the model's job is to *improve* on freeze, never to avoid blowing up.
        self.damp = damp
        self.convs = nn.ModuleList()
        self.convs.append(GATv2Conv(in_dim, hidden, heads=heads,
                                    edge_dim=edge_dim, concat=False))
        for _ in range(layers - 1):
            self.convs.append(GATv2Conv(hidden, hidden, heads=heads,
                                        edge_dim=edge_dim, concat=False))
        if use_memory:
            self.gru = nn.GRUCell(hidden, hidden)
        # head emits acceleration (yd/frame^2-ish step), integrated onto velocity
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 2))

    def _encode(self, x, edge_index, edge_attr):
        h = x
        for conv in self.convs:
            h = torch.relu(conv(h, edge_index, edge_attr))
        return h

    def forward(self, truth, vis, team, is_ball, W, L):
        """truth[T,N,2] (yards), vis[T,N] bool. Returns (belief[T,N,2], loss, n).

        Frame 0 is a full-pitch fix (all nodes observed); occlusion applies from
        frame 1 on. Loss = mean squared position error over hidden player-frames.
        """
        device = truth.device
        T, N, _ = truth.shape
        dt = 1.0 / self.fps
        false_ball = is_ball.bool()

        p = truth[0].clone()                       # belief position
        v = torch.zeros(N, 2, device=device)       # belief velocity (yd/frame)
        last_seen = truth[0].clone()
        age = torch.zeros(N, device=device)
        h = torch.zeros(N, self.hidden, device=device)

        belief = [p]
        sq_err, n_hidden = truth.new_zeros(()), 0

        for t in range(1, T):
            vis_t = vis[t]
            # --- predict from (t-1) belief -----------------------------------
            ei = knn_index(p.detach(), self.k).to(device)
            x = imp_node_features(p, v, vis_t, age, last_seen, team, false_ball, W, L)
            ea = imp_edge_features(p, v, team, ei)
            e = self._encode(x, ei, ea)
            if self.use_memory:
                h = self.gru(e, h)
                feat = h
            else:
                feat = e
            accel = self.head(feat)
            # damp carried momentum for currently-hidden nodes before integrating
            v_base = v * torch.where(vis_t.view(N, 1), 1.0, self.damp)
            v_pred = integrate_step(v_base, accel, false_ball, self.fps)
            p_pred = p + v_pred

            # --- correct: snap visible nodes to their observation ------------
            seen = vis_t.view(N, 1)
            p_new = torch.where(seen, truth[t], p_pred)
            v_new = torch.where(seen, (truth[t] - p) , v_pred)  # obs velocity for seen

            # --- supervise hidden nodes (exclude ball; players only here) -----
            hidden_mask = (~vis_t) & (~false_ball)
            if hidden_mask.any():
                d = (p_pred[hidden_mask] - truth[t][hidden_mask])
                sq_err = sq_err + (d ** 2).sum()
                n_hidden += int(hidden_mask.sum())

            # --- roll occlusion state ----------------------------------------
            last_seen = torch.where(seen, truth[t], last_seen)
            age = torch.where(vis_t, torch.zeros_like(age), age + 1.0)
            p, v = p_new, v_new
            belief.append(p)

        loss = sq_err / max(n_hidden, 1)
        return torch.stack(belief, 0), loss, n_hidden

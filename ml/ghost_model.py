"""Causal recurrent graph state-space model for 22 players plus the ball."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

NODE_DIM = 21
EDGE_DIM = 7


@dataclass
class GhostRollout:
    positions: torch.Tensor
    velocities: torch.Tensor
    log_std: torch.Tensor
    observed: torch.Tensor
    active: torch.Tensor
    losses: dict[str, torch.Tensor]


def fully_connected_edges(nodes: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(nodes, device=device)
    src = idx.repeat_interleave(nodes)
    dst = idx.repeat(nodes)
    keep = src != dst
    return torch.stack([src[keep], dst[keep]], dim=0)


class CausalGhostModel(nn.Module):
    """Graph encoder + per-entity GRU + derivative-hybrid state update.

    The model never receives hidden ground truth.  Hidden truth is accepted by
    ``forward`` only after the causal rollout has completed, solely to compute
    training losses.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        heads: int = 4,
        layers: int = 2,
        fps: float = 10.0,
        pitch_width_yd: float = 74.37,
        pitch_length_yd: float = 114.83,
        hidden_damping: float = 0.94,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fps = float(fps)
        self.pitch_width_yd = float(pitch_width_yd)
        self.pitch_length_yd = float(pitch_length_yd)
        self.hidden_damping = float(hidden_damping)
        self.slot_embedding = nn.Embedding(23, 16)
        self.prior_logits = nn.Parameter(torch.zeros(23, 2))
        self.input_projection = nn.Linear(NODE_DIM + 16, hidden_dim)
        self.convs = nn.ModuleList(
            [
                GATv2Conv(
                    hidden_dim,
                    hidden_dim,
                    heads=heads,
                    concat=False,
                    edge_dim=EDGE_DIM,
                    add_self_loops=False,
                )
                for _ in range(layers)
            ]
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        # direct xy, velocity, acceleration, 3 hybrid gates, diagonal log std
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 11),
        )
        self._initialize_priors()

    def _initialize_priors(self) -> None:
        # Formation-shaped initialization only; it is trainable and contains no
        # per-window truth. Slots are ordered GK then back-to-front at ingest.
        width_fracs = torch.tensor([.50, .14, .38, .62, .86, .20, .42, .66, .82, .38, .64])
        home_len = torch.tensor([.05, .20, .22, .22, .20, .42, .44, .44, .42, .66, .68])
        away_len = 1.0 - home_len
        player = torch.stack(
            [
                torch.cat([width_fracs, width_fracs]),
                torch.cat([home_len, away_len]),
            ],
            dim=1,
        ).clamp(.01, .99)
        ball = torch.tensor([[.5, .5]])
        prior = torch.cat([player, ball], dim=0)
        with torch.no_grad():
            self.prior_logits.copy_(torch.logit(prior))

    def initial_positions(self) -> torch.Tensor:
        scale = self.prior_logits.new_tensor([self.pitch_width_yd, self.pitch_length_yd])
        return torch.sigmoid(self.prior_logits) * scale

    def _node_features(
        self,
        p: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        observed: torch.Tensor,
        age: torch.Tensor,
        last_observed: torch.Tensor,
        active: torch.Tensor,
        team: torch.Tensor,
        role: torch.Tensor,
        ball_confidence: torch.Tensor,
        camera: torch.Tensor,
    ) -> torch.Tensor:
        N = p.shape[0]
        scale = p.new_tensor([self.pitch_width_yd, self.pitch_length_yd])
        team_oh = F.one_hot(team.long().clamp(0, 2), 3).float()
        role_oh = F.one_hot(role.long().clamp(0, 2), 3).float()
        camera_nodes = camera.view(1, 3).expand(N, -1)
        return torch.cat(
            [
                p / scale,
                v / 15.0,
                a / 20.0,
                observed[:, None].float(),
                (age[:, None] / (self.fps * 20.0)).clamp(0, 1),
                last_observed / scale,
                team_oh,
                role_oh,
                active[:, None].float(),
                ball_confidence[:, None],
                camera_nodes,
            ],
            dim=1,
        )

    def _edge_features(
        self,
        p: torch.Tensor,
        v: torch.Tensor,
        team: torch.Tensor,
        observed: torch.Tensor,
        edges: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edges
        scale = p.new_tensor([self.pitch_width_yd, self.pitch_length_yd])
        return torch.cat(
            [
                (p[src] - p[dst]) / scale,
                (v[src] - v[dst]) / 15.0,
                (team[src] == team[dst])[:, None].float(),
                observed[src, None].float(),
                observed[dst, None].float(),
            ],
            dim=1,
        )

    def predict(
        self,
        p: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        hidden: torch.Tensor,
        observed: torch.Tensor,
        age: torch.Tensor,
        last_observed: torch.Tensor,
        active: torch.Tensor,
        team: torch.Tensor,
        role: torch.Tensor,
        ball_confidence: torch.Tensor,
        camera: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        N = p.shape[0]
        edges = fully_connected_edges(N, p.device)
        node = self._node_features(
            p, v, a, observed, age, last_observed, active,
            team, role, ball_confidence, camera,
        )
        slots = self.slot_embedding(torch.arange(N, device=p.device))
        encoded = F.silu(self.input_projection(torch.cat([node, slots], dim=1)))
        edge_attr = self._edge_features(p, v, team, observed, edges)
        for conv in self.convs:
            encoded = F.silu(conv(encoded, edges, edge_attr) + encoded)
        hidden_new = self.gru(encoded, hidden)
        raw = self.head(hidden_new)
        scale = p.new_tensor([self.pitch_width_yd, self.pitch_length_yd])
        max_speed = torch.where(role == 2, p.new_tensor(38.0), p.new_tensor(13.0))[:, None]
        max_accel = torch.where(role == 2, p.new_tensor(35.0), p.new_tensor(12.0))[:, None]
        direct_target = torch.sigmoid(raw[:, 0:2]) * scale
        direct_delta = direct_target - p
        direct_distance = torch.linalg.vector_norm(direct_delta, dim=1, keepdim=True)
        direct = p + direct_delta * torch.minimum(
            torch.ones_like(direct_distance), max_speed * dt / (direct_distance + 1e-6)
        )
        velocity_candidate = torch.tanh(raw[:, 2:4]) * max_speed
        acceleration_candidate = torch.tanh(raw[:, 4:6]) * max_accel
        candidates = torch.stack(
            [
                direct,
                p + velocity_candidate * dt,
                p + v * dt + 0.5 * acceleration_candidate * dt * dt,
            ],
            dim=1,
        )
        gates = torch.softmax(raw[:, 6:9], dim=1)
        predicted = (candidates * gates[:, :, None]).sum(dim=1)
        predicted_unclamped = predicted
        predicted = torch.stack(
            [
                predicted[:, 0].clamp(0, self.pitch_width_yd),
                predicted[:, 1].clamp(0, self.pitch_length_yd),
            ],
            dim=1,
        )
        log_std = raw[:, 9:11].clamp(-2.3, 3.5)
        return predicted, log_std, hidden_new, gates, predicted_unclamped

    def rollout(
        self,
        observations: torch.Tensor,
        visible: torch.Tensor,
        active: torch.Tensor,
        team: torch.Tensor,
        role: torch.Tensor,
        ball_confidence: torch.Tensor,
        camera: torch.Tensor,
    ) -> GhostRollout:
        """Causal rollout using only the supplied, visibility-masked observations."""
        T, N, _ = observations.shape
        dt = 1.0 / self.fps
        p = self.initial_positions().to(observations.device)
        v = torch.zeros_like(p)
        hidden = torch.zeros(N, self.hidden_dim, device=observations.device)
        last_observed = p.clone()
        age = torch.full((N,), self.fps * 20.0, device=observations.device)
        positions, velocities, stds = [], [], []
        boundary_penalties = []

        for t in range(T):
            obs_t = visible[t] & active[t] & torch.isfinite(observations[t]).all(dim=1)
            context_p = torch.where(obs_t[:, None], observations[t], p)
            observed_v = (context_p - p) / dt
            context_v = torch.where(obs_t[:, None], observed_v, v * self.hidden_damping)
            context_a = (context_v - v) / dt
            context_last = torch.where(obs_t[:, None], observations[t], last_observed)
            predicted, log_std, hidden, _, raw_position = self.predict(
                context_p, context_v, context_a, hidden, obs_t, age, context_last, active[t],
                team, role[t], ball_confidence[t], camera[t], dt,
            )
            corrected = torch.where(obs_t[:, None], observations[t], predicted)
            new_v = (corrected - p) / dt
            max_speed = torch.where(role[t] == 2, p.new_tensor(38.0), p.new_tensor(13.0))[:, None]
            speed = torch.linalg.vector_norm(new_v, dim=1, keepdim=True)
            new_v = new_v * torch.minimum(torch.ones_like(speed), max_speed / (speed + 1e-6))
            last_observed = context_last
            age = torch.where(obs_t, torch.zeros_like(age), age + 1.0)
            boundary_penalties.append(
                F.relu(-raw_position[:, 0]).mean()
                + F.relu(raw_position[:, 0] - self.pitch_width_yd).mean()
                + F.relu(-raw_position[:, 1]).mean()
                + F.relu(raw_position[:, 1] - self.pitch_length_yd).mean()
            )
            p, v = corrected, new_v
            positions.append(p)
            velocities.append(v)
            stds.append(log_std)

        zero = observations.new_zeros(())
        return GhostRollout(
            positions=torch.stack(positions),
            velocities=torch.stack(velocities),
            log_std=torch.stack(stds),
            observed=visible,
            active=active,
            losses={"boundary": torch.stack(boundary_penalties).mean() if boundary_penalties else zero},
        )

    def forward(
        self,
        observations: torch.Tensor,
        visible: torch.Tensor,
        active: torch.Tensor,
        team: torch.Tensor,
        role: torch.Tensor,
        ball_confidence: torch.Tensor,
        camera: torch.Tensor,
        truth: torch.Tensor | None = None,
        truth_weight: torch.Tensor | None = None,
    ) -> GhostRollout:
        result = self.rollout(observations, visible, active, team, role, ball_confidence, camera)
        if truth is None:
            return result
        valid = active & torch.isfinite(truth).all(dim=2)
        hidden = valid & ~visible
        if truth_weight is None:
            weight = torch.ones_like(hidden, dtype=truth.dtype)
        else:
            weight = truth_weight.float()
        weight = weight * hidden.float()
        variance = torch.exp(2 * result.log_std)
        sq = (result.positions - torch.nan_to_num(truth)) ** 2
        nll_per = 0.5 * (sq / variance + 2 * result.log_std).sum(dim=2)
        denom = weight.sum().clamp_min(1.0)
        nll = (nll_per * weight).sum() / denom

        pair = valid[1:] & valid[:-1]
        truth_v = (torch.nan_to_num(truth[1:]) - torch.nan_to_num(truth[:-1])) * self.fps
        velocity_error = ((result.velocities[1:] - truth_v) ** 2).sum(dim=2)
        derivative = (velocity_error * pair.float()).sum() / pair.float().sum().clamp_min(1.0)
        acceleration = (result.velocities[1:] - result.velocities[:-1]) * self.fps
        smoothness = (acceleration.square().sum(dim=2) * active[1:].float()).sum()
        smoothness = smoothness / active[1:].float().sum().clamp_min(1.0)
        result.losses.update(
            {
                "nll": nll,
                "derivative": derivative,
                "smoothness": smoothness,
                "total": nll + 0.01 * derivative + 0.0005 * smoothness
                + 0.02 * result.losses["boundary"],
            }
        )
        return result

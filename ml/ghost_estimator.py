"""Stateful public API for causal ghost-player and ball estimation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .ghost_data import CameraState
from .ghost_model import CausalGhostModel
from .slot_association import PlayerObservation, StableSlotAssociator


@dataclass(frozen=True)
class BallObservation:
    x: float
    y: float
    confidence: float = 1.0
    source: str = "observed"


@dataclass(frozen=True)
class PlayerEstimate:
    slot_id: str
    player_id: str | None
    team: str
    x: float
    y: float
    vx: float
    vy: float
    covariance: tuple[tuple[float, float], tuple[float, float]]
    source: str
    missing_for_s: float
    position_confidence: float
    identity_confidence: float


@dataclass(frozen=True)
class BallEstimate:
    x: float
    y: float
    vx: float
    vy: float
    covariance: tuple[tuple[float, float], tuple[float, float]]
    source: str
    confidence: float


@dataclass(frozen=True)
class FrameEstimate:
    players: tuple[PlayerEstimate, ...]
    ball: BallEstimate
    model_version: str

    def to_dict(self) -> dict:
        return asdict(self)


class GhostStateEstimator:
    """Online predict/correct estimator with stable player-slot association."""

    def __init__(
        self,
        model: CausalGhostModel,
        device: str = "cpu",
        model_version: str = "unreleased",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.model_version = model_version
        self.associator = StableSlotAssociator()
        self.team = torch.tensor([0] * 11 + [1] * 11 + [2], device=self.device)
        self.role = torch.tensor([1] + [0] * 10 + [1] + [0] * 10 + [2], device=self.device)
        self.p = self.model.initial_positions().detach().to(self.device)
        self.v = torch.zeros_like(self.p)
        self.a = torch.zeros_like(self.p)
        self.hidden = torch.zeros(23, self.model.hidden_dim, device=self.device)
        self.last_observed = self.p.clone()
        self.age = torch.full((23,), self.model.fps * 20.0, device=self.device)
        self.player_ids: list[str | None] = [None] * 22
        self.identity_confidence = np.full(22, 0.1, dtype=float)
        self.ball_source = "predicted"

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "GhostStateEstimator":
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        config = checkpoint["model_config"]
        model = CausalGhostModel(**config)
        model.load_state_dict(checkpoint["state_dict"])
        return cls(model, device=device, model_version=checkpoint.get("model_version", Path(path).stem))

    def step(
        self,
        observations: list[PlayerObservation],
        ball_observation: BallObservation | None,
        camera_state: CameraState | np.ndarray | None,
        dt: float | None = None,
    ) -> FrameEstimate:
        dt = float(dt or 1.0 / self.model.fps)
        assigned = self.associator.assign(self.p[:22].detach().cpu().numpy(), observations)
        obs = torch.full((23, 2), float("nan"), device=self.device)
        visible = torch.zeros(23, dtype=torch.bool, device=self.device)
        for item in assigned:
            point = item.observation
            obs[item.slot] = torch.tensor([point.x, point.y], device=self.device)
            visible[item.slot] = True
            self.identity_confidence[item.slot] = item.identity_confidence
            if point.player_id is not None:
                self.player_ids[item.slot] = str(point.player_id)

        ball_conf = torch.zeros(23, device=self.device)
        if ball_observation is not None:
            obs[22] = torch.tensor([ball_observation.x, ball_observation.y], device=self.device)
            visible[22] = ball_observation.confidence >= 0.5
            ball_conf[22] = float(np.clip(ball_observation.confidence, 0, 1))
            self.ball_source = ball_observation.source
        else:
            self.ball_source = "predicted"

        if isinstance(camera_state, CameraState):
            camera = torch.tensor(
                [
                    camera_state.center_xy[0] / self.model.pitch_width_yd,
                    camera_state.center_xy[1] / self.model.pitch_length_yd,
                    camera_state.zoom,
                ],
                dtype=torch.float,
                device=self.device,
            )
        elif camera_state is None:
            camera = torch.tensor([.5, .5, .5], device=self.device)
        else:
            camera = torch.as_tensor(camera_state, dtype=torch.float, device=self.device)

        active = torch.ones(23, dtype=torch.bool, device=self.device)
        context_p = torch.where(visible[:, None], obs, self.p)
        observed_v = (context_p - self.p) / dt
        context_v = torch.where(
            visible[:, None], observed_v, self.v * self.model.hidden_damping
        )
        context_a = (context_v - self.v) / dt
        context_last = torch.where(visible[:, None], obs, self.last_observed)
        with torch.no_grad():
            predicted, log_std, hidden, _, _ = self.model.predict(
                context_p, context_v, context_a, self.hidden, visible, self.age,
                context_last, active, self.team, self.role, ball_conf, camera, dt,
            )
        corrected = torch.where(visible[:, None], obs, predicted)
        new_v = (corrected - self.p) / dt
        max_speed = torch.where(self.role == 2, new_v.new_tensor(38.0), new_v.new_tensor(13.0))[:, None]
        speed = torch.linalg.vector_norm(new_v, dim=1, keepdim=True)
        new_v = new_v * torch.minimum(torch.ones_like(speed), max_speed / (speed + 1e-6))
        self.a = (new_v - self.v) / dt
        self.p, self.v, self.hidden = corrected, new_v, hidden
        self.last_observed = context_last
        self.age = torch.where(visible, torch.zeros_like(self.age), self.age + 1.0)

        p_np = self.p.cpu().numpy()
        v_np = self.v.cpu().numpy()
        std_np = np.exp(log_std.cpu().numpy())
        age_s = self.age.cpu().numpy() / self.model.fps
        players = []
        for slot in range(22):
            observed_now = bool(visible[slot])
            uncertainty = float(np.linalg.norm(std_np[slot]))
            confidence = float(np.clip(np.exp(-0.16 * uncertainty) * np.exp(-0.025 * age_s[slot]), .02, 1))
            identity = self.identity_confidence[slot]
            if not observed_now:
                identity *= float(np.exp(-0.015 * age_s[slot]))
            players.append(
                PlayerEstimate(
                    slot_id=("H" if slot < 11 else "A") + str(slot % 11 + 1),
                    player_id=self.player_ids[slot],
                    team="home" if slot < 11 else "away",
                    x=float(p_np[slot, 0]), y=float(p_np[slot, 1]),
                    vx=float(v_np[slot, 0]), vy=float(v_np[slot, 1]),
                    covariance=((float(std_np[slot, 0] ** 2), 0.0), (0.0, float(std_np[slot, 1] ** 2))),
                    source="observed" if observed_now else "inferred",
                    missing_for_s=float(age_s[slot]),
                    position_confidence=1.0 if observed_now else confidence,
                    identity_confidence=float(np.clip(identity, .01, 1)),
                )
            )
        ball_observed = bool(visible[22])
        ball = BallEstimate(
            x=float(p_np[22, 0]), y=float(p_np[22, 1]),
            vx=float(v_np[22, 0]), vy=float(v_np[22, 1]),
            covariance=((float(std_np[22, 0] ** 2), 0.0), (0.0, float(std_np[22, 1] ** 2))),
            source=self.ball_source if ball_observed else "predicted",
            confidence=float(ball_conf[22]) if ball_observed else float(np.clip(np.exp(-.08 * age_s[22]), .02, .6)),
        )
        return FrameEstimate(tuple(players), ball, self.model_version)

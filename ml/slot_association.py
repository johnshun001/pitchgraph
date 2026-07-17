"""Stable 22-slot association for ragged broadcast detections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class PlayerObservation:
    x: float
    y: float
    team: int | str
    tracker_id: int | None = None
    slot_id: str | None = None
    player_id: str | None = None
    appearance: np.ndarray | None = None
    confidence: float = 1.0


@dataclass(frozen=True)
class AssignedObservation:
    slot: int
    observation: PlayerObservation
    identity_confidence: float


def _team_index(team: int | str) -> int:
    if isinstance(team, str):
        value = team.lower()
        if value in {"home", "left", "0"}:
            return 0
        if value in {"away", "right", "1"}:
            return 1
        return -1
    return int(team) if int(team) in (0, 1) else -1


def _slot_hint(slot_id: str | None) -> int | None:
    if not slot_id or len(slot_id) < 2:
        return None
    team = 0 if slot_id[0].upper() == "H" else 1 if slot_id[0].upper() == "A" else None
    try:
        local = int(slot_id[1:]) - 1
    except ValueError:
        return None
    return team * 11 + local if team is not None and 0 <= local < 11 else None


class StableSlotAssociator:
    """Hungarian assignment over motion, team, tracker, and appearance cues."""

    def __init__(self, max_distance_yd: float = 22.0) -> None:
        self.max_distance_yd = float(max_distance_yd)
        self.tracker_to_slot: dict[int, int] = {}
        self.player_to_slot: dict[str, int] = {}
        self.appearance: dict[int, np.ndarray] = {}

    def assign(
        self,
        predicted_positions: np.ndarray,
        observations: list[PlayerObservation],
    ) -> list[AssignedObservation]:
        if not observations:
            return []
        n_slots = 22
        cost = np.full((len(observations), n_slots), 1e5, dtype=np.float64)
        for row, obs in enumerate(observations):
            obs_team = _team_index(obs.team)
            point = np.array([obs.x, obs.y], dtype=float)
            hint = _slot_hint(obs.slot_id)
            for slot in range(n_slots):
                slot_team = slot // 11
                if obs_team >= 0 and slot_team != obs_team:
                    continue
                distance = float(np.linalg.norm(point - predicted_positions[slot]))
                value = distance
                if distance > self.max_distance_yd:
                    value += (distance - self.max_distance_yd) * 4.0
                if hint == slot:
                    value -= 100.0
                if obs.tracker_id is not None and self.tracker_to_slot.get(obs.tracker_id) == slot:
                    value -= 12.0
                if obs.player_id is not None and self.player_to_slot.get(obs.player_id) == slot:
                    value -= 30.0
                if obs.appearance is not None and slot in self.appearance:
                    a = np.asarray(obs.appearance, dtype=float).ravel()
                    b = self.appearance[slot]
                    denom = np.linalg.norm(a) * np.linalg.norm(b)
                    if denom:
                        value += 8.0 * (1.0 - float(np.dot(a, b) / denom))
                cost[row, slot] = value

        rows, cols = linear_sum_assignment(cost)
        assigned = []
        for row, slot in zip(rows, cols):
            if cost[row, slot] >= 1e4:
                continue
            obs = observations[row]
            raw_distance = np.linalg.norm(
                np.array([obs.x, obs.y]) - predicted_positions[slot]
            )
            identity_confidence = float(
                np.clip(np.exp(-raw_distance / max(self.max_distance_yd, 1e-6)) * obs.confidence, .05, 1)
            )
            hint = _slot_hint(obs.slot_id)
            if hint == slot or (obs.player_id and self.player_to_slot.get(obs.player_id) == slot):
                identity_confidence = max(identity_confidence, 0.95)
            assigned.append(AssignedObservation(int(slot), obs, identity_confidence))
            if obs.tracker_id is not None:
                self.tracker_to_slot[int(obs.tracker_id)] = int(slot)
            if obs.player_id is not None:
                self.player_to_slot[str(obs.player_id)] = int(slot)
            if obs.appearance is not None:
                value = np.asarray(obs.appearance, dtype=float).ravel()
                previous = self.appearance.get(int(slot))
                self.appearance[int(slot)] = value if previous is None else 0.9 * previous + 0.1 * value
        return assigned

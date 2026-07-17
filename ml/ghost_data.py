"""Training inputs for causal off-screen player and ball reconstruction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ingest.soccertrack_v2 import TrackingHalf


@dataclass(frozen=True)
class CameraState:
    """Pitch-plane camera footprint for one frame."""

    polygon_xy: np.ndarray  # [4,2] in pitchgraph yards
    center_xy: np.ndarray
    zoom: float


@dataclass
class BallProxy:
    positions: np.ndarray  # [T,2], NaN without a defensible proxy
    confidence: np.ndarray  # [T], 0..1
    source: np.ndarray  # [T] object labels


PASS_EVENTS = {"Pass", "High Pass", "Cross", "Throw In", "Free Kick"}
ON_BALL_EVENTS = PASS_EVENTS | {
    "Drive", "Header", "Shot", "Ball Player Block",
    "Player Successful Tackle", "Goal", "Out",
}


def _player_at(half: TrackingHalf, player_id: str | None, frame: int) -> np.ndarray | None:
    if player_id is None or frame < 0 or frame >= len(half.times_s):
        return None
    matches = np.where(half.player_ids[frame] == str(player_id))[0]
    if not len(matches):
        return None
    point = half.positions[frame, matches[0]]
    return point.copy() if np.isfinite(point).all() else None


def build_ball_proxy(half: TrackingHalf, max_bridge_s: float = 4.0) -> BallProxy:
    """Construct conservative, confidence-labelled ball pseudo-observations.

    Event anchors place the ball at the acting player's feet.  Short gaps are
    interpolated only between defensible anchors; no value is invented for long
    unsupported intervals.
    """
    T = len(half.times_s)
    pos = np.full((T, 2), np.nan, dtype=np.float32)
    confidence = np.zeros(T, dtype=np.float32)
    source = np.full(T, "missing", dtype=object)
    anchors: list[tuple[int, np.ndarray, str]] = []
    for event in half.events:
        if event.label not in ON_BALL_EVENTS:
            continue
        frame = int(round(event.time_s * half.fps))
        point = _player_at(half, event.player_id, frame)
        if point is None:
            continue
        anchors.append((frame, point, event.label))
        pos[frame] = point
        confidence[frame] = 0.9 if event.label in PASS_EVENTS else 0.75
        source[frame] = "event_actor"

    max_gap = int(max_bridge_s * half.fps)
    for (left, p0, label0), (right, p1, _label1) in zip(anchors, anchors[1:]):
        gap = right - left
        if gap <= 1 or gap > max_gap:
            continue
        # Passes travel between actors; on-ball actions are kept closer to the
        # actor path but still receive lower confidence than event anchors.
        base = 0.45 if label0 in PASS_EVENTS else 0.30
        for frame in range(left + 1, right):
            alpha = (frame - left) / gap
            pos[frame] = (1 - alpha) * p0 + alpha * p1
            edge_distance = min(alpha, 1 - alpha) * 2.0
            confidence[frame] = base * (0.65 + 0.35 * edge_distance)
            source[frame] = "event_bridge"
    return BallProxy(pos, confidence, source)


def _inside_convex_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    edges = np.roll(polygon, -1, axis=0) - polygon
    rel = points[:, None, :] - polygon[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    return np.all(cross >= -1e-5, axis=1) | np.all(cross <= 1e-5, axis=1)


def simulate_projective_viewport(
    half: TrackingHalf,
    ball: BallProxy,
    seed: int = 0,
    min_visible: int = 6,
    max_visible: int = 18,
    detector_dropout: float = 0.035,
) -> tuple[np.ndarray, list[CameraState]]:
    """Generate a moving trapezoidal broadcast footprint and visibility mask."""
    rng = np.random.default_rng(seed)
    truth = half.positions
    finite = np.isfinite(truth).all(axis=2) & half.active
    T = len(truth)
    W, L = half.pitch_width_yd, half.pitch_length_yd
    center_y = L / 2
    pan_v = 0.0
    zoom = 0.45
    target_count = int(rng.integers(min_visible, max_visible + 1))
    visibility = np.zeros((T, 22), dtype=bool)
    states: list[CameraState] = []

    for t in range(T):
        if t % max(1, int(half.fps * 2.0)) == 0:
            target_count = int(rng.integers(min_visible, max_visible + 1))
        if ball.confidence[t] > 0 and np.isfinite(ball.positions[t]).all():
            target_y = float(ball.positions[t, 1])
        elif finite[t].any():
            target_y = float(np.nanmedian(truth[t, finite[t], 1]))
        else:
            target_y = center_y
        # Critically damped-ish pan; cap prevents camera teleportation.
        pan_v = np.clip(0.82 * pan_v + 0.18 * (target_y - center_y), -2.2, 2.2)
        center_y = float(np.clip(center_y + pan_v * 0.12, 0, L))

        present_y = truth[t, finite[t], 1]
        if len(present_y):
            distances = np.sort(np.abs(present_y - center_y))
            rank = min(target_count - 1, len(distances) - 1)
            desired_half = float(np.clip(distances[rank] + rng.uniform(1.5, 4.5), 12, 48))
            zoom = 0.94 * zoom + 0.06 * (desired_half / 48.0)
        half_span = float(np.clip(zoom * 48.0, 12, 48))
        shear = float(0.12 * half_span * np.sin(t / max(1.0, half.fps * 9.0)))
        perspective = float(rng.uniform(0.78, 0.92))
        polygon = np.array(
            [
                [0.0, center_y - half_span - shear],
                [W, center_y - half_span * perspective + shear],
                [W, center_y + half_span * perspective + shear],
                [0.0, center_y + half_span - shear],
            ],
            dtype=np.float32,
        )
        mask = np.zeros(22, dtype=bool)
        if finite[t].any():
            idx = np.where(finite[t])[0]
            mask[idx] = _inside_convex_polygon(truth[t, idx], polygon)
            dropout = rng.random(len(idx)) < detector_dropout
            mask[idx[dropout]] = False
            ranked = idx[np.argsort(np.abs(truth[t, idx, 1] - center_y))]
            if mask.sum() > max_visible:
                keep = set(ranked[:max_visible].tolist())
                mask &= np.array([slot in keep for slot in range(22)])
            elif mask.sum() < min_visible:
                mask[ranked[:min(min_visible, len(ranked))]] = True
        visibility[t] = mask
        states.append(
            CameraState(
                polygon_xy=polygon,
                center_xy=np.array([W / 2, center_y], dtype=np.float32),
                zoom=zoom,
            )
        )
    return visibility, states


def corrupt_observations(
    truth: np.ndarray,
    visible: np.ndarray,
    seed: int = 0,
    coordinate_noise_yd: float = 0.45,
    homography_drift_yd: float = 0.35,
) -> np.ndarray:
    """Add detector jitter and slowly varying homography error to observations."""
    rng = np.random.default_rng(seed)
    obs = np.full_like(truth, np.nan)
    drift = np.zeros(2, dtype=np.float32)
    for t in range(len(truth)):
        drift = 0.97 * drift + rng.normal(0, homography_drift_yd * 0.08, 2)
        idx = visible[t] & np.isfinite(truth[t]).all(axis=1)
        noise = rng.normal(0, coordinate_noise_yd, (int(idx.sum()), 2))
        obs[t, idx] = truth[t, idx] + noise + drift
    return obs


def camera_features(states: list[CameraState], width: float, length: float) -> np.ndarray:
    """Compact [T,3] centre/zoom features normalized to pitch dimensions."""
    return np.array(
        [[s.center_xy[0] / width, s.center_xy[1] / length, s.zoom] for s in states],
        dtype=np.float32,
    )

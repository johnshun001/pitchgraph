"""Simulate a broadcast camera over full-pitch tracking, so we can *learn* to
fill in the players it would have hidden.

Why this exists
---------------
Full-pitch sources (SoccerTrack GNSS, Metrica) measure all 22 players every
frame — the camera never decides who's worth showing. Real broadcast does the
opposite: a main sideline camera follows the ball and crops the far end of the
pitch, so you see ~10-11 of 22 at any instant (this project's CV pipeline:
mean 10.6, max 17 per frame). The off-camera players are exactly the "ghosts"
we want a model to place.

This module turns the always-on truth into the broadcast's partial view by
*hiding* the players a following-camera wouldn't frame. Train on (visible ->
all) pairs built this way and the model learns where hidden players are.

Camera model
------------
The main broadcast camera sits high on one sideline near the halfway line and
pans to follow the action. To first order its frame is a window centred on the
ball along the **length** axis (goal-to-goal, our `y`); the across-pitch
**width** axis (`x`) is mostly in-frame. So occlusion is dominantly "too far up
or down the pitch from the ball", which is what `visible_mask` encodes:

    visible(player) := |player.y - center.y| <= half_len
                       (and optionally |player.x - center.x| <= half_wid)

The camera centre follows the ball when a ball track exists, else the player
centroid (a fine proxy for "where the action is" — the ball lives in the crowd).
Real cameras pan smoothly and can't teleport, so the centre is EMA-smoothed;
a player just behind the ball then pops in and out the way they really do.

Coordinate convention matches the rest of pitchgraph: x = width (0..W),
y = length (0..L), yards. Operates on the `pos[T,N,2]`, `is_ball[N]`,
`team[N]` arrays produced by `dataset.build_arrays`, so it composes directly
with the existing featurization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraConfig:
    """Broadcast viewport geometry (yards) + pan smoothing.

    half_len : half-window along the length axis (goal-to-goal). The dominant
               crop. ~30 yd hides roughly half the pitch's depth at a time.
    half_wid : half-window across width; None = never crop on width (full
               touchline-to-touchline in frame), which matches a real main cam.
    center_alpha : EMA factor for the pan. 1.0 = camera snaps to the ball each
               frame; lower = heavier smoothing (more inertia, laggier pan).
    keep_ball_visible : the broadcast always frames the ball; keep its node
               observed even if the geometry would clip it.
    """

    half_len: float = 30.0
    half_wid: float | None = None
    center_alpha: float = 0.4
    keep_ball_visible: bool = True


def camera_center(pos: np.ndarray, is_ball: np.ndarray,
                  alpha: float = 0.4) -> np.ndarray:
    """Per-frame camera centre [T,2], EMA-smoothed.

    Follows the ball when a (finite) ball track exists, else the centroid of the
    finite player positions. Frames where the raw target is missing hold the
    previous centre (the camera doesn't jump to nowhere).
    """
    T = pos.shape[0]
    ball_idx = np.where(is_ball)[0]
    raw = np.full((T, 2), np.nan)
    if ball_idx.size:
        bpos = pos[:, ball_idx[0], :]
        have_ball = np.isfinite(bpos).all(1)
        raw[have_ball] = bpos[have_ball]
    # Fill any missing target (no ball, or ball gap) with the player centroid.
    players = pos[:, ~is_ball, :]
    need = ~np.isfinite(raw).all(1)
    if need.any():
        with np.errstate(invalid="ignore"):
            centroid = np.nanmean(players[need], axis=1)
        raw[need] = centroid

    out = np.empty((T, 2))
    prev = None
    for t in range(T):
        cur = raw[t]
        if not np.isfinite(cur).all():
            cur = prev if prev is not None else np.array([
                np.nanmean(pos[..., 0]), np.nanmean(pos[..., 1])])
        prev = cur if prev is None else alpha * cur + (1 - alpha) * prev
        out[t] = prev
    return out


def visible_mask(pos: np.ndarray, is_ball: np.ndarray,
                 cam: CameraConfig | None = None,
                 center: np.ndarray | None = None) -> np.ndarray:
    """Boolean [T,N]: True where the simulated camera would show that node.

    Absent (NaN) positions are never visible. The ball is forced visible when
    `cam.keep_ball_visible`. Pass a precomputed `center` to share one pan across
    several calls (e.g. calibration sweeps).
    """
    cam = cam or CameraConfig()
    T, N, _ = pos.shape
    if center is None:
        center = camera_center(pos, is_ball, cam.center_alpha)

    dy = np.abs(pos[..., 1] - center[:, None, 1])
    vis = dy <= cam.half_len
    if cam.half_wid is not None:
        dx = np.abs(pos[..., 0] - center[:, None, 0])
        vis &= dx <= cam.half_wid
    vis &= np.isfinite(pos).all(2)
    if cam.keep_ball_visible:
        vis[:, is_ball] |= np.isfinite(pos[:, is_ball, :]).all(2)
    return vis


def visible_fraction(pos: np.ndarray, is_ball: np.ndarray,
                     cam: CameraConfig | None = None,
                     center: np.ndarray | None = None) -> float:
    """Mean fraction of *present players* (ball excluded) that are visible."""
    vis = visible_mask(pos, is_ball, cam, center)
    present = np.isfinite(pos).all(2) & (~is_ball)[None, :]
    pv = vis & (~is_ball)[None, :]
    denom = present.sum()
    return float(pv.sum() / denom) if denom else 0.0


def calibrate_half_len(pos: np.ndarray, is_ball: np.ndarray,
                       target_fraction: float = 0.48,
                       half_wid: float | None = None,
                       center_alpha: float = 0.4,
                       lo: float = 5.0, hi: float = 80.0,
                       iters: int = 30) -> CameraConfig:
    """Bisect `half_len` so the simulated visible fraction hits a target.

    Default target 0.48 ~= this project's broadcast CV (mean 10.6 of 22 players
    on camera). Width is held fixed; visibility rises monotonically with
    half_len, so plain bisection converges. Returns the tuned CameraConfig.
    """
    center = camera_center(pos, is_ball, center_alpha)

    def frac(hl):
        cam = CameraConfig(half_len=hl, half_wid=half_wid,
                           center_alpha=center_alpha)
        return visible_fraction(pos, is_ball, cam, center)

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if frac(mid) < target_fraction:
            lo = mid
        else:
            hi = mid
    return CameraConfig(half_len=0.5 * (lo + hi), half_wid=half_wid,
                        center_alpha=center_alpha)


def occlusion_report(pos: np.ndarray, is_ball: np.ndarray,
                     cam: CameraConfig) -> dict:
    """Summary stats for a tuned camera: visible fraction + players/frame."""
    vis = visible_mask(pos, is_ball, cam)
    pmask = (~is_ball)[None, :] & np.isfinite(pos).all(2)
    per_frame = (vis & pmask).sum(1)
    n_players = int((~is_ball).sum())
    return {
        "half_len_yd": round(cam.half_len, 2),
        "half_wid_yd": cam.half_wid,
        "visible_fraction": round(visible_fraction(pos, is_ball, cam), 4),
        "players_per_frame_mean": round(float(per_frame.mean()), 2),
        "players_per_frame_min": int(per_frame.min()),
        "players_per_frame_max": int(per_frame.max()),
        "n_players_total": n_players,
        "n_frames": int(pos.shape[0]),
    }

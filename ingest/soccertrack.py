"""Load the SoccerTrack open dataset into pitchgraph objects.

SoccerTrack (Scott et al., CVPRW 2022) is a full-pitch 11-vs-11 match recorded
from a drone (top-view) and a fish-eye (wide-view) camera, with **GNSS ground
truth** for every one of the 22 players. Because positions are measured, not
inferred from a cropped broadcast feed, this is our "all 22 on the field"
source — the camera never decides who is worth showing.

Inputs
------
* ``G_*.csv``        per-player GPS, MultiIndex columns ``(team, player, {Lat,Lon})``,
                     sampled at ~10 Hz. team in {"0","1"}, player in {"0".."10"}.
* ``gnss_keypoints.json``  maps pitch-metre keypoints ``"(X,Y)"`` (X = length 0..105,
                     Y = width 0..68) to ``[lon, lat]``. These calibrate a single
                     planar homography from GPS to the pitch plane.

There is **no ball** in the GNSS data, so the ball layer is empty (all-NaN path);
downstream nodes/viz already skip NaN. Swap in a CV ball track later if needed.

Output: the same ``(config, players, ball, clock)`` tuple as ``load_metrica``,
so the lattice, two-layer graph, scrubber and VideoSync all just work.
"""

from __future__ import annotations

import ast
import json

import cv2
import numpy as np
import pandas as pd

from ..config import PitchConfig
from ..nodes import PlayerNode, BallNode
from ..sync import MatchClock

M_TO_YD = 1.0936133
PITCH_LENGTH_M = 105.0   # SoccerTrack X axis: goal-to-goal
PITCH_WIDTH_M = 68.0     # SoccerTrack Y axis: touchline-to-touchline


def _gps_to_pitch_homography(keypoints_json: str):
    """Fit GPS([lon,lat]) -> pitch-metre([X,Y]) from the calibration keypoints.

    The pitch is planar and GPS is locally planar over ~100 m, so a single
    homography maps the whole field. Returns (H 3x3, median_reproj_error_m).
    """
    kp = json.load(open(keypoints_json))
    dst, src = [], []
    for key, (lon, lat) in kp.items():
        X, Y = ast.literal_eval(key)          # "(52.5,34)" -> (52.5, 34.0)
        dst.append([float(X), float(Y)])
        src.append([float(lon), float(lat)])
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 1.0)   # reproj gate in metres
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.median(np.linalg.norm(proj - dst, axis=1)))
    return H, err


def _parse_clock_seconds(index) -> np.ndarray:
    """CSV index is wall-clock 'HH:MM:SS.ffffff'; return seconds from clip start."""
    t = pd.to_timedelta(pd.Index(index).astype(str)).total_seconds().to_numpy()
    return t - t[0]


def load_soccertrack(gnss_csv: str, keypoints_json: str,
                     fps_out: float | None = None):
    """Load a SoccerTrack GNSS clip into (config, players, ball, clock).

    `fps_out` downsamples the native ~10 Hz GPS if set (every `step`-th frame);
    None keeps full resolution. All 22 players are emitted with NaN-free paths
    (GPS has no occlusion), team "0" -> home, "1" -> away.
    """
    H, reproj_err = _gps_to_pitch_homography(keypoints_json)

    df = pd.read_csv(gnss_csv, header=[0, 1, 2], index_col=0)
    df = df.sort_index(axis=1)                       # silence lexsort warnings

    t = _parse_clock_seconds(df.index)
    raw_fps = (len(t) - 1) / (t[-1] - t[0]) if t[-1] > t[0] else 10.0
    step = 1 if fps_out is None else max(1, int(round(raw_fps / fps_out)))
    sel = slice(None, None, step)
    df, t = df.iloc[sel], t[sel]

    length_yd = PITCH_LENGTH_M * M_TO_YD
    width_yd = PITCH_WIDTH_M * M_TO_YD
    cfg = PitchConfig(length_yards=round(length_yd, 2),
                      width_yards=round(width_yd, 2), ball_inches=9.0)

    def gps_to_yards(lon, lat):
        pts = np.column_stack([lon, lat]).astype(np.float64).reshape(-1, 1, 2)
        m = cv2.perspectiveTransform(pts, H).reshape(-1, 2)   # (X_len, Y_wid) metres
        # pitch X (length) -> our y (length yd); pitch Y (width) -> our x (width yd)
        x_yd = np.clip(m[:, 1] * M_TO_YD, 0, width_yd)
        y_yd = np.clip(m[:, 0] * M_TO_YD, 0, length_yd)
        return x_yd, y_yd

    teams = df.columns.get_level_values(0)
    players = []
    for team, player in dict.fromkeys(zip(teams, df.columns.get_level_values(1))):
        lat = df[(team, player, "Lat")].to_numpy(dtype=float)
        lon = df[(team, player, "Lon")].to_numpy(dtype=float)
        xs, ys = gps_to_yards(lon, lat)
        path = list(zip(xs.tolist(), ys.tolist()))
        players.append(PlayerNode(team="home" if str(team) == "0" else "away",
                                  number=int(player), path=path))

    # GNSS carries no ball; emit an empty (all-NaN) ball layer.
    n = len(t)
    ball = BallNode(path=[(np.nan, np.nan)] * n)
    ball.observed_frames = np.array([], dtype=np.int32)

    clock = MatchClock(time_s=np.asarray(t, dtype=float),
                       period=np.ones(n, dtype=int),
                       fps=(raw_fps / step))
    clock.gps_reproj_error_m = reproj_err
    return cfg, players, ball, clock

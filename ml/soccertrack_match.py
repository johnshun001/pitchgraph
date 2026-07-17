"""Stitch the SoccerTrack 30s GNSS segments into one continuous match.

Each `G_*_SSSS_EEEE.csv` is an independent clip whose clock restarts at 0; the
22 players are the same throughout. This loads every segment in time order and
concatenates their position arrays so downstream code sees one ~10-minute match
of all-22 ground truth (the imputation training corpus).

Returns the same shape as `dataset.build_arrays`: pos[T,N,2] (ball appended as
the last, all-NaN node), team[N], is_ball[N], plus the shared PitchConfig.
"""

from __future__ import annotations

import glob
import os
import re

import numpy as np

from ..ingest.soccertrack import load_soccertrack
from .dataset import build_arrays

DATA_DIR = "data/soccertrack"
KEYPOINTS = "data/soccertrack/gnss_keypoints.json"


def segment_paths(data_dir: str = DATA_DIR) -> list[str]:
    paths = glob.glob(os.path.join(data_dir, "G_*_*.csv"))

    def start_s(p):
        m = re.search(r"_(\d{4})_(\d{4})\.csv$", p)
        return int(m.group(1)) if m else 0

    return sorted(paths, key=start_s)


def load_match(data_dir: str = DATA_DIR, keypoints: str = KEYPOINTS,
               fps_out: float | None = None):
    """Concatenate all segments -> (cfg, pos[T,N,2], team[N], is_ball[N], fps)."""
    paths = segment_paths(data_dir)
    if not paths:
        raise FileNotFoundError(f"no G_*.csv segments under {data_dir}")

    pos_chunks, cfg, fps = [], None, None
    team = is_ball = None
    for p in paths:
        c, players, ball, clock = load_soccertrack(p, keypoints, fps_out=fps_out)
        pos, tm, ib = build_arrays(players, ball)
        if cfg is None:
            cfg, team, is_ball, fps = c, tm, ib, clock.fps
        pos_chunks.append(pos)
    pos = np.concatenate(pos_chunks, axis=0)
    return cfg, pos, team, is_ball, float(fps)

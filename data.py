"""Synthetic tracking data so the codebase runs end-to-end with no downloads.

Swap `synthetic_sequence` for a real loader (StatsBomb 360, Metrica, the
`soccerdata` scraper, etc.) once you have tracking frames in (x, y) yards.
"""

from __future__ import annotations

import numpy as np

from .config import PitchConfig, DEFAULT
from .nodes import PlayerNode, BallNode


def synthetic_sequence(config: PitchConfig = DEFAULT, n_frames: int = 60,
                       n_per_team: int = 5, seed: int = 7
                       ) -> tuple[list[PlayerNode], BallNode]:
    """A short attacking move: two teams drifting upfield, ball played forward."""
    rng = np.random.default_rng(seed)
    L, W = config.length_yards, config.width_yards
    players: list[PlayerNode] = []

    for team, base_row in (("home", 0.30), ("away", 0.70)):
        cols = np.linspace(0.2, 0.8, n_per_team) * W
        for k, x0 in enumerate(cols):
            y0 = base_row * L
            xs, ys = [], []
            x, y = x0, y0
            for _ in range(n_frames):
                # drift slowly upfield + jitter sideways (left/right motion)
                y += rng.normal(0.15 if team == "home" else -0.10, 0.10)
                x += rng.normal(0.0, 0.20)
                x = float(np.clip(x, 0, W))
                y = float(np.clip(y, 0, L))
                xs.append(x); ys.append(y)
            players.append(PlayerNode(team=team, number=k + 1,
                                      path=list(zip(xs, ys))))

    # ball: starts mid, gets driven toward the away goal line
    bx = np.clip(W / 2 + np.cumsum(rng.normal(0, 0.4, n_frames)), 0, W)
    by = np.clip(np.linspace(0.45 * L, 0.95 * L, n_frames)
                 + rng.normal(0, 0.3, n_frames), 0, L)
    ball = BallNode(path=list(zip(bx.tolist(), by.tolist())))
    return players, ball

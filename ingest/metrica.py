"""Load Metrica Sports open tracking data into pitchgraph objects.

Metrica raw tracking CSV layout (Games 1 & 2)::

    row 0:  ,,,Home,,Home,...                 (team label per player, 2 cols each)
    row 1:  ,,,11,,1,,2,...                    (jersey numbers, 2 cols each)
    row 2:  Period,Frame,Time [s],Player11,,Player1,,...,Ball,
    row 3+: 1,1,0.04, x,y, x,y, ..., ball_x,ball_y

Positions are normalized to [0,1] with origin top-left, (0.5,0.5) = center,
on a 105 x 68 m pitch, sampled at 25 Hz. Off-pitch players are NaN.

We convert to pitchgraph's convention (x = width axis in yards, y = length axis
in yards) and build a `PitchConfig` sized to the real pitch so positions land
correctly on the lattice. Real timestamps + periods become a `MatchClock`.
"""

from __future__ import annotations

import csv
import numpy as np
import pandas as pd

from ..config import PitchConfig
from ..nodes import PlayerNode, BallNode
from ..sync import MatchClock

M_TO_YD = 1.0936133
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0


def _read_team(path: str, team: str):
    """Return (jerseys, DataFrame indexed by Frame with Period, Time, x/y, ball)."""
    with open(path) as f:
        r = csv.reader(f)
        next(r)                  # row 0: team labels
        jersey_row = next(r)     # row 1: jersey numbers (cols 3,5,7,...)
    jerseys = [jersey_row[i] for i in range(3, len(jersey_row), 2) if jersey_row[i]]
    n = len(jerseys)

    df = pd.read_csv(path, skiprows=3, header=None)
    cols = ["Period", "Frame", "Time"]
    for j in jerseys:
        cols += [f"{team}_{j}_x", f"{team}_{j}_y"]
    cols += ["ball_x", "ball_y"]
    df = df.iloc[:, :3 + 2 * n + 2]
    df.columns = cols
    return jerseys, df.set_index("Frame")


def load_metrica(home_csv: str, away_csv: str,
                 start_s: float = 0.0, end_s: float | None = None,
                 fps_out: float = 5.0, raw_fps: float = 25.0):
    """Load a real match window into (config, players, ball, clock).

    `start_s`/`end_s` select a match-time window (seconds). `fps_out` downsamples
    from the native 25 Hz so animations stay light (every `step`-th frame).
    """
    home_j, home = _read_team(home_csv, "Home")
    away_j, away = _read_team(away_csv, "Away")

    # window + downsample on the shared frame index
    step = max(1, int(round(raw_fps / fps_out)))
    t = home["Time"].to_numpy()
    mask = t >= start_s
    if end_s is not None:
        mask &= t <= end_s
    idx = np.where(mask)[0][::step]
    sel = home.index[idx]

    home, away = home.loc[sel], away.loc[sel]

    length_yd = PITCH_LENGTH_M * M_TO_YD
    width_yd = PITCH_WIDTH_M * M_TO_YD
    cfg = PitchConfig(length_yards=round(length_yd, 2),
                      width_yards=round(width_yd, 2), ball_inches=9.0)

    def norm_to_yards(xn, yn):
        # metrica x (norm length) -> our y (length yd); metrica y -> our x (width yd)
        return yn * width_yd, xn * length_yd

    def build_players(df, jerseys, team):
        players = []
        for j in jerseys:
            xn = df[f"{team}_{j}_x"].to_numpy(dtype=float)
            yn = df[f"{team}_{j}_y"].to_numpy(dtype=float)
            if np.isnan(xn).all():           # never on pitch in this window
                continue
            xs, ys = norm_to_yards(xn, yn)
            path = list(zip(xs.tolist(), ys.tolist()))
            players.append(PlayerNode(team=team.lower(), number=int(j), path=path))
        return players

    players = build_players(home, home_j, "Home") + build_players(away, away_j, "Away")

    bxn = home["ball_x"].to_numpy(dtype=float)
    byn = home["ball_y"].to_numpy(dtype=float)
    bxn = pd.Series(bxn).ffill().bfill().to_numpy()   # bridge out-of-play gaps
    byn = pd.Series(byn).ffill().bfill().to_numpy()
    bx, by = norm_to_yards(bxn, byn)
    ball = BallNode(path=list(zip(bx.tolist(), by.tolist())))

    clock = MatchClock(time_s=home["Time"].to_numpy(dtype=float),
                       period=home["Period"].to_numpy(dtype=int),
                       fps=fps_out)

    return cfg, players, ball, clock

"""Build a local analytical warehouse for soccer tracking/event ML.

Outputs:
  data/warehouse/parquet/tracking/...      frame/entity tracking table
  data/warehouse/parquet/events/...        event log
  data/warehouse/parquet/outcome_labels/... frame-level labels/features
  data/warehouse/parquet/pass_features/... pass-level labels/features
  data/warehouse/soccer.duckdb             views over those Parquet files

Run:
    python -m pitchgraph.ml.build_warehouse
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import sys

import duckdb
import numpy as np
import pandas as pd

from .. import load_metrica
from .dataset import build_arrays
from . import value as V
from .outcomes import (
    align_events,
    build_outcome_data,
    ensure_events,
    load_events,
    outcome_state_features,
    tracking_raw_frames,
)

HOME = "data/metrica/Sample_Game_2_Home.csv"
AWAY = "data/metrica/Sample_Game_2_Away.csv"
EVENTS = "data/metrica/Sample_Game_2_Events.csv"
MATCH_ID = "sample_game_2"


@dataclass(frozen=True)
class MatchSpec:
    match_id: str
    home_csv: str
    away_csv: str
    events_csv: str


MATCHES = [
    MatchSpec(
        "sample_game_1",
        "data/metrica/Sample_Game_1_Home.csv",
        "data/metrica/Sample_Game_1_Away.csv",
        "data/metrica/Sample_Game_1_Events.csv",
    ),
    MatchSpec(
        "sample_game_2",
        "data/metrica/Sample_Game_2_Home.csv",
        "data/metrica/Sample_Game_2_Away.csv",
        "data/metrica/Sample_Game_2_Events.csv",
    ),
]


def _event_xy_to_yards(df, cfg):
    out = df.copy()
    for prefix in ["Start", "End"]:
        xn = pd.to_numeric(out[f"{prefix} X"], errors="coerce")
        yn = pd.to_numeric(out[f"{prefix} Y"], errors="coerce")
        out[f"{prefix.lower()}_x_yd"] = yn * cfg.width_yards
        out[f"{prefix.lower()}_y_yd"] = xn * cfg.length_yards
    return out


def _entity_metadata(players):
    rows = []
    for i, p in enumerate(players):
        rows.append({
            "node_index": i,
            "entity_id": f"{p.team}_{p.number}",
            "entity_type": "player",
            "team": p.team,
            "team_id": 0 if p.team == "home" else 1,
            "jersey_number": int(p.number),
        })
    rows.append({
        "node_index": len(players),
        "entity_id": "ball",
        "entity_type": "ball",
        "team": "ball",
        "team_id": -1,
        "jersey_number": pd.NA,
    })
    return pd.DataFrame(rows)


def _velocities(pos, fps):
    prev = np.roll(pos, 1, axis=0)
    prev[0, :, :] = np.nan
    v = (pos - prev) * fps
    bad = ~np.isfinite(pos).all(axis=2) | ~np.isfinite(prev).all(axis=2)
    v[bad] = np.nan
    return v


def export_tracking(out_root, match_id, cfg, players, ball, clock, raw_frames, fps):
    pos, _, _ = build_arrays(players, ball)
    vel = _velocities(pos, fps)
    speed = np.linalg.norm(vel, axis=2)
    meta = _entity_metadata(players)
    n_entities = len(meta)
    root = Path(out_root) / "tracking" / f"match_id={match_id}"
    if root.exists():
        shutil.rmtree(root)
    rows_written = 0

    for period in sorted(set(int(p) for p in clock.period)):
        idx = np.where(clock.period == period)[0]
        p = pos[idx].reshape(-1, 2)
        v = vel[idx].reshape(-1, 2)
        visible = np.isfinite(p).all(axis=1)
        df = pd.DataFrame({
            "match_id": match_id,
            "period": period,
            "frame_index": np.repeat(idx, n_entities).astype("int32"),
            "raw_frame": np.repeat(raw_frames[idx], n_entities).astype("int32"),
            "time_s": np.repeat(clock.time_s[idx], n_entities).astype("float32"),
            "time_ms": np.round(np.repeat(clock.time_s[idx], n_entities) * 1000).astype("int32"),
            "node_index": np.tile(meta["node_index"].to_numpy(), len(idx)).astype("int16"),
            "entity_id": np.tile(meta["entity_id"].to_numpy(), len(idx)),
            "entity_type": np.tile(meta["entity_type"].to_numpy(), len(idx)),
            "team": np.tile(meta["team"].to_numpy(), len(idx)),
            "team_id": np.tile(meta["team_id"].to_numpy(), len(idx)).astype("int8"),
            "jersey_number": np.tile(meta["jersey_number"].to_numpy(), len(idx)),
            "x_yd": p[:, 0].astype("float32"),
            "y_yd": p[:, 1].astype("float32"),
            "vx_yd_s": v[:, 0].astype("float32"),
            "vy_yd_s": v[:, 1].astype("float32"),
            "speed_yd_s": speed[idx].reshape(-1).astype("float32"),
            "visible": visible,
            "source": "metrica",
        })
        out = root / f"period={period}" / "tracking.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False, compression="zstd")
        rows_written += len(df)
    return rows_written


def export_events(out_root, match_id, events_csv, cfg):
    events = load_events(events_csv)
    events = _event_xy_to_yards(events, cfg)
    events.insert(0, "event_id", np.arange(len(events), dtype=np.int32))
    events.insert(0, "match_id", match_id)
    events = events.rename(columns={
        "Team": "team",
        "Type": "event_type",
        "Subtype": "subtype",
        "Period": "period",
        "Start Frame": "start_raw_frame",
        "Start Time [s]": "start_time_s",
        "End Frame": "end_raw_frame",
        "End Time [s]": "end_time_s",
        "From": "from_player",
        "To": "to_player",
        "Start X": "start_x_norm",
        "Start Y": "start_y_norm",
        "End X": "end_x_norm",
        "End Y": "end_y_norm",
    })
    events["team_id"] = events["team"].map({"Home": 0, "Away": 1}).astype("int8")
    events["start_time_ms"] = np.round(events["start_time_s"] * 1000).astype("int32")
    events["end_time_ms"] = np.round(events["end_time_s"] * 1000).astype("int32")
    path = Path(out_root) / "events" / f"match_id={match_id}"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    events.to_parquet(path / "events.parquet", index=False, compression="zstd")
    return len(events), events


def export_outcome_labels(out_root, match_id, home_csv, events_csv, cfg, players,
                          ball, fps_out=5.0, horizon_s=3.0):
    raw_frames = tracking_raw_frames(home_csv, start_s=0.0, end_s=None,
                                     fps_out=fps_out)
    events = align_events(load_events(events_csv), raw_frames)
    data = build_outcome_data(players, ball, cfg, events, horizon_s=horizon_s, fps=fps_out)
    labels = pd.DataFrame({
        "match_id": match_id,
        "frame_index": data["frames"].astype("int32"),
        "horizon_s": float(horizon_s),
        "next_event_type": [data["type_names"][i] for i in data["next_event"]],
        "next_event_type_id": data["next_event"].astype("int16"),
        "shot_within_horizon": data["shot"].astype(bool),
        "possession_retained": data["retained"].astype(bool),
    })
    for j in range(data["X"].shape[1]):
        labels[f"state_f{j:02d}"] = data["X"][:, j].astype("float32")

    path = Path(out_root) / "outcome_labels" / f"match_id={match_id}"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(path / "outcome_labels.parquet", index=False, compression="zstd")
    return len(labels)


def _team_window(events, row, seconds, from_col="end_raw_frame"):
    start = int(row[from_col]) if pd.notna(row[from_col]) else int(row["start_raw_frame"])
    end = start + int(round(seconds * 25.0))
    return events[(events["start_raw_frame"] > start) & (events["start_raw_frame"] <= end)]


def export_pass_features(out_root, match_id, cfg, players, ball, events):
    pos, team, is_ball = build_arrays(players, ball)
    dirs = V.infer_attack_dirs(pos, team, is_ball)
    passes = events[events["event_type"] == "PASS"].copy()
    rows = []
    for _, r in passes.iterrows():
        start_raw = int(r["start_raw_frame"])
        frame = max(1, min(pos.shape[0] - 1, start_raw - 1))
        end_frame = max(1, min(pos.shape[0] - 1, int(r["end_raw_frame"]) - 1
                               if pd.notna(r["end_raw_frame"]) else frame))
        team_id = int(r["team_id"])
        sign = dirs.get(team_id, 1.0)
        start_x, start_y = r["start_x_yd"], r["start_y_yd"]
        end_x, end_y = r["end_x_yd"], r["end_y_yd"]
        if pd.isna(start_x) or pd.isna(start_y) or pd.isna(end_x) or pd.isna(end_y):
            continue
        dx, dy = float(end_x - start_x), float(end_y - start_y)
        future_5 = _team_window(events, r, 5.0)
        future_10 = _team_window(events, r, 10.0)
        own_5 = future_5[future_5["team_id"] == team_id]
        opp_5 = future_5[future_5["team_id"] != team_id]
        own_10 = future_10[future_10["team_id"] == team_id]
        shot_10 = bool((own_10["event_type"] == "SHOT").any())
        goal_10 = bool(own_10["subtype"].fillna("").str.contains("GOAL", case=False).any())
        lost_5 = bool((own_5["event_type"].isin(["BALL LOST", "BALL OUT"])).any() or
                      (opp_5["event_type"].isin(["PASS", "SHOT", "RECOVERY", "SET PIECE"])).any())
        v = pos[frame] - pos[max(0, frame - 1)]
        state = outcome_state_features(pos[frame], v, team, is_ball, sign, cfg, team_id)
        v_after = pos[end_frame] - pos[max(0, end_frame - 1)]
        post_state = outcome_state_features(pos[end_frame], v_after, team, is_ball,
                                            sign, cfg, team_id)
        row = {
            "match_id": match_id,
            "event_id": int(r["event_id"]),
            "period": int(r["period"]),
            "start_raw_frame": start_raw,
            "start_time_s": float(r["start_time_s"]),
            "team": r["team"],
            "team_id": team_id,
            "from_player": r["from_player"],
            "to_player": r["to_player"],
            "start_x_yd": float(start_x),
            "start_y_yd": float(start_y),
            "end_x_yd": float(end_x),
            "end_y_yd": float(end_y),
            "pass_dx_yd": dx,
            "pass_dy_yd": dy,
            "pass_length_yd": float((dx * dx + dy * dy) ** 0.5),
            "signed_progress_yd": float(dy * sign),
            "centrality_after": float(abs(end_x - cfg.width_yards / 2.0) / (cfg.width_yards / 2.0)),
            "shot_within_10s": shot_10,
            "goal_within_10s": goal_10,
            "possession_lost_within_5s": lost_5,
            "good_pass_label": bool(shot_10 or (dy * sign > 12.0 and not lost_5)),
            "bad_pass_label": bool(lost_5 and dy * sign < 3.0),
        }
        for j, val in enumerate(state):
            row[f"state_f{j:02d}"] = float(val)
        for j, val in enumerate(post_state):
            row[f"post_state_f{j:02d}"] = float(val)
        rows.append(row)

    df = pd.DataFrame(rows)
    path = Path(out_root) / "pass_features" / f"match_id={match_id}"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path / "pass_features.parquet", index=False, compression="zstd")
    return len(df)


def create_duckdb(warehouse_root):
    db_path = Path(warehouse_root) / "soccer.duckdb"
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    parquet_root = (Path(warehouse_root) / "parquet").resolve()
    views = {
        "tracking": parquet_root / "tracking/**/*.parquet",
        "events": parquet_root / "events/**/*.parquet",
        "outcome_labels": parquet_root / "outcome_labels/**/*.parquet",
        "pass_features": parquet_root / "pass_features/**/*.parquet",
    }
    optional = {
        "pass_scores": parquet_root / "pass_scores/**/*.parquet",
        "possession_scores": parquet_root / "possession_scores/**/*.parquet",
        "value_frame_scores": parquet_root / "value_frame_scores/**/*.parquet",
    }
    for name, pattern in optional.items():
        if list(parquet_root.glob(str(pattern.relative_to(parquet_root)).replace("**", "*"))):
            views[name] = pattern
    for name, pattern in views.items():
        path = str(pattern).replace("'", "''")
        con.execute(
            f"CREATE VIEW {name} AS "
            f"SELECT * FROM read_parquet('{path}', hive_partitioning=true)"
        )
    summary = {}
    for name in views:
        summary[name] = con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
    con.close()
    return db_path, summary


def _resolve_matches(match_arg=None):
    if not match_arg or match_arg in ("all", "*"):
        return MATCHES
    wanted = {m.strip() for m in match_arg.split(",")}
    return [m for m in MATCHES if m.match_id in wanted or m.match_id.rsplit("_", 1)[-1] in wanted]


def build_warehouse(root="data/warehouse", fps_tracking=25.0, match_arg="all"):
    root = Path(root)
    parquet_root = root / "parquet"
    parquet_root.mkdir(parents=True, exist_ok=True)
    for table in ["tracking", "events", "outcome_labels", "pass_features"]:
        path = parquet_root / table
        if path.exists():
            shutil.rmtree(path)

    tracking_rows = event_rows = label_rows = pass_rows = 0
    matches = _resolve_matches(match_arg)
    for spec in matches:
        for p in [spec.home_csv, spec.away_csv, spec.events_csv]:
            if not os.path.exists(p):
                raise FileNotFoundError(f"missing {p}")
        cfg, players, ball, clock = load_metrica(spec.home_csv, spec.away_csv,
                                                 start_s=0.0, end_s=None,
                                                 fps_out=fps_tracking)
        raw_frames = tracking_raw_frames(spec.home_csv, start_s=0.0, end_s=None,
                                         fps_out=fps_tracking)
        print(f"loaded {spec.match_id}: {len(ball.path)} frames @ {fps_tracking:g}fps | "
              f"{len(players)} players")
        tracking_rows += export_tracking(parquet_root, spec.match_id, cfg, players,
                                         ball, clock, raw_frames, fps_tracking)
        n_events, events = export_events(parquet_root, spec.match_id,
                                         spec.events_csv, cfg)
        event_rows += n_events
        # Outcome model works at the GNN/replay cadence.
        cfg5, players5, ball5, _ = load_metrica(spec.home_csv, spec.away_csv,
                                                start_s=0.0, end_s=None,
                                                fps_out=5.0)
        label_rows += export_outcome_labels(parquet_root, spec.match_id,
                                            spec.home_csv, spec.events_csv,
                                            cfg5, players5, ball5)
        pass_rows += export_pass_features(parquet_root, spec.match_id, cfg,
                                          players, ball, events)

    db_path, summary = create_duckdb(root)
    print(f"tracking rows: {tracking_rows:,}")
    print(f"event rows: {event_rows:,}")
    print(f"outcome label rows: {label_rows:,}")
    print(f"pass feature rows: {pass_rows:,}")
    print(f"duckdb: {db_path}")
    print(f"view counts: {summary}")
    return db_path


if __name__ == "__main__":
    a = sys.argv[1:]
    build_warehouse(root=a[0] if len(a) > 0 else "data/warehouse",
                    fps_tracking=float(a[1]) if len(a) > 1 else 25.0,
                    match_arg=a[2] if len(a) > 2 else "all")

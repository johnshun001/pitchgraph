"""Batch-measure soccer match videos with the CV tracking pipeline.

This turns a directory of MP4/MOV/MKV/etc. files into analytical tables:

    tracking/         one row per frame/entity, in pitch yards
    frame_features/   one row per frame, with ball/coverage/nearest-team proxy
    player_summary/   one row per tracked player
    match_summary/    one row per video
    video_measurements.duckdb  views over all of the above

Run a quick sample:
    python -m pitchgraph.scripts.video_batch data/cv_video data/cv_measurements --max-seconds 5 --stride 10

Run a folder of full Chelsea videos after you place them locally:
    python -m pitchgraph.scripts.video_batch data/chelsea/videos data/chelsea/video_measurements --stride 10
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .. import load_video_cv


VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def _safe_id(path: Path) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", path.stem).strip("_").lower()
    return text or "video"


def _iter_videos(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    pattern = "**/*" if recursive else "*"
    return sorted(
        p for p in input_path.glob(pattern)
        if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    )


def _velocity(pos: np.ndarray, fps: float) -> np.ndarray:
    prev = np.roll(pos, 1, axis=0)
    prev[0, :] = np.nan
    v = (pos - prev) * fps
    bad = ~np.isfinite(pos).all(axis=1) | ~np.isfinite(prev).all(axis=1)
    v[bad] = np.nan
    return v


def _zone(value: float, limit: float, names: tuple[str, str, str]) -> str:
    if not np.isfinite(value):
        return "unknown"
    if value < limit / 3:
        return names[0]
    if value < 2 * limit / 3:
        return names[1]
    return names[2]


def _write_partition(df: pd.DataFrame, root: Path, table: str, match_id: str) -> Path:
    path = root / table / f"match_id={match_id}"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    out = path / f"{table}.parquet"
    df.to_parquet(out, index=False, compression="zstd")
    return out


def _tracking_table(match_id, video_path, cfg, players, ball, clock):
    rows = []
    n = clock.n_frames
    frame_index = np.arange(n, dtype=np.int32)
    time_s = clock.time_s.astype("float32")
    period = clock.period.astype("int8")

    for p in players:
        pos = np.array(p.path, dtype=np.float32)
        visible = np.isfinite(pos).all(axis=1)
        vel = _velocity(pos, clock.fps)
        speed = np.linalg.norm(vel, axis=1)
        rows.append(pd.DataFrame({
            "match_id": match_id,
            "source_video": str(video_path),
            "period": period,
            "frame_index": frame_index,
            "time_s": time_s,
            "entity_type": "player",
            "entity_id": f"{p.team}_{p.number}",
            "team": p.team,
            "tracker_id": int(p.number),
            "x_yd": pos[:, 0],
            "y_yd": pos[:, 1],
            "vx_yd_s": vel[:, 0].astype("float32"),
            "vy_yd_s": vel[:, 1].astype("float32"),
            "speed_yd_s": speed.astype("float32"),
            "visible": visible,
            "observed": visible,
            "appearance_h": float(p.appearance[0]) if p.appearance is not None else np.nan,
            "appearance_s": float(p.appearance[1]) if p.appearance is not None else np.nan,
            "appearance_v": float(p.appearance[2]) if p.appearance is not None else np.nan,
        }))

    ball_pos = np.array(ball.path, dtype=np.float32)
    ball_vel = _velocity(ball_pos, clock.fps)
    ball_speed = np.linalg.norm(ball_vel, axis=1)
    observed = np.zeros(n, dtype=bool)
    for idx in getattr(ball, "observed_frames", []):
        if 0 <= int(idx) < n:
            observed[int(idx)] = True
    rows.append(pd.DataFrame({
        "match_id": match_id,
        "source_video": str(video_path),
        "period": period,
        "frame_index": frame_index,
        "time_s": time_s,
        "entity_type": "ball",
        "entity_id": "ball",
        "team": "ball",
        "tracker_id": -1,
        "x_yd": ball_pos[:, 0],
        "y_yd": ball_pos[:, 1],
        "vx_yd_s": ball_vel[:, 0].astype("float32"),
        "vy_yd_s": ball_vel[:, 1].astype("float32"),
        "speed_yd_s": ball_speed.astype("float32"),
        "visible": np.isfinite(ball_pos).all(axis=1),
        "observed": observed,
        "appearance_h": np.nan,
        "appearance_s": np.nan,
        "appearance_v": np.nan,
    }))

    return pd.concat(rows, ignore_index=True)


def _player_summary(match_id, players, clock):
    rows = []
    columns = [
        "match_id",
        "team",
        "tracker_id",
        "entity_id",
        "visible_frames",
        "visible_seconds",
        "visible_pct",
        "distance_yd",
        "mean_speed_yd_s",
        "p95_speed_yd_s",
        "max_speed_yd_s",
    ]
    for p in players:
        pos = np.array(p.path, dtype=np.float32)
        visible = np.isfinite(pos).all(axis=1)
        vel = _velocity(pos, clock.fps)
        speed = np.linalg.norm(vel, axis=1)
        finite_speed = speed[np.isfinite(speed)]
        rows.append({
            "match_id": match_id,
            "team": p.team,
            "tracker_id": int(p.number),
            "entity_id": f"{p.team}_{p.number}",
            "visible_frames": int(visible.sum()),
            "visible_seconds": float(visible.sum() / clock.fps) if clock.fps else 0.0,
            "visible_pct": float(visible.mean()) if len(visible) else 0.0,
            "distance_yd": float(p.distance_covered()),
            "mean_speed_yd_s": float(np.nanmean(finite_speed)) if len(finite_speed) else np.nan,
            "p95_speed_yd_s": float(np.nanpercentile(finite_speed, 95)) if len(finite_speed) else np.nan,
            "max_speed_yd_s": float(np.nanmax(finite_speed)) if len(finite_speed) else np.nan,
        })
    return pd.DataFrame(rows, columns=columns)


def _frame_features(match_id, cfg, players, ball, clock, possession_distance_yd):
    n = clock.n_frames
    ball_pos = np.array(ball.path, dtype=np.float32)
    ball_vel = _velocity(ball_pos, clock.fps)
    ball_speed = np.linalg.norm(ball_vel, axis=1)
    observed = np.zeros(n, dtype=bool)
    for idx in getattr(ball, "observed_frames", []):
        if 0 <= int(idx) < n:
            observed[int(idx)] = True

    player_pos = [(p, np.array(p.path, dtype=np.float32)) for p in players]
    rows = []
    for frame in range(n):
        bx, by = ball_pos[frame]
        nearest_team = "unknown"
        nearest_player = ""
        nearest_dist = np.nan
        visible_home = 0
        visible_away = 0
        visible_players = []
        for p, pos in player_pos:
            px, py = pos[frame]
            if not (np.isfinite(px) and np.isfinite(py)):
                continue
            visible_players.append((p, px, py))
            if p.team == "home":
                visible_home += 1
            elif p.team == "away":
                visible_away += 1

        if np.isfinite(bx) and np.isfinite(by) and visible_players:
            dists = [float(np.hypot(px - bx, py - by)) for _, px, py in visible_players]
            j = int(np.argmin(dists))
            p, _, _ = visible_players[j]
            nearest_dist = dists[j]
            nearest_team = p.team
            nearest_player = f"{p.team}_{p.number}"

        possession_team = (
            nearest_team
            if np.isfinite(nearest_dist) and nearest_dist <= possession_distance_yd
            else "unknown"
        )
        rows.append({
            "match_id": match_id,
            "period": int(clock.period[frame]),
            "frame_index": frame,
            "time_s": float(clock.time_s[frame]),
            "ball_x_yd": float(bx) if np.isfinite(bx) else np.nan,
            "ball_y_yd": float(by) if np.isfinite(by) else np.nan,
            "ball_speed_yd_s": float(ball_speed[frame]) if np.isfinite(ball_speed[frame]) else np.nan,
            "ball_observed": bool(observed[frame]),
            "visible_players": len(visible_players),
            "visible_home": visible_home,
            "visible_away": visible_away,
            "nearest_team": nearest_team,
            "nearest_player": nearest_player,
            "nearest_ball_distance_yd": nearest_dist,
            "possession_proxy_team": possession_team,
            "ball_width_third": _zone(float(bx), cfg.width_yards, ("left", "center", "right")),
            "ball_length_third": _zone(float(by), cfg.length_yards, ("low", "middle", "high")),
        })
    return pd.DataFrame(rows)


def _match_summary(match_id, video_path, cfg, players, ball, clock, player_summary, frame_features, stride, max_seconds):
    n = clock.n_frames
    possession = frame_features["possession_proxy_team"].value_counts(normalize=True)
    observed_frames = int(frame_features["ball_observed"].sum())
    finite_ball_pct = float(np.isfinite(frame_features[["ball_x_yd", "ball_y_yd"]]).all(axis=1).mean()) if n else 0.0
    return pd.DataFrame([{
        "match_id": match_id,
        "source_video": str(video_path),
        "duration_s": float(clock.time_s[-1]) if n else 0.0,
        "frames": int(n),
        "output_fps": float(clock.fps),
        "source_video_fps": float(getattr(clock, "source_video_fps", clock.fps * stride)),
        "stride": int(stride),
        "max_seconds_requested": float(max_seconds) if max_seconds is not None else np.nan,
        "pitch_length_yd": float(cfg.length_yards),
        "pitch_width_yd": float(cfg.width_yards),
        "tracked_players": int(len(players)),
        "home_tracks": int(sum(1 for p in players if p.team == "home")),
        "away_tracks": int(sum(1 for p in players if p.team == "away")),
        "mean_visible_players": float(frame_features["visible_players"].mean()) if n else 0.0,
        "ball_observed_frames": observed_frames,
        "ball_observed_pct": float(observed_frames / n) if n else 0.0,
        "ball_path_finite_pct": finite_ball_pct,
        "home_possession_proxy_pct": float(possession.get("home", 0.0)),
        "away_possession_proxy_pct": float(possession.get("away", 0.0)),
        "unknown_possession_proxy_pct": float(possession.get("unknown", 0.0)),
        "home_distance_yd": float(player_summary.loc[player_summary["team"] == "home", "distance_yd"].sum()),
        "away_distance_yd": float(player_summary.loc[player_summary["team"] == "away", "distance_yd"].sum()),
    }])


def _refresh_duckdb(out_root: Path) -> None:
    db = out_root / "video_measurements.duckdb"
    con = duckdb.connect(str(db))
    for table in ["tracking", "frame_features", "player_summary", "match_summary"]:
        pattern = str((out_root / table / "match_id=*" / f"{table}.parquet").resolve())
        con.execute(
            f"CREATE OR REPLACE VIEW video_{table} AS "
            f"SELECT * FROM read_parquet('{pattern}', hive_partitioning=true, union_by_name=true)"
        )
    con.close()


def process_video(video_path: Path, out_root: Path, args) -> pd.DataFrame:
    match_id = args.match_id or _safe_id(video_path)
    summary_path = out_root / "match_summary" / f"match_id={match_id}" / "match_summary.parquet"
    if summary_path.exists() and not args.force:
        print(f"skip existing {match_id} ({video_path})")
        return pd.read_parquet(summary_path)

    print(f"tracking {match_id}: {video_path}")
    cfg, players, ball, clock = load_video_cv(
        str(video_path),
        player_model_path=args.player_model,
        pitch_model_path=args.pitch_model,
        ball_model_path=args.ball_model,
        device=args.device,
        stride=args.stride,
        max_seconds=args.max_seconds,
        min_track_frames=args.min_track_frames,
        conf_kpt=args.conf_kpt,
        player_imgsz=args.player_imgsz,
        ball_imgsz=args.ball_imgsz,
        max_team_crops=args.max_team_crops,
        team_sample_stride=args.team_sample_stride,
        max_team_sample_frames=args.max_team_sample_frames,
        seek_sampling=args.seek_sampling,
        progress=args.progress,
    )

    tracking = _tracking_table(match_id, video_path.resolve(), cfg, players, ball, clock)
    player_summary = _player_summary(match_id, players, clock)
    frame_features = _frame_features(
        match_id, cfg, players, ball, clock,
        possession_distance_yd=args.possession_distance_yd,
    )
    match_summary = _match_summary(
        match_id, video_path.resolve(), cfg, players, ball, clock,
        player_summary, frame_features, args.stride, args.max_seconds,
    )

    _write_partition(tracking, out_root, "tracking", match_id)
    _write_partition(frame_features, out_root, "frame_features", match_id)
    _write_partition(player_summary, out_root, "player_summary", match_id)
    _write_partition(match_summary, out_root, "match_summary", match_id)

    metadata = {
        "match_id": match_id,
        "video_path": str(video_path.resolve()),
        "device": args.device,
        "player_model": args.player_model,
        "pitch_model": args.pitch_model,
        "ball_model": args.ball_model,
        "stride": args.stride,
        "max_seconds": args.max_seconds,
        "min_track_frames": args.min_track_frames,
        "conf_kpt": args.conf_kpt,
        "player_imgsz": args.player_imgsz,
        "ball_imgsz": args.ball_imgsz,
        "max_team_crops": args.max_team_crops,
        "team_sample_stride": args.team_sample_stride,
        "max_team_sample_frames": args.max_team_sample_frames,
        "seek_sampling": args.seek_sampling,
        "progress": args.progress,
        "possession_distance_yd": args.possession_distance_yd,
    }
    meta_path = out_root / "match_summary" / f"match_id={match_id}" / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")

    print(
        f"  frames={int(match_summary.frames.iloc[0])} "
        f"players={int(match_summary.tracked_players.iloc[0])} "
        f"ball_observed={match_summary.ball_observed_pct.iloc[0]:.1%}"
    )
    return match_summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Video file or directory of videos.")
    parser.add_argument("out", type=Path, help="Output warehouse directory.")
    parser.add_argument("--device", default="mps", help="YOLO device: mps, cuda, cpu.")
    parser.add_argument("--player-model", default="data/cv_models/football-player-detection.pt")
    parser.add_argument("--pitch-model", default="data/cv_models/football-pitch-detection.pt")
    parser.add_argument("--ball-model", default="data/cv_models/football-ball-detection.pt")
    parser.add_argument("--stride", type=int, default=10, help="Process every Nth source frame.")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional cap per video.")
    parser.add_argument("--recursive", action="store_true", help="Search input directory recursively.")
    parser.add_argument("--force", action="store_true", help="Reprocess videos even if outputs exist.")
    parser.add_argument("--match-id", default=None, help="Override match_id, only for one input file.")
    parser.add_argument("--min-track-frames", type=int, default=3)
    parser.add_argument("--conf-kpt", type=float, default=0.5)
    parser.add_argument("--player-imgsz", type=int, default=1280, help="YOLO image size for player detection.")
    parser.add_argument("--ball-imgsz", type=int, default=1280, help="YOLO image size for ball detection.")
    parser.add_argument("--max-team-crops", type=int, default=200, help="Maximum player crops used to fit jersey-color teams.")
    parser.add_argument("--team-sample-stride", type=int, default=30, help="Source-frame stride for team-color sampling.")
    parser.add_argument("--max-team-sample-frames", type=int, default=None, help="Optional cap on sampled frames for team-color fitting.")
    parser.add_argument("--seek-sampling", action="store_true", help="Seek directly to sampled frames instead of decoding sequentially.")
    parser.add_argument("--progress", action="store_true", help="Print CV progress while processing.")
    parser.add_argument("--possession-distance-yd", type=float, default=6.0)
    args = parser.parse_args(argv)

    if load_video_cv is None:
        raise SystemExit(
            "CV dependencies are missing. Install ultralytics, supervision, scikit-learn, "
            "and git+https://github.com/roboflow/sports.git."
        )
    if args.match_id and not args.input.is_file():
        raise SystemExit("--match-id can only be used with a single video file input.")

    videos = _iter_videos(args.input, recursive=args.recursive)
    if not videos:
        raise SystemExit(f"No video files found at {args.input}")

    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for video in videos:
        summaries.append(process_video(video, args.out, args))

    index = pd.concat(summaries, ignore_index=True)
    index.to_csv(args.out / "match_summary_index.csv", index=False)
    index.to_parquet(args.out / "match_summary_index.parquet", index=False, compression="zstd")
    _refresh_duckdb(args.out)
    print(f"wrote video warehouse -> {args.out}")
    print(f"duckdb -> {args.out / 'video_measurements.duckdb'}")


if __name__ == "__main__":
    main()

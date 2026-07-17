"""Export soccer video tracking coordinates to a flat XY file.

This is the direct, user-facing wrapper around the Roboflow `sports`-style CV
pipeline in `pitchgraph.ingest.video_cv`:

    python -m pitchgraph.scripts.video_xy input.mp4 output.csv --max-seconds 20

The output is one row per entity/frame with pitch coordinates in both meters
and yards. By default only measured rows are written: visible player detections
and observed ball detections. Use `--dense` to keep every processed frame for
every returned track, including player gaps and the forward-filled ball path.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .. import load_video_cv


YD_TO_M = 0.9144
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def _safe_id(path: Path) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", path.stem).strip("_").lower()
    return text or "video"


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _velocity(pos: np.ndarray, fps: float) -> np.ndarray:
    prev = np.roll(pos, 1, axis=0)
    prev[0, :] = np.nan
    vel = (pos - prev) * fps
    bad = ~np.isfinite(pos).all(axis=1) | ~np.isfinite(prev).all(axis=1)
    vel[bad] = np.nan
    return vel


def _frame_numbers(clock) -> np.ndarray:
    source_fps = float(getattr(clock, "source_video_fps", clock.fps))
    return np.rint(clock.time_s * source_fps).astype(np.int32)


def _axis_scales(cfg, pitch_length_m: float | None, pitch_width_m: float | None) -> tuple[float, float, float, float]:
    model_length_m = float(cfg.length_yards * YD_TO_M)
    model_width_m = float(cfg.width_yards * YD_TO_M)
    target_length_m = float(pitch_length_m) if pitch_length_m is not None else model_length_m
    target_width_m = float(pitch_width_m) if pitch_width_m is not None else model_width_m
    return target_length_m, target_width_m, target_length_m / model_length_m, target_width_m / model_width_m


def build_xy_table(
    match_id: str,
    video_path: Path,
    cfg,
    players,
    ball,
    clock,
    dense: bool,
    pitch_length_m: float | None = None,
    pitch_width_m: float | None = None,
) -> pd.DataFrame:
    """Build a flat coordinate table from `load_video_cv` output."""
    rows = []
    frame_index = np.arange(clock.n_frames, dtype=np.int32)
    source_frame = _frame_numbers(clock)
    period = clock.period.astype("int8")
    time_s = clock.time_s.astype("float32")
    _, _, length_scale, width_scale = _axis_scales(cfg, pitch_length_m, pitch_width_m)

    for player in players:
        pos_yd = np.array(player.path, dtype=np.float32)
        pos_yd[:, 0] *= width_scale
        pos_yd[:, 1] *= length_scale
        visible = np.isfinite(pos_yd).all(axis=1)
        vel_yd = _velocity(pos_yd, clock.fps)
        speed_yd = np.linalg.norm(vel_yd, axis=1)

        df = pd.DataFrame({
            "match_id": match_id,
            "source_video": str(video_path),
            "period": period,
            "frame_index": frame_index,
            "source_frame": source_frame,
            "time_s": time_s,
            "entity_type": "player",
            "entity_id": f"{player.team}_{player.number}",
            "team": player.team,
            "tracker_id": int(player.number),
            "x_m": pos_yd[:, 0] * YD_TO_M,
            "y_m": pos_yd[:, 1] * YD_TO_M,
            "x_yd": pos_yd[:, 0],
            "y_yd": pos_yd[:, 1],
            "vx_m_s": vel_yd[:, 0] * YD_TO_M,
            "vy_m_s": vel_yd[:, 1] * YD_TO_M,
            "speed_m_s": speed_yd * YD_TO_M,
            "vx_yd_s": vel_yd[:, 0],
            "vy_yd_s": vel_yd[:, 1],
            "speed_yd_s": speed_yd,
            "visible": visible,
            "observed": visible,
        })
        rows.append(df if dense else df[df["visible"]])

    ball_pos_yd = np.array(ball.path, dtype=np.float32)
    ball_pos_yd[:, 0] *= width_scale
    ball_pos_yd[:, 1] *= length_scale
    ball_vel_yd = _velocity(ball_pos_yd, clock.fps)
    ball_speed_yd = np.linalg.norm(ball_vel_yd, axis=1)
    observed = np.zeros(clock.n_frames, dtype=bool)
    for idx in getattr(ball, "observed_frames", []):
        if 0 <= int(idx) < clock.n_frames:
            observed[int(idx)] = True

    ball_df = pd.DataFrame({
        "match_id": match_id,
        "source_video": str(video_path),
        "period": period,
        "frame_index": frame_index,
        "source_frame": source_frame,
        "time_s": time_s,
        "entity_type": "ball",
        "entity_id": "ball",
        "team": "ball",
        "tracker_id": -1,
        "x_m": ball_pos_yd[:, 0] * YD_TO_M,
        "y_m": ball_pos_yd[:, 1] * YD_TO_M,
        "x_yd": ball_pos_yd[:, 0],
        "y_yd": ball_pos_yd[:, 1],
        "vx_m_s": ball_vel_yd[:, 0] * YD_TO_M,
        "vy_m_s": ball_vel_yd[:, 1] * YD_TO_M,
        "speed_m_s": ball_speed_yd * YD_TO_M,
        "vx_yd_s": ball_vel_yd[:, 0],
        "vy_yd_s": ball_vel_yd[:, 1],
        "speed_yd_s": ball_speed_yd,
        "visible": np.isfinite(ball_pos_yd).all(axis=1),
        "observed": observed,
    })
    rows.append(ball_df if dense else ball_df[ball_df["observed"]])

    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["frame_index", "entity_type", "entity_id"]).reset_index(drop=True)


def _write_table(df: pd.DataFrame, output_path: Path, fmt: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "csv":
        df.to_csv(output_path, index=False)
    elif fmt == "jsonl":
        df.to_json(output_path, orient="records", lines=True)
    elif fmt == "parquet":
        df.to_parquet(output_path, index=False, compression="zstd")
    else:
        raise ValueError(f"unsupported format: {fmt}")


def _format_from_path(path: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix in {".jsonl", ".ndjson"}:
        return "jsonl"
    if suffix == ".parquet":
        return "parquet"
    return "csv"


def _check_paths(args) -> None:
    if not args.input.exists():
        raise SystemExit(f"video not found: {args.input}")
    if not args.input.is_file() or args.input.suffix.lower() not in VIDEO_SUFFIXES:
        raise SystemExit(f"input must be a video file: {args.input}")
    for label, path in [
        ("player model", args.player_model),
        ("pitch model", args.pitch_model),
    ]:
        if not path.exists():
            raise SystemExit(f"{label} not found: {path}")
    if args.ball_model is not None and not args.ball_model.exists():
        raise SystemExit(f"ball model not found: {args.ball_model}")


def _metadata(args, match_id: str, device: str, rows: int, cfg, players, ball, clock, fmt: str) -> dict:
    observed_ball_frames = len(getattr(ball, "observed_frames", []))
    target_length_m, target_width_m, length_scale, width_scale = _axis_scales(
        cfg, args.pitch_length_m, args.pitch_width_m
    )
    return {
        "match_id": match_id,
        "source_video": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "format": fmt,
        "rows": int(rows),
        "dense": bool(args.dense),
        "device": device,
        "stride": int(args.stride),
        "max_seconds": args.max_seconds,
        "output_fps": float(clock.fps),
        "source_video_fps": float(getattr(clock, "source_video_fps", clock.fps * args.stride)),
        "frames": int(clock.n_frames),
        "pitch_length_m": target_length_m,
        "pitch_width_m": target_width_m,
        "pitch_length_yd": float(target_length_m / YD_TO_M),
        "pitch_width_yd": float(target_width_m / YD_TO_M),
        "model_pitch_length_m": float(cfg.length_yards * YD_TO_M),
        "model_pitch_width_m": float(cfg.width_yards * YD_TO_M),
        "length_scale_from_model": float(length_scale),
        "width_scale_from_model": float(width_scale),
        "tracked_players": int(len(players)),
        "ball_observed_frames": int(observed_ball_frames),
        "player_model": str(args.player_model),
        "pitch_model": str(args.pitch_model),
        "ball_model": str(args.ball_model) if args.ball_model else None,
        "player_imgsz": int(args.player_imgsz),
        "ball_imgsz": int(args.ball_imgsz),
        "seek_sampling": bool(args.seek_sampling),
        "max_team_crops": int(args.max_team_crops),
        "team_sample_stride": int(args.team_sample_stride),
        "max_team_sample_frames": args.max_team_sample_frames,
        "coordinate_notes": {
            "x": "pitch width axis from the left side of the pitchgraph view",
            "y": "pitch length axis from the low/defensive end of the pitchgraph view",
            "units": "meters and yards are both included",
        },
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input soccer video file.")
    parser.add_argument("output", type=Path, help="Output .csv, .jsonl, or .parquet path.")
    parser.add_argument("--format", choices=["csv", "jsonl", "parquet"], default=None)
    parser.add_argument("--match-id", default=None, help="Stable match id for output rows.")
    parser.add_argument("--device", default="auto", help="YOLO device: auto, cpu, mps, cuda, cuda:0.")
    parser.add_argument("--player-model", type=Path, default=Path("data/cv_models/football-player-detection.pt"))
    parser.add_argument("--pitch-model", type=Path, default=Path("data/cv_models/football-pitch-detection.pt"))
    parser.add_argument("--ball-model", type=Path, default=Path("data/cv_models/football-ball-detection.pt"))
    parser.add_argument("--stride", type=int, default=5, help="Process every Nth source frame. Lower = better track continuity (slower).")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional cap on processed video seconds.")
    parser.add_argument("--pitch-length-m", type=float, default=None, help="Rescale output to this field length in meters.")
    parser.add_argument("--pitch-width-m", type=float, default=None, help="Rescale output to this field width in meters.")
    parser.add_argument("--player-imgsz", type=int, default=1280, help="YOLO image size for player detection.")
    parser.add_argument("--ball-imgsz", type=int, default=1280, help="YOLO image size for ball detection.")
    parser.add_argument("--max-team-crops", type=int, default=80, help="Maximum player crops used to fit jersey-color teams.")
    parser.add_argument("--team-sample-stride", type=int, default=120, help="Source-frame stride for team-color sampling.")
    parser.add_argument("--max-team-sample-frames", type=int, default=20, help="Maximum sampled frames for team-color fitting.")
    parser.add_argument("--sequential-scan", dest="seek_sampling", action="store_false", help="Decode forward through the video instead of seeking to sampled frames.")
    parser.set_defaults(seek_sampling=True)
    parser.add_argument("--quiet", dest="progress", action="store_false", help="Suppress progress logging.")
    parser.set_defaults(progress=True)
    parser.add_argument("--min-track-frames", type=int, default=2)
    parser.add_argument("--conf-kpt", type=float, default=0.5)
    parser.add_argument("--dense", action="store_true", help="Keep all track/frame rows, including missing player gaps and filled ball rows.")
    parser.add_argument("--metadata", type=Path, default=None, help="Optional metadata JSON path. Defaults next to output.")
    args = parser.parse_args(argv)

    if load_video_cv is None:
        raise SystemExit(
            "CV dependencies are missing. Install ultralytics, supervision, scikit-learn, "
            "and git+https://github.com/roboflow/sports.git."
        )
    if args.stride < 1:
        raise SystemExit("--stride must be >= 1")
    if args.pitch_length_m is not None and args.pitch_length_m <= 0:
        raise SystemExit("--pitch-length-m must be positive")
    if args.pitch_width_m is not None and args.pitch_width_m <= 0:
        raise SystemExit("--pitch-width-m must be positive")
    if args.player_imgsz < 32 or args.ball_imgsz < 32:
        raise SystemExit("--player-imgsz and --ball-imgsz must be >= 32")
    if args.max_team_crops < 2:
        raise SystemExit("--max-team-crops must be >= 2")
    if args.team_sample_stride < 1:
        raise SystemExit("--team-sample-stride must be >= 1")
    if args.max_team_sample_frames is not None and args.max_team_sample_frames < 1:
        raise SystemExit("--max-team-sample-frames must be >= 1")

    _check_paths(args)
    fmt = _format_from_path(args.output, args.format)
    match_id = args.match_id or _safe_id(args.input)
    device = _resolve_device(args.device)

    print(f"tracking {args.input} -> {args.output}", flush=True)
    print(f"device={device} stride={args.stride} dense={args.dense}", flush=True)
    cfg, players, ball, clock = load_video_cv(
        str(args.input),
        player_model_path=str(args.player_model),
        pitch_model_path=str(args.pitch_model),
        ball_model_path=str(args.ball_model) if args.ball_model else None,
        device=device,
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

    xy = build_xy_table(
        match_id,
        args.input.resolve(),
        cfg,
        players,
        ball,
        clock,
        dense=args.dense,
        pitch_length_m=args.pitch_length_m,
        pitch_width_m=args.pitch_width_m,
    )
    _write_table(xy, args.output, fmt)

    metadata_path = args.metadata or args.output.with_suffix(args.output.suffix + ".metadata.json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(_metadata(args, match_id, device, len(xy), cfg, players, ball, clock, fmt), indent=2) + "\n"
    )

    print(
        f"wrote {len(xy):,} rows | players={len(players)} "
        f"frames={clock.n_frames} ball_observed={len(getattr(ball, 'observed_frames', []))}",
        flush=True,
    )
    print(f"metadata -> {metadata_path}", flush=True)


if __name__ == "__main__":
    main()

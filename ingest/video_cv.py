"""Turn a real match VIDEO into pitchgraph tracking via computer vision.

Pipeline (Roboflow `sports` soccer recipe), per processed frame:

    YOLO player model ─▶ ByteTrack (stable IDs) ─▶ team split (jersey color)
    YOLO pitch-pose model ─▶ keypoints ─▶ RANSAC homography (reused on noisy
    frames) ─▶ player/ball foot points mapped to pitch coords (cm) ─▶ yards
    ─▶ paths. Ball uses tiled (sliced) inference so the tiny ball is detectable.

Produces the same `(config, players, ball, clock)` tuple as `load_metrica`, so
everything downstream (lattice, two-layer graph, scrubber, VideoSync) just works.

CV tracks are *ragged*: a player isn't detected every frame. Paths therefore
carry NaN where a track is missing; nodes/viz skip NaN (see PlayerNode.visible).

Weights (downloaded by the README's gdown step, no API key):
    data/cv_models/football-player-detection.pt   (ball/goalkeeper/player/referee)
    data/cv_models/football-pitch-detection.pt    (32-keypoint pose model)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO

from sports.configs.soccer import SoccerPitchConfiguration

from ..config import PitchConfig
from ..nodes import PlayerNode, BallNode
from ..sync import MatchClock

CONFIG = SoccerPitchConfiguration()
CM_TO_YD = 0.01 * 1.0936133
BALL_ID, GK_ID, PLAYER_ID, REF_ID = 0, 1, 2, 3


def _video_frame_count(video_path: str) -> int:
    cap = cv2.VideoCapture(video_path)
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()


def _seek_frames(video_path: str, frame_indices):
    cap = cv2.VideoCapture(video_path)
    try:
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
            if ok:
                yield int(frame_idx), frame
    finally:
        cap.release()


def _sequential_sample_frames(video_path: str, stride: int, cap_frames: int | None):
    for frame_idx, frame in enumerate(sv.get_video_frames_generator(video_path)):
        if cap_frames is not None and frame_idx >= cap_frames:
            break
        if frame_idx % stride == 0:
            yield frame_idx, frame


def _sampled_frames(video_path: str, stride: int, cap_frames: int | None, seek_sampling: bool):
    if seek_sampling:
        total_frames = _video_frame_count(video_path)
        stop = cap_frames if cap_frames is not None else total_frames
        if total_frames:
            stop = min(stop, total_frames)
        if stop:
            return _seek_frames(video_path, range(0, int(stop), stride))
    return _sequential_sample_frames(video_path, stride, cap_frames)


def _team_classifier(crops):
    """Lightweight, dependency-free home/away split: KMeans(2) on jersey color.

    (Roboflow's TeamClassifier uses SigLIP+UMAP for higher accuracy; this avoids
    those heavy deps. Swap in if you need robustness to similar kits.)
    """
    import cv2
    from sklearn.cluster import KMeans

    def feat(crop):
        h = crop[: max(1, crop.shape[0] // 2)]          # upper half = jersey
        hsv = cv2.cvtColor(cv2.resize(h, (16, 16)), cv2.COLOR_BGR2HSV)
        return hsv.reshape(-1, 3).mean(axis=0)

    X = np.array([feat(c) for c in crops])
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
    return km, feat


def _transform(m, pts):
    """Apply a 3x3 homography to Nx2 points (replaces ViewTransformer.transform_points)."""
    if len(pts) == 0:
        return pts
    rp = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(rp, m).reshape(-1, 2)


def _fit_homography(src_px, dst_cm, vi_w, vi_h, reproj_cm=300.0, min_inliers=6):
    """Robust pixel->pitch homography. Returns the 3x3 matrix or None.

    Unlike ViewTransformer's plain least-squares solve, this uses RANSAC so a
    single mis-detected pitch keypoint can't drag the whole mapping off, then
    gates on inlier count, keypoint span (degeneracy), and median reprojection
    error (a numerically-valid-but-wrong transform).
    """
    if len(src_px) < min_inliers:
        return None
    m, mask = cv2.findHomography(src_px, dst_cm, cv2.RANSAC, reproj_cm)
    if m is None or mask is None:
        return None
    inl = mask.ravel().astype(bool)
    if int(inl.sum()) < min_inliers:
        return None
    sp = src_px[inl]
    # inlier keypoints must still span a real chunk of frame, else the
    # homography squeezes everything into a blob
    if np.ptp(sp[:, 0]) / vi_w <= 0.25 or np.ptp(sp[:, 1]) / vi_h <= 0.12:
        return None
    err = np.linalg.norm(_transform(m, sp) - dst_cm[inl], axis=1)
    if np.median(err) > reproj_cm:
        return None
    return m


def load_video_cv(video_path: str,
                  player_model_path: str = "data/cv_models/football-player-detection.pt",
                  pitch_model_path: str = "data/cv_models/football-pitch-detection.pt",
                  ball_model_path: str | None = "data/cv_models/football-ball-detection.pt",
                  device: str = "mps", stride: int = 5, max_seconds: float | None = None,
                  min_track_frames: int = 3, conf_kpt: float = 0.5,
                  player_imgsz: int = 1280, ball_imgsz: int = 1280,
                  max_team_crops: int = 200, team_sample_stride: int = 30,
                  max_team_sample_frames: int | None = None,
                  homography_reproj_cm: float = 300.0, max_stale_frames: int = 8,
                  ball_slice: bool = True, ball_slice_wh: tuple = (640, 640),
                  seek_sampling: bool = False, progress: bool = False):
    """Run CV tracking over `video_path` and return (config, players, ball, clock).

    `stride` downsamples the native fps (out_fps = video_fps / stride). `max_seconds`
    caps how much of the clip is processed (handy on CPU/MPS).
    """
    vi = sv.VideoInfo.from_video_path(video_path)
    out_fps = vi.fps / stride
    cap_frames = None if max_seconds is None else int(max_seconds * vi.fps)

    players_model = YOLO(player_model_path).to(device)
    pitch_model = YOLO(pitch_model_path).to(device)
    ball_model = None
    if ball_model_path and Path(ball_model_path).exists():
        ball_model = YOLO(ball_model_path).to(device)

    # the ball is tiny + fast; one pass over the full frame misses it constantly.
    # InferenceSlicer runs the detector on overlapping tiles (SAHI-style) so the
    # ball is large relative to each tile. Slicing is expensive (one forward pass
    # per tile), so we use it only as a *fallback* when the cheap full-frame pass
    # finds nothing (see the ball block below), and run each tile at an imgsz
    # matched to the tile (no wasteful upscaling).
    ball_slicer = None
    if ball_model is not None and ball_slice:
        slice_imgsz = min(ball_imgsz, max(ball_slice_wh))
        def _ball_cb(image_slice):
            r = ball_model(image_slice, imgsz=slice_imgsz, verbose=False)[0]
            return sv.Detections.from_ultralytics(r)
        ball_slicer = sv.InferenceSlicer(callback=_ball_cb, slice_wh=ball_slice_wh)

    # pass 1: fit the team color model on sampled player crops
    crops = []
    team_frames_seen = 0
    for _, frame in _sampled_frames(video_path, team_sample_stride, cap_frames, seek_sampling):
        team_frames_seen += 1
        det = sv.Detections.from_ultralytics(players_model(frame, imgsz=player_imgsz, verbose=False)[0])
        pl = det[det.class_id == PLAYER_ID]
        crops += [sv.crop_image(frame, b) for b in pl.xyxy]
        if len(crops) >= max_team_crops:
            break
        if max_team_sample_frames is not None and team_frames_seen >= max_team_sample_frames:
            break
    if len(crops) < 2:
        km, feat = None, None
    else:
        km, feat = _team_classifier(crops)
    if progress:
        print(f"team crops={len(crops)} sample_frames={team_frames_seen}", flush=True)
    if not crops and progress:
        print("warning: no player crops found for team colors; player teams will be unknown", flush=True)
    if not crops and not seek_sampling:
        raise RuntimeError(
            "No player detections found while fitting team colors. "
            "Try a different video window, lower model confidence upstream, or verify the video path."
        )

    # pass 2: track + locate, frame by frame
    tracker = sv.ByteTrack(minimum_consecutive_frames=min_track_frames)
    out_frames = 0
    tracks: dict[int, dict] = {}      # tracker_id -> {"team":Counter, "xy":{out_idx:(x,y)}}
    ball_xy: dict[int, tuple] = {}    # out_idx -> (x,y) yards
    times, periods = [], []
    # pitch bounds (yards) for rejecting bad homography extrapolations
    L_yd = CONFIG.length * CM_TO_YD
    W_yd = CONFIG.width * CM_TO_YD
    vi_w, vi_h = vi.width, vi.height
    last_m = None      # last good homography, reused on noisy frames
    stale = 0          # consecutive frames the reused homography has survived

    for fi, frame in _sampled_frames(video_path, stride, cap_frames, seek_sampling):
        oi = out_frames
        out_frames += 1
        times.append(fi / vi.fps)
        periods.append(1)
        if progress and (oi == 0 or oi % 25 == 0):
            print(f"processed frame_index={oi} source_frame={fi} time_s={fi / vi.fps:.1f}", flush=True)

        # homography from pitch keypoints (RANSAC-robust)
        m = None
        kp = sv.KeyPoints.from_ultralytics(pitch_model(frame, verbose=False)[0])
        if len(kp.xy):
            pts = kp.xy[0]
            kc = getattr(kp, "keypoint_confidence", None)
            if kc is None:
                kc = kp.confidence
            conf = kc[0] if kc is not None else np.ones(len(pts))
            mask = (conf > conf_kpt) & (pts[:, 0] > 1) & (pts[:, 1] > 1)
            src_pts = pts[mask].astype(np.float32)
            dst_pts = np.array(CONFIG.vertices)[mask].astype(np.float32)
            m = _fit_homography(src_pts, dst_pts, vi_w, vi_h, homography_reproj_cm)

        if m is not None:
            last_m, stale = m, 0
        elif last_m is not None and stale < max_stale_frames:
            # keypoints noisy this frame, but detection still works: reuse the
            # last good homography instead of dropping the frame (avoids NaN gaps).
            m, stale = last_m, stale + 1
        else:
            continue                  # no usable homography (and stale) -> skip frame

        det = sv.Detections.from_ultralytics(players_model(frame, imgsz=player_imgsz, verbose=False)[0])
        det = tracker.update_with_detections(det)

        # players + goalkeepers -> pitch coords, with team label
        pl = det[(det.class_id == PLAYER_ID) | (det.class_id == GK_ID)]
        if len(pl):
            foot = pl.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            pitch_cm = _transform(m, foot)
            for tid, (cx, cy), b in zip(pl.tracker_id, pitch_cm, pl.xyxy):
                x_yd = cy * CM_TO_YD            # pitch width  -> our x
                y_yd = cx * CM_TO_YD            # pitch length -> our y
                margin = 3.0                     # small tolerance (yd)
                if not (-margin <= x_yd <= W_yd + margin and -margin <= y_yd <= L_yd + margin):
                    continue                     # bad homography extrapolation -> drop
                t = tracks.setdefault(
                    int(tid),
                    {"team": [0, 0], "xy": {}, "appearance_sum": np.zeros(3), "appearance_n": 0},
                )
                t["xy"][oi] = (float(np.clip(x_yd, 0, W_yd)), float(np.clip(y_yd, 0, L_yd)))
                if km is not None and feat is not None:
                    appearance = feat(sv.crop_image(frame, b))
                    t["team"][int(km.predict(appearance[None])[0])] += 1
                    t["appearance_sum"] += appearance
                    t["appearance_n"] += 1

        # ball. Prefer the dedicated ball detector when available; fall back to
        # the multi-class player model for old setups.
        if ball_model is not None:
            bd = sv.Detections.from_ultralytics(
                ball_model(frame, imgsz=ball_imgsz, verbose=False)[0]
            )
            if len(bd) == 0 and ball_slicer is not None:
                bd = ball_slicer(frame)          # fallback: tile only when the cheap pass misses
        else:
            bd = det[det.class_id == BALL_ID]
        if len(bd):
            if bd.confidence is not None:
                best = int(np.nanargmax(bd.confidence))
            else:
                best = 0
            bfoot = bd.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)[best:best + 1]
            bcm = _transform(m, bfoot)[0]
            ball_xy[oi] = (bcm[1] * CM_TO_YD, bcm[0] * CM_TO_YD)

    # assemble pitchgraph objects
    length_yd = round(CONFIG.length * CM_TO_YD, 2)
    width_yd = round(CONFIG.width * CM_TO_YD, 2)
    cfg = PitchConfig(length_yards=length_yd, width_yards=width_yd, ball_inches=9.0)
    n = out_frames

    players = []
    for tid, t in tracks.items():
        if len(t["xy"]) < min_track_frames:
            continue
        if sum(t["team"]) == 0:
            team = "unknown"
        else:
            team = "home" if t["team"][0] >= t["team"][1] else "away"
        path = [t["xy"].get(i, (np.nan, np.nan)) for i in range(n)]
        appearance = (
            tuple((t["appearance_sum"] / t["appearance_n"]).astype(float))
            if t.get("appearance_n", 0) else None
        )
        players.append(PlayerNode(team=team, number=int(tid), path=path, appearance=appearance))

    bx = pd.Series([ball_xy.get(i, (np.nan, np.nan))[0] for i in range(n)]).ffill().bfill()
    by = pd.Series([ball_xy.get(i, (np.nan, np.nan))[1] for i in range(n)]).ffill().bfill()
    ball = BallNode(path=list(zip(bx.tolist(), by.tolist())))
    ball.observed_frames = np.array(sorted(ball_xy.keys()), dtype=np.int32)

    clock = MatchClock(time_s=np.array(times), period=np.array(periods, dtype=int),
                       fps=out_fps)
    clock.source_video_fps = vi.fps
    clock.source_frame_stride = stride
    return cfg, players, ball, clock

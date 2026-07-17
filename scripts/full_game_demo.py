"""Fast full-game tracking playback.

This is the practical "from 0 to the end of the game" renderer. It uses OpenCV
instead of matplotlib so writing tens of thousands of frames is reasonable.

    python -m pitchgraph.scripts.full_game_demo full_game_0_to_end.mp4 0 end 5 30

Args: out_mp4, start_s, end_s|end, tracking_fps_out, video_fps.
The tracking is sampled at `tracking_fps_out`; the MP4 is encoded at
`video_fps`, so the default 5 Hz tracking at 30 fps plays 6x faster than real
time while preserving every sampled tracking frame.
"""

from __future__ import annotations

import math
import os
import sys

import cv2
import numpy as np

from .. import load_metrica
from ..ml.dataset import build_arrays

HOME = "data/metrica/Sample_Game_2_Home.csv"
AWAY = "data/metrica/Sample_Game_2_Away.csv"

BG = (23, 17, 14)
LINE = (150, 150, 150)
WHITE = (245, 245, 245)
BALL = (0, 220, 255)
HOME_COLOR = (20, 255, 57)
AWAY_COLOR = (48, 59, 255)


def _to_px(x, y, cfg, margin, pitch_w, pitch_h):
    px = int(round(margin + (x / cfg.width_yards) * pitch_w))
    py = int(round(margin + (1.0 - y / cfg.length_yards) * pitch_h))
    return px, py


def _draw_pitch(img, cfg, margin, pitch_w, pitch_h):
    left, top = margin, margin
    right, bottom = margin + pitch_w, margin + pitch_h
    cv2.rectangle(img, (left, top), (right, bottom), LINE, 2, cv2.LINE_AA)

    def line(x1, y1, x2, y2, color=LINE, thickness=2):
        cv2.line(img, _to_px(x1, y1, cfg, margin, pitch_w, pitch_h),
                 _to_px(x2, y2, cfg, margin, pitch_w, pitch_h),
                 color, thickness, cv2.LINE_AA)

    W, L = cfg.width_yards, cfg.length_yards
    line(0, L / 2, W, L / 2)
    cx, cy = _to_px(W / 2, L / 2, cfg, margin, pitch_w, pitch_h)
    r = int(round((10.0 / L) * pitch_h))
    cv2.circle(img, (cx, cy), r, LINE, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 3, LINE, -1, cv2.LINE_AA)

    pa_w, pa_d = 44.0, 18.0
    ga_w, ga_d = 20.0, 6.0
    for y0, sign in [(0.0, 1.0), (L, -1.0)]:
        for box_w, box_d in [(pa_w, pa_d), (ga_w, ga_d)]:
            x0 = (W - box_w) / 2
            x1 = x0 + box_w
            ya = y0
            yb = y0 + sign * box_d
            p0 = _to_px(x0, ya, cfg, margin, pitch_w, pitch_h)
            p1 = _to_px(x1, yb, cfg, margin, pitch_w, pitch_h)
            cv2.rectangle(img, (min(p0[0], p1[0]), min(p0[1], p1[1])),
                          (max(p0[0], p1[0]), max(p0[1], p1[1])),
                          LINE, 2, cv2.LINE_AA)
        spot = _to_px(W / 2, y0 + sign * 12.0, cfg, margin, pitch_w, pitch_h)
        cv2.circle(img, spot, 3, LINE, -1, cv2.LINE_AA)


def _draw_frame(pos, team, is_ball, cfg, clock, frame, size=(700, 1000),
                trail=12):
    width, height = size
    img = np.full((height, width, 3), BG, dtype=np.uint8)
    margin = 55
    pitch_h = height - 2 * margin - 30
    pitch_w = int(round(pitch_h * cfg.width_yards / cfg.length_yards))
    x_margin = (width - pitch_w) // 2
    _draw_pitch(img, cfg, x_margin, pitch_w, pitch_h)

    title = f"{clock.label(frame)}   frame {frame}/{len(clock.time_s) - 1}"
    cv2.putText(img, title, (x_margin, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                WHITE, 1, cv2.LINE_AA)

    bi = int(np.where(is_ball)[0][0])
    lo = max(0, frame - trail)
    trail_pts = []
    for f in range(lo, frame + 1):
        if np.isfinite(pos[f, bi]).all():
            trail_pts.append(_to_px(pos[f, bi, 0], pos[f, bi, 1], cfg,
                                    x_margin, pitch_w, pitch_h))
    for a, b in zip(trail_pts, trail_pts[1:]):
        cv2.line(img, a, b, (210, 210, 210), 2, cv2.LINE_AA)

    for n in range(pos.shape[1]):
        if is_ball[n] or not np.isfinite(pos[frame, n]).all():
            continue
        color = HOME_COLOR if team[n] == 0 else AWAY_COLOR
        p = _to_px(pos[frame, n, 0], pos[frame, n, 1], cfg,
                   x_margin, pitch_w, pitch_h)
        cv2.circle(img, p, 8, color, -1, cv2.LINE_AA)
        cv2.circle(img, p, 9, WHITE, 1, cv2.LINE_AA)

    if np.isfinite(pos[frame, bi]).all():
        p = _to_px(pos[frame, bi, 0], pos[frame, bi, 1], cfg,
                   x_margin, pitch_w, pitch_h)
        cv2.circle(img, p, 6, BALL, -1, cv2.LINE_AA)
        cv2.circle(img, p, 7, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def render_full_game(out="full_game_0_to_end.mp4", start_s=0.0, end_s=None,
                     tracking_fps_out=5.0, video_fps=30.0):
    if not (os.path.exists(HOME) and os.path.exists(AWAY)):
        raise FileNotFoundError("Metrica tracking CSVs missing")
    cfg, players, ball, clock = load_metrica(HOME, AWAY, start_s=start_s,
                                             end_s=end_s,
                                             fps_out=tracking_fps_out)
    pos, team, is_ball = build_arrays(players, ball)
    size = (700, 1000)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out, fourcc, float(video_fps), size)
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {out}")

    T = pos.shape[0]
    print(f"rendering {T} frames: {clock.label(0)} -> {clock.label(T - 1)}")
    print(f"tracking fps {tracking_fps_out:g}, video fps {video_fps:g}, "
          f"playback speed {video_fps / tracking_fps_out:.1f}x")
    for frame in range(T):
        writer.write(_draw_frame(pos, team, is_ball, cfg, clock, frame,
                                 size=size))
        if frame and frame % 2500 == 0:
            print(f"  wrote {frame}/{T - 1}")
    writer.release()
    print(f"saved -> {out}")
    return out


def _parse_end(s):
    if s.lower() in {"end", "none", "full"}:
        return None
    return float(s)


if __name__ == "__main__":
    a = sys.argv[1:]
    render_full_game(out=a[0] if len(a) > 0 else "full_game_0_to_end.mp4",
                     start_s=float(a[1]) if len(a) > 1 else 0.0,
                     end_s=_parse_end(a[2]) if len(a) > 2 else None,
                     tracking_fps_out=float(a[3]) if len(a) > 3 else 5.0,
                     video_fps=float(a[4]) if len(a) > 4 else 30.0)

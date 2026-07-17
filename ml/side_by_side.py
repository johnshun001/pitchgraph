"""Side-by-side replay: real broadcast frame | graph reconstruction.

    python -m pitchgraph.ml.side_by_side data/cv_video/2e57b9_0.mp4 out.mp4 --max-seconds 20

Left  = the actual video frame.
Right = a vertical-pitch graph of the players + ball at that frame.

With closed-loop ghosting (default), the right panel shows a FULL set of players,
not just the handful the camera caught:
  - OBSERVED players (solid) come straight from CV tracking;
  - GHOST players (hollow) are unobserved tracks carried forward and advanced by
    the trained GNN's prediction, re-anchored the instant they're observed again,
    and dropped after `--ghost-age` frames with no sighting.
The panel title reports observed vs ghost counts so the honesty stays visible.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import torch
from PIL import Image

from .. import MultiLayerPitchGraph, VerticalPitchView
from ..viz import TEAM_COLORS
from ..ingest.video_cv import load_video_cv
from .dataset import build_arrays
from .predict import load_model, _predict, _physics_clamp


def closed_loop_fill(model, pos, team, is_ball, cfg, device="cpu",
                     max_ghost_age=10, fps=5.0):
    """Fill unobserved players each frame with carried + GNN-advanced positions.

    Returns filled[T,N,2], ghost_mask[T,N] (carried, not observed), alive[T,N].
    """
    T, N, _ = pos.shape
    dt = 1.0 / fps
    cur_p = np.full((N, 2), np.nan)
    cur_v = np.zeros((N, 2))
    prev_v = np.zeros((N, 2))
    age = np.full(N, 1e9)
    filled = np.full((T, N, 2), np.nan)
    ghost = np.zeros((T, N), bool)
    alive = np.zeros((T, N), bool)

    for t in range(T):
        obs = np.isfinite(pos[t]).all(1)
        for n in np.where(obs)[0]:
            if age[n] <= 3 and np.isfinite(cur_p[n]).all():
                prev_v[n] = cur_v[n]; cur_v[n] = pos[t, n] - cur_p[n]
            cur_p[n] = pos[t, n]; age[n] = 0

        al = obs | (age < max_ghost_age)
        idx = np.where(al & np.isfinite(cur_p).all(1))[0]
        if model is not None and len(idx) >= 4:
            dv, _, _ = _predict(
                model, torch.tensor(cur_p[idx], dtype=torch.float),
                torch.tensor(cur_v[idx], dtype=torch.float),
                torch.tensor((cur_v - prev_v)[idx], dtype=torch.float),
                torch.tensor(team[idx]), torch.tensor(is_ball[idx]), cfg, device)
            dv = _physics_clamp(dv, cur_v[idx], is_ball[idx], dt)
            for j, n in enumerate(idx):
                if not obs[n]:                      # advance ghosts only
                    prev_v[n] = cur_v[n]; cur_v[n] = dv[j]
                    cur_p[n] = cur_p[n] + dv[j]; age[n] += 1
        else:
            for n in np.where(al & ~obs)[0]:
                cur_p[n] = cur_p[n] + cur_v[n]; age[n] += 1

        filled[t] = np.where(al[:, None], cur_p, np.nan)
        ghost[t] = al & ~obs
        alive[t] = al
    return filled, ghost, alive


def _track_or_cache(video, stride, max_seconds, device, min_track_frames=1):
    """Run CV tracking once and cache (pos, team, is_ball, cfg); reload after.

    The CV pass is the slow part (~12 min for 5 min of video); caching lets us
    iterate on smoothing/rendering in seconds.
    """
    key = f"{os.path.abspath(video)}_{stride}_{max_seconds}_mtf{min_track_frames}"
    digest = hashlib.md5(key.encode()).hexdigest()[:10]
    path = os.path.join("data/ml/cache", f"track_{digest}.pt")
    if os.path.exists(path):
        b = torch.load(path, weights_only=False)
        print(f"loaded cached tracking {path} ({b['pos'].shape[0]} frames)")
        from ..config import PitchConfig
        return PitchConfig(**b["cfg"]), b["pos"], b["team"], b["is_ball"], b["fps"]
    cfg, players, ball, clock = load_video_cv(video, device=device, stride=stride,
                                              max_seconds=max_seconds,
                                              min_track_frames=min_track_frames)
    pos, team, is_ball = build_arrays(players, ball)
    os.makedirs("data/ml/cache", exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "pos": pos, "team": team,
                "is_ball": is_ball, "fps": clock.fps}, path)
    print(f"tracked {len(players)} players over {pos.shape[0]} frames -> cached {path}")
    return cfg, pos, team, is_ball, clock.fps


def ema_smooth(filled, alpha=0.5):
    """Temporal EMA per node (skips NaN gaps) so dots glide instead of jitter."""
    out = filled.copy()
    T, N, _ = filled.shape
    for n in range(N):
        prev = None
        for t in range(T):
            x = filled[t, n]
            if not np.isfinite(x).all():
                prev = None; continue
            prev = x if prev is None else alpha * x + (1 - alpha) * prev
            out[t, n] = prev
    return out


def dedupe_cap(filled, ghost, alive, team, is_ball, merge_dist=2.5, per_team=11):
    """Per frame: drop duplicate/overlapping tracks and cap at 11 per team.

    min_track_frames=1 yields many churned IDs (duplicates of the same player);
    without this they pile up as overlapping ghosts (>22 dots). We keep observed
    players first, then the nearest-unique ghosts, so the panel holds a clean ~22.
    """
    T, N, _ = filled.shape
    show = np.zeros((T, N), bool)
    for t in range(T):
        for tm in (0, 1):
            cand = [n for n in range(N) if (not is_ball[n]) and team[n] == tm
                    and alive[t, n] and np.isfinite(filled[t, n]).all()]
            # observed before ghost (real evidence wins ties)
            cand.sort(key=lambda n: ghost[t, n])
            kept = []
            for n in cand:
                p = filled[t, n]
                if any(np.linalg.norm(p - filled[t, k]) < merge_dist for k in kept):
                    continue
                kept.append(n)
                if len(kept) >= per_team:
                    break
            for n in kept:
                show[t, n] = True
        for n in np.where(is_ball)[0]:
            if alive[t, n] and np.isfinite(filled[t, n]).all():
                show[t, n] = True
    return show


def _panel(view, ax, fig, filled_t, ghost_t, alive_t, team, is_ball, title):
    for a in view._artists:
        try:
            a.remove()
        except Exception:
            pass
    view._artists.clear()
    for n in np.where(alive_t)[0]:
        x, y = filled_t[n]
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        if is_ball[n]:
            view._artists.append(view._scatter(ax, x, y, s=60, color="white",
                                               edgecolors="black", zorder=6))
            continue
        col = TEAM_COLORS["home" if team[n] == 0 else "away"]
        if ghost_t[n]:                              # carried by GNN -> hollow
            view._artists.append(view._scatter(ax, x, y, s=150, facecolors="none",
                                               edgecolors=col, linewidths=1.6,
                                               alpha=0.7, zorder=4))
        else:                                       # observed -> solid
            view._artists.append(view._scatter(ax, x, y, s=150, color=col,
                                               edgecolors="white", zorder=5))
    view._title.set_text(title)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), dpi=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build(video, out_mp4, stride=5, max_seconds=20.0, device="mps", fps_out=5.0,
          ghost=True, ghost_age=10, model_path="data/ml/model.pt", smooth=0.5,
          min_track_frames=1):
    cfg, pos, team, is_ball, fps_out = _track_or_cache(video, stride, max_seconds,
                                                       device, min_track_frames)
    n = pos.shape[0]

    model = None
    if ghost and os.path.exists(model_path):
        # GNN fill is tiny (<=23 nodes/frame) -> run on CPU; keep CV on `device`.
        model, _ = load_model(model_path, device="cpu")
        filled, gmask, alive = closed_loop_fill(model, pos, team, is_ball, cfg,
                                                device="cpu", max_ghost_age=ghost_age,
                                                fps=fps_out)
        print("closed-loop ghosting ON (GNN fills unobserved players)")
    else:
        filled = pos
        gmask = np.zeros((n, pos.shape[1]), bool)
        alive = np.isfinite(pos).all(2)

    if smooth and smooth > 0:
        filled = ema_smooth(filled, alpha=smooth)
        print(f"temporal EMA smoothing on (alpha={smooth})")

    # dedupe churned/duplicate tracks and cap at 11/team -> clean ~22
    alive = dedupe_cap(filled, gmask, alive, team, is_ball)

    # evaluation stats: observed vs ghost players per frame (after dedupe/cap)
    obs_pf = (alive & ~gmask & ~is_ball).sum(1)
    gh_pf = (gmask & ~is_ball).sum(1)
    stats = {"frames": int(n), "fps": float(fps_out),
             "mean_observed": float(obs_pf.mean()), "max_observed": int(obs_pf.max()),
             "mean_ghost": float(gh_pf.mean()),
             "mean_total_shown": float((obs_pf + gh_pf).mean()),
             "frames_with_ge8_shown": int(((obs_pf + gh_pf) >= 8).sum())}
    with open(out_mp4.rsplit(".", 1)[0] + "_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[stats] mean shown {stats['mean_total_shown']:.1f}/22 "
          f"(obs {stats['mean_observed']:.1f} + ghost {stats['mean_ghost']:.1f}), "
          f">=8 shown in {stats['frames_with_ge8_shown']}/{n} frames")

    view = VerticalPitchView(MultiLayerPitchGraph(cfg), cfg)
    import matplotlib
    matplotlib.use("Agg")
    fig, ax = view._draw_pitch(figsize=(6, 8))

    cap = cv2.VideoCapture(video)
    frames_dir = out_mp4.rsplit(".", 1)[0] + "_frames"
    os.makedirs(frames_dir, exist_ok=True)

    for oi in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, oi * stride)
        ok, bgr = cap.read()
        if not ok:
            break
        left = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        obs_ct = int((alive[oi] & ~gmask[oi] & ~is_ball).sum())
        gh_ct = int((gmask[oi] & ~is_ball).sum())
        title = f"reconstruction  observed {obs_ct}  +ghost {gh_ct}"
        right = _panel(view, ax, fig, filled[oi], gmask[oi], alive[oi],
                       team, is_ball, title)

        h = 720
        left = left.resize((int(left.width * h / left.height), h))
        right = right.resize((int(right.width * h / right.height), h))
        canvas = Image.new("RGB", (left.width + right.width, h), (14, 17, 23))
        canvas.paste(left, (0, 0)); canvas.paste(right, (left.width, 0))
        canvas.save(os.path.join(frames_dir, f"f_{oi:04d}.png"))
    cap.release()

    print("encoding mp4…")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(int(fps_out)),
         "-i", os.path.join(frames_dir, "f_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", out_mp4], check=True)
    print(f"saved -> {out_mp4}")
    return out_mp4


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("out_mp4")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--max-seconds", type=float, default=20.0)
    p.add_argument("--device", default="mps")
    p.add_argument("--fps-out", type=float, default=5.0)
    p.add_argument("--no-ghost", action="store_true")
    p.add_argument("--ghost-age", type=int, default=10)
    p.add_argument("--smooth", type=float, default=0.5)
    p.add_argument("--min-track-frames", type=int, default=1)
    a = p.parse_args(sys.argv[1:])
    build(a.video, a.out_mp4, stride=a.stride, max_seconds=a.max_seconds,
          device=a.device, fps_out=a.fps_out, ghost=not a.no_ghost,
          ghost_age=a.ghost_age, smooth=a.smooth,
          min_track_frames=a.min_track_frames)

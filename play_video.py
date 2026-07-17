"""Real game synced playback from a VIDEO, via the CV pipeline.

    python -m pitchgraph.play_video                         # default sample clip, 8s
    python -m pitchgraph.play_video out.gif my_clip.mp4 8 5 # video, seconds, stride

Args: out_gif, video_path, max_seconds, stride (all optional).
Requires the gdown'd weights in data/cv_models/ (see README).
"""

from __future__ import annotations

import os
import sys

from . import load_video_cv, MultiLayerPitchGraph, VerticalPitchView, VideoSync

DEFAULT_VIDEO = "data/cv_video/2e57b9_0.mp4"


def main(out=None, video=DEFAULT_VIDEO, max_seconds=8.0, stride=3, device="mps"):
    if load_video_cv is None:
        sys.exit("CV deps missing — pip install ultralytics supervision, and "
                 "'git+https://github.com/roboflow/sports.git'.")
    if not os.path.exists(video):
        sys.exit(f"video not found: {video}")

    print(f"running CV on {video} (first {max_seconds}s, stride {stride}) on {device}…")
    cfg, players, ball, clock = load_video_cv(
        video, device=device, stride=stride, max_seconds=max_seconds)
    print(cfg.summary())
    print(f"tracked {len(players)} players | {clock.n_frames} frames @ {clock.fps:.1f}fps")
    print(f"clock: {clock.label(0)} -> {clock.label(clock.n_frames - 1)}")

    g = MultiLayerPitchGraph(cfg)
    for p in players:
        g.add_player(p)
    g.set_ball(ball)

    vs = VideoSync(clock, offset_s=0.0)
    print(f"VideoSync ready: video t=2.0s -> frame {vs.video_to_frame(2.0)}")

    view = VerticalPitchView(g, cfg, clock=clock)
    if out:
        from matplotlib.animation import PillowWriter
        view.animate().save(out, writer=PillowWriter(fps=int(clock.fps)))
        print(f"saved -> {out}")
    return view


if __name__ == "__main__":
    a = sys.argv[1:]
    main(out=a[0] if len(a) > 0 else None,
         video=a[1] if len(a) > 1 else DEFAULT_VIDEO,
         max_seconds=float(a[2]) if len(a) > 2 else 8.0,
         stride=int(a[3]) if len(a) > 3 else 3)

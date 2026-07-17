"""Real game synced playback from Metrica open tracking data.

    python -m pitchgraph.play_match                      # stats only
    python -m pitchgraph.play_match match.gif 0 60 5     # render [0,60]s at 5fps

Args: out_gif, start_s, end_s, fps_out (all optional).
"""

from __future__ import annotations

import os
import sys

from . import load_metrica, MultiLayerPitchGraph, VerticalPitchView, VideoSync

HOME = "data/metrica/Sample_Game_2_Home.csv"
AWAY = "data/metrica/Sample_Game_2_Away.csv"


def main(out=None, start_s=0.0, end_s=60.0, fps_out=5.0):
    if not (os.path.exists(HOME) and os.path.exists(AWAY)):
        sys.exit("Metrica CSVs missing — see README 'Real game synced playback'.")

    cfg, players, ball, clock = load_metrica(HOME, AWAY, start_s=start_s,
                                             end_s=end_s, fps_out=fps_out)
    print(cfg.summary())
    print(f"window [{start_s},{end_s}]s | {len(players)} players | "
          f"{clock.n_frames} frames @ {clock.fps}fps")
    print(f"clock: {clock.label(0)} -> {clock.label(clock.n_frames - 1)}")

    g = MultiLayerPitchGraph(cfg)
    for p in players:
        g.add_player(p)
    g.set_ball(ball)

    vs = VideoSync(clock, offset_s=0.0)
    mid = (start_s + end_s) / 2
    print(f"VideoSync: video t={mid:.0f}s -> frame {vs.video_to_frame(mid)} "
          f"({clock.label(vs.video_to_frame(mid))})")

    view = VerticalPitchView(g, cfg, clock=clock)
    if out:
        from matplotlib.animation import PillowWriter
        anim = view.animate()
        anim.save(out, writer=PillowWriter(fps=int(fps_out)))
        print(f"saved -> {out}")
    return view


if __name__ == "__main__":
    a = sys.argv[1:]
    main(out=a[0] if len(a) > 0 else None,
         start_s=float(a[1]) if len(a) > 1 else 0.0,
         end_s=float(a[2]) if len(a) > 2 else 60.0,
         fps_out=float(a[3]) if len(a) > 3 else 5.0)

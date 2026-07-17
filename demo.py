"""End-to-end smoke test / demo. Run: python -m pitchgraph.demo"""

from __future__ import annotations

from . import (MultiLayerPitchGraph, synthetic_sequence, VerticalPitchView)


def main(save: str | None = None):
    g = MultiLayerPitchGraph()
    print(g.cfg.summary())

    players, ball = synthetic_sequence(g.cfg, n_frames=60)
    for p in players:
        g.add_player(p)
    g.set_ball(ball)
    print(f"frames={g.n_frames}  players={len(g.players)}")

    # one frame as a graph
    snap = g.snapshot(frame=30, neighborhood=1)
    print(f"snapshot@30: {snap.number_of_nodes()} nodes, "
          f"{snap.number_of_edges()} edges")
    far = max(g.players, key=lambda p: p.distance_covered())
    print(f"most distance covered: {far.node_id} = "
          f"{far.distance_covered():.1f} yd")

    anim = VerticalPitchView(g).animate(show_grid=True)
    if save:
        anim.save(save, writer="pillow", fps=12)
        print(f"saved -> {save}")
    return anim


if __name__ == "__main__":
    import sys
    main(save=sys.argv[1] if len(sys.argv) > 1 else None)

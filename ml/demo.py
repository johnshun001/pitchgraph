"""Capstone: ingest -> recreate -> anticipate (multimodal) -> learned best move.

    python -m pitchgraph.ml.demo best_move.png

Loads the trained GNN, trains the threat-value model, then prints:
  - anticipation error at frame t,
  - GNN rollout reconstruction error,
  - a value-based best-move recommendation (with validation of the value model),
and saves an annotated frame + a recreate animation.
"""

from __future__ import annotations

import sys
import numpy as np

from .. import load_metrica, MultiLayerPitchGraph, VerticalPitchView
from .dataset import build_arrays
from .predict import load_model, anticipate, rollout, sample_futures
from . import value as V

HOME = "data/metrica/Sample_Game_2_Home.csv"
AWAY = "data/metrica/Sample_Game_2_Away.csv"


def _stable_subset(pos, is_ball, center, horizon):
    """Pick a nearby frame and node subset with finite tracks for model rollout."""
    T = pos.shape[0]
    candidates = sorted(range(2, T - horizon - 1), key=lambda t: abs(t - center))
    for t in candidates:
        block = pos[t - 2:t + horizon + 1]
        valid = np.isfinite(block).all(axis=(0, 2))
        if valid.sum() >= 6 and valid[is_ball].any():
            return t, np.where(valid)[0]
    raise ValueError("could not find a stable visible frame for demo rollout")


def main(out_png=None, start_s=0.0, end_s=300.0, device="cpu"):
    model, cfg = load_model(device=device)
    _, players, ball, clock = load_metrica(HOME, AWAY, start_s=start_s,
                                           end_s=end_s, fps_out=5.0)
    pos, team, is_ball = build_arrays(players, ball)
    H = 15
    T = pos.shape[0]
    t, idx = _stable_subset(pos, is_ball, T // 2, H)
    pos_model = pos[:, idx]
    team_model = team[idx]
    is_ball_model = is_ball[idx]
    print(f"ingested: {pos.shape[1]} nodes, {T} frames @ {clock.fps}fps")
    if len(idx) != pos.shape[1]:
        print(f"using {len(idx)} visible stable nodes for model rollout at frame {t}")

    # 1) ANTICIPATE
    pred_next = anticipate(model, pos_model, team_model, is_ball_model, cfg, t, device)
    err = np.linalg.norm(pred_next - pos_model[t + 1], axis=1)
    print(f"\n[anticipate @ {t}] next-step error {err[~is_ball_model].mean():.3f} yd (players)")

    # 2) RECREATE
    traj = rollout(model, pos_model, team_model, is_ball_model, cfg, t, H, device)
    recon = np.linalg.norm(traj[1:] - pos_model[t + 1:t + 1 + H], axis=2)[:, ~is_ball_model]
    print(f"[recreate] rollout {H}-step error: "
          f"{recon[0].mean():.2f} -> {recon[-1].mean():.2f} yd")

    # 3) BEST MOVE via learned value (event-grounded shot probability when available)
    vm = V.train_value(players, ball, cfg, H=15, device=device)
    poss = V.possessing_team(pos_model, t, team_model, is_ball_model)
    d = np.linalg.norm(pos_model[t] - pos_model[t, np.where(is_ball_model)[0][0]], axis=1)
    d[is_ball_model] = np.inf; d[team_model != poss] = np.inf
    node = int(np.nanargmin(d))
    rec = V.recommend_best_move(model, vm, pos_model, team_model, is_ball_model, cfg, t, node, device)
    b = rec["best"]
    print(f"\n[best move] {rec['team']} player node {node} at "
          f"({rec['here'][0]:.1f},{rec['here'][1]:.1f}) yd")
    if rec["value_unit"] == "prob":
        now = rec["now"]
        print(f"  current shot prob next 3s {now['shot_prob']:.3f} | "
              f"retention {now['retention_prob']:.3f} | next event "
              f"{now['next_event']} ({now['next_event_prob']:.2f})")
        print(f"  RECOMMEND heading {b['dir_deg']}deg -> shot prob {b['value']:.3f} "
              f"(gain {b['gain']:.3f})")
    else:
        print(f"  current threat value {rec['value_now']} (exp. ball progress, yd)")
        print(f"  RECOMMEND heading {b['dir_deg']}deg -> value {b['value']} "
              f"(gain {b['gain']} yd)")

    if out_png:
        _render(out_png, players, ball, cfg, clock, t, rec, model, pos_model,
                team_model, is_ball_model, device)
        print(f"\nsaved -> {out_png} and {out_png.rsplit('.',1)[0]}_recreate.gif")
    return rec


def _render(path, players, ball, cfg, clock, t, rec, model, pos, team, is_ball, device):
    import matplotlib; matplotlib.use("Agg")
    from matplotlib.animation import PillowWriter, FuncAnimation
    from ..viz import TEAM_COLORS

    g = MultiLayerPitchGraph(cfg)
    for p in players: g.add_player(p)
    g.set_ball(ball)
    view = VerticalPitchView(g, cfg, clock=clock)
    fig, ax = view._draw_pitch(); view.render_frame(ax, t)

    # multimodal future fan for the chosen player
    futs = sample_futures(model, pos, team, is_ball, cfg, t, k=6, device=device)
    node = rec["player_node"]
    for s in range(futs.shape[0]):
        fx, fy = view._xy(*futs[s, node])
        ax.scatter([fx], [fy], s=40, color="#FFD700", alpha=0.5, zorder=6)
    # best-move arrow
    here, nxt = rec["here"], rec["best"]["next"]
    view._arrow(ax, here[0], here[1], (nxt[0]-here[0])*3, (nxt[1]-here[1])*3, "#FFFFFF")
    if rec["value_unit"] == "prob":
        title = (f"{clock.label(t)}  shot next 3s {rec['now']['shot_prob']:.2f}  "
                 f"best {rec['best']['dir_deg']}deg gain {rec['best']['gain']:.3f}  "
                 "gold=multimodal futures")
    else:
        title = (f"{clock.label(t)}  best move {rec['best']['dir_deg']}deg "
                 f"(gain {rec['best']['gain']}yd)  gold=multimodal futures")
    ax.set_title(title, color="white", fontsize=8)
    fig.savefig(path, facecolor=fig.get_facecolor(), dpi=90)

    # recreate animation — ghost path: committed MDN + physics so players move
    # with momentum (no gliding toward the averaged mean), kept on the pitch.
    traj = rollout(model, pos, team, is_ball, cfg, t, 15, device,
                   mode="committed", physics=True, bounds=True, fps=5.0)
    arts = []
    def color(n): return "white" if is_ball[n] else TEAM_COLORS["home" if team[n]==0 else "away"]
    def update(h):
        for a in arts: a.remove()
        arts.clear()
        for n in range(pos.shape[1]):
            axr, ayr = view._xy(*pos[t+h, n])
            arts.append(ax.scatter([axr],[ayr], s=80, color=color(n), zorder=4))
            px, py = view._xy(*traj[h, n])
            arts.append(ax.scatter([px],[py], s=150, facecolors="none",
                                   edgecolors=color(n), linewidths=1.5, zorder=5))
        view._title.set_text(f"recreate {clock.label(t+h)} (solid=real, hollow=committed MDN) {h}/15")
        return arts
    FuncAnimation(fig, update, frames=16, interval=200, blit=False).save(
        path.rsplit(".",1)[0]+"_recreate.gif", writer=PillowWriter(fps=5))


if __name__ == "__main__":
    main(out_png=sys.argv[1] if len(sys.argv) > 1 else None)

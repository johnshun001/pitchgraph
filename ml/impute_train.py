"""Train + evaluate the recurrent graph imputer against the freeze baseline.

    python -m pitchgraph.ml.impute_train --epochs 15 --device cpu

Data: the stitched SoccerTrack match (all-22 GNSS truth), occluded by the
calibrated broadcast camera. Train on short windows (each starts from a full-
pitch fix, then the camera hides players); evaluate as one long causal rollout
over a held-out time span, bucketing ghost error by how long each player has
been off camera — the same buckets the freeze/linear baseline reports, so the
comparison is apples-to-apples.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .impute_model import RecurrentGraphImputer
from .occlusion import CameraConfig, calibrate_half_len, visible_mask
from .soccertrack_match import load_match

_BUCKETS_S = [(0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 1e9)]


def _flips(pos, W, L):
    """(name, flipped_pos) pitch-symmetry augmentations of pos[T,N,2]."""
    out = [("id", pos)]
    fw = pos.copy(); fw[..., 0] = W - fw[..., 0]; out.append(("flipW", fw))
    fl = pos.copy(); fl[..., 1] = L - fl[..., 1]; out.append(("flipL", fl))
    return out


def _age_since_seen(vis: np.ndarray) -> np.ndarray:
    """[T,N] frames since each node was last visible (0 when visible now)."""
    T, N = vis.shape
    age = np.zeros((T, N))
    for t in range(1, T):
        age[t] = np.where(vis[t], 0.0, age[t - 1] + 1.0)
    return age


def make_windows(pos, vis, team, is_ball, W, L, length, stride, augment):
    """List of (truth[T,N,2], vis[T,N]) windows over players only (drop ball)."""
    pl = ~is_ball
    pos_p, vis_p, team_p = pos[:, pl], vis[:, pl], team[pl]
    ball_p = np.zeros(pl.sum(), bool)
    variants = _flips(pos_p, W, L) if augment else [("id", pos_p)]
    wins = []
    for _, pv in variants:
        # vis is geometry-derived; recompute on flipped coords for consistency
        v_full = vis_p  # flips are pitch symmetries of the camera -> mask invariant
        for s in range(0, pos_p.shape[0] - length, stride):
            wins.append((pv[s:s + length], v_full[s:s + length]))
    return wins, team_p, ball_p


def evaluate(model, truth, vis, team, is_ball, W, L, fps, device):
    """One causal rollout over the span; ghost error (yd) bucketed by age."""
    model.eval()
    with torch.no_grad():
        tr = torch.tensor(truth, dtype=torch.float, device=device)
        vs = torch.tensor(vis, device=device)
        tm = torch.tensor(team, device=device)
        ib = torch.tensor(is_ball, device=device)
        belief, _, _ = model(tr, vs, tm, ib, W, L)
    belief = belief.cpu().numpy()
    err = np.linalg.norm(belief - truth, axis=2)          # [T,N]
    age = _age_since_seen(vis)
    dt = 1.0 / fps
    hidden = (~vis) & (~is_ball)[None, :]
    # exclude frame 0 (full fix) and never-yet-seen handled by age>0
    hidden[0] = False
    out, ages_s, errs = {}, age[hidden] * dt, err[hidden]
    out["overall_mean_yd"] = round(float(errs.mean()), 3) if errs.size else float("nan")
    out["n_hidden_frames"] = int(errs.size)
    by = {}
    for lo, hi in _BUCKETS_S:
        m = (ages_s >= lo) & (ages_s < hi)
        if m.any():
            label = f"{lo:g}-{hi:g}s" if hi < 1e9 else f"{lo:g}s+"
            by[label] = {"mean_yd": round(float(errs[m].mean()), 3), "n": int(m.sum())}
    out["by_age"] = by
    return out


def main(epochs=15, device="cpu", length=40, stride=5, lr=1.5e-3,
         use_memory=True, augment=True, seed=0, val_frac=0.2,
         max_windows_per_epoch=400):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    cfg, pos, team, is_ball, fps = load_match(fps_out=10)
    W, L = cfg.width_yards, cfg.length_yards
    cam = calibrate_half_len(pos, is_ball, target_fraction=0.48)
    vis = visible_mask(pos, is_ball, cam)
    T = pos.shape[0]
    n_val = int(T * val_frac)
    tr_pos, tr_vis = pos[:T - n_val], vis[:T - n_val]
    va_pos, va_vis = pos[T - n_val:], vis[T - n_val:]
    print(f"match T={T} fps={fps:.1f} pitch {W:.0f}x{L:.0f}yd "
          f"camera half_len={cam.half_len:.1f}yd | train {T-n_val} val {n_val}")

    wins, team_p, ball_p = make_windows(tr_pos, tr_vis, team, is_ball, W, L,
                                        length, stride, augment)
    print(f"{len(wins)} training windows (len={length}, stride={stride}, aug={augment})")

    model = RecurrentGraphImputer(fps=fps, use_memory=use_memory).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tm_t = torch.tensor(team_p, device=dev)
    ib_t = torch.tensor(ball_p, device=dev)

    for ep in range(1, epochs + 1):
        model.train()
        idx = rng.permutation(len(wins))[:max_windows_per_epoch]
        tot, nb = 0.0, 0
        for j in idx:
            truth_w, vis_w = wins[j]
            tr = torch.tensor(truth_w, dtype=torch.float, device=dev)
            vw = torch.tensor(vis_w, device=dev)
            opt.zero_grad()
            _, loss, nh = model(tr, vw, tm_t, ib_t, W, L)
            if nh == 0:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss); nb += 1
        sched.step()
        if ep == 1 or ep % 3 == 0 or ep == epochs:
            rmse = (tot / max(nb, 1)) ** 0.5
            print(f"epoch {ep:2d} | train MSE {tot/max(nb,1):.3f} (RMSE {rmse:.2f}yd) "
                  f"| lr {sched.get_last_lr()[0]:.2e}")

    # ---- eval vs freeze baseline on the held-out span (players only) ----
    pl = ~is_ball
    res = evaluate(model, va_pos[:, pl], va_vis[:, pl], team[pl],
                   np.zeros(pl.sum(), bool), W, L, fps, dev)
    base = json.load(open("data/ml/baseline_impute.json")) \
        if _exists("data/ml/baseline_impute.json") else None
    print("\n=== IMPUTER eval (held-out span; yards, lower better) ===")
    print(json.dumps(res, indent=2))
    if base:
        fb = base["freeze"]["overall_mean_yd"]
        print(f"\nfreeze baseline overall: {fb} yd  ->  imputer: "
              f"{res['overall_mean_yd']} yd  "
              f"({100*(fb-res['overall_mean_yd'])/fb:+.1f}% vs freeze)")

    torch.save({"state_dict": model.state_dict(), "use_memory": use_memory,
                "fps": fps, "W": W, "L": L, "half_len": cam.half_len},
               "data/ml/impute_model.pt")
    print("\nsaved -> data/ml/impute_model.pt")
    return model, res


def team_p_full(team, is_ball):
    return team[~is_ball]


def ball_p_full(is_ball):
    return np.zeros((~is_ball).sum(), bool)


def _exists(p):
    import os
    return os.path.exists(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--length", type=int, default=40)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--max-windows", type=int, default=400)
    a = ap.parse_args()
    main(epochs=a.epochs, device=a.device, length=a.length, stride=a.stride,
         use_memory=not a.no_memory, augment=not a.no_augment,
         max_windows_per_epoch=a.max_windows)

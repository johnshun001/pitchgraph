"""Train the attention TrajectoryGNN and record everything.

    python -m pitchgraph.ml.train 0 600 20 cpu     # start_s end_s epochs device

Losses combined:
  - single-step SmoothL1 on (vx,vy)          (sharp 1-step)
  - MDN negative log-likelihood              (multimodal futures)
  - multi-step rollout position loss          (anti-drift; trains anticipation)

Outputs data/ml/model.pt + data/ml/numbers.csv, then prints the eval harness
(GNN vs constant-velocity / constant-accel baselines at 1s/2s/4s).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from .. import load_metrica
from .dataset import make_samples, make_sequences
from .features import node_features, edge_features, knn_index
from .model import (HierarchicalTwoLayerGNN, TrajectoryGNN, turn_penalty,
                    IS_BALL_IDX, VEL_SLICE)
from .eval import evaluate

HOME = "data/metrica/Sample_Game_2_Home.csv"
AWAY = "data/metrica/Sample_Game_2_Away.csv"
CACHE_DIR = "data/ml/cache"


def build_or_load_dataset(players, ball, cfg, start_s, end_s, fps_out,
                          augment, stride, use_cache=True):
    """Build (samples, seqs) once and cache to disk; reload in seconds after.

    The dataset build is the slow part (tens of thousands of graphs), so we key
    a cache on every parameter that changes its contents and skip rebuilds.
    """
    key = f"{start_s}_{end_s}_{fps_out}_aug{int(augment)}_str{stride}"
    digest = hashlib.md5(key.encode()).hexdigest()[:10]
    path = os.path.join(CACHE_DIR, f"ds_{digest}.pt")
    if use_cache and os.path.exists(path):
        t0 = time.time()
        blob = torch.load(path, weights_only=False)
        print(f"loaded cached dataset {path} in {time.time()-t0:.1f}s "
              f"({len(blob['samples'])} graphs)")
        return blob["samples"], blob["seqs"]

    t0 = time.time()
    samples = make_samples(players, ball, cfg, augment=augment, stride=stride)
    seqs = make_sequences(players, ball, cfg, length=5, augment=False, stride=stride)
    print(f"built dataset in {time.time()-t0:.1f}s ({len(samples)} graphs)")
    if use_cache:
        os.makedirs(CACHE_DIR, exist_ok=True)
        torch.save({"samples": samples, "seqs": seqs}, path)
        print(f"cached -> {path}")
    return samples, seqs


def _rollout_loss(model, seq, device, steps):
    """Differentiable multi-step position error for one stable-membership window."""
    pos = seq["pos"].to(device)            # [L+2, n, 2]
    team = seq["team"].to(device); ib = seq["is_ball"].to(device)
    p = pos[1].clone()
    v = pos[1] - pos[0]
    a = torch.zeros_like(v)
    loss = 0.0
    for h in range(steps):
        ei = knn_index(p.detach(), seq["k"]).to(device)
        x = node_features(p, v, a, team, ib, model_cfg)
        ea = edge_features(p, v, team, ei)
        dv = model.predict_mean(x, ei, ea)
        a = dv - v
        v = dv
        p = p + dv
        loss = loss + ((p - pos[2 + h]) ** 2).sum(-1).mean()
    return loss / steps


def make_model(model_type="single", fps=5.0):
    if model_type in ("two_layer", "hierarchical"):
        return HierarchicalTwoLayerGNN(fps=fps)
    if model_type in ("single", "gnn"):
        return TrajectoryGNN(fps=fps)
    raise ValueError(f"unknown model type: {model_type}")


def main(start_s=0.0, end_s=600.0, epochs=20, device="cpu", fps_out=5.0,
         augment=True, model_type="single", stride=1, batch_size=256,
         num_workers=0, use_cache=True):
    global model_cfg
    cfg, players, ball, clock = load_metrica(HOME, AWAY, start_s=start_s,
                                             end_s=end_s, fps_out=fps_out)
    model_cfg = cfg
    dev = torch.device(device)

    samples, seqs = build_or_load_dataset(players, ball, cfg, start_s, end_s,
                                          fps_out, augment, stride, use_cache)
    n_tr = int(0.8 * len(samples))
    train_dl = DataLoader(samples[:n_tr], batch_size=batch_size, shuffle=True,
                          num_workers=num_workers,
                          persistent_workers=num_workers > 0)
    print(f"window [{start_s},{end_s}]s | {len(samples)} frame-graphs "
          f"(aug={augment}, stride={stride}) | {len(seqs)} rollout windows "
          f"| batch {batch_size} workers {num_workers}")

    model = make_model(model_type, fps=fps_out).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    huber = torch.nn.SmoothL1Loss()
    rng = np.random.default_rng(0)

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for batch in train_dl:
            batch = batch.to(dev)
            opt.zero_grad()
            mean, mdn, _ = model(batch.x, batch.edge_index, batch.edge_attr,
                                 batch=getattr(batch, "batch", None))
            loss = huber(mean, batch.y) + 0.3 * model.mdn_nll(mdn, batch.y)
            if getattr(model, "head_space", "velocity") == "accel":
                # turn-inertia regularizer: shape smooth, momentum-consistent
                # turns so the head doesn't just lean on the hard clamp.
                is_ball = batch.x[:, IS_BALL_IDX] > 0.5
                loss = loss + 0.1 * turn_penalty(batch.x[:, VEL_SLICE], mean,
                                                 is_ball, model.fps)
            loss.backward(); opt.step()
            tot += loss.item() * batch.num_graphs
        # multi-step rollout loss on a sampled subset (keeps it affordable)
        if seqs:
            sub = rng.choice(len(seqs), size=min(64, len(seqs)), replace=False)
            for j in sub:
                opt.zero_grad()
                rl = 0.05 * _rollout_loss(model, seqs[j], dev, steps=5)
                rl.backward(); opt.step()
        sched.step()
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"epoch {ep:2d} | single-step loss {tot/n_tr:.4f} | lr {sched.get_last_lr()[0]:.2e}")

    os.makedirs("data/ml", exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": cfg.__dict__,
                "model_type": model_type,
                "head_space": getattr(model, "head_space", "velocity"),
                "integrate": getattr(model, "integrate", False),
                "fps": getattr(model, "fps", fps_out)},
               "data/ml/model.pt")
    _dump_numbers(model, samples, dev, "data/ml/numbers.csv")
    print("\nsaved -> data/ml/model.pt , data/ml/numbers.csv\n")
    print("=== EVAL (yards; lower is better) ===")
    evaluate(model, players, ball, cfg, device=device,
             model_name="two-layer GNN" if model_type == "two_layer" else "GNN")
    return model


def _dump_numbers(model, samples, dev, path):
    import csv
    model.eval()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "node", "kind", "team", "pred_vx", "pred_vy",
                    "true_vx", "true_vy", "step_err_yd",
                    *[f"emb{i}" for i in range(64)]])
        with torch.no_grad():
            for d in samples:
                dd = d.to(dev)
                mean, _, emb = model(dd.x, dd.edge_index, dd.edge_attr)
                mean, emb = mean.cpu().numpy(), emb.cpu().numpy()
                y = d.y.cpu().numpy()
                team = d.team.cpu().numpy(); ib = d.is_ball.cpu().numpy()
                for n in range(mean.shape[0]):
                    err = float(np.linalg.norm(mean[n] - y[n]))
                    w.writerow([getattr(d, "frame", -1), n,
                                "ball" if ib[n] else "player", int(team[n]),
                                round(float(mean[n, 0]), 4), round(float(mean[n, 1]), 4),
                                round(float(y[n, 0]), 4), round(float(y[n, 1]), 4),
                                round(err, 4),
                                *[round(float(e), 4) for e in emb[n]]])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("start_s", nargs="?", type=float, default=0.0)
    p.add_argument("end_s", nargs="?", type=float, default=600.0)
    p.add_argument("epochs", nargs="?", type=int, default=20)
    p.add_argument("device", nargs="?", default="cpu")
    p.add_argument("augment", nargs="?", default="true")
    p.add_argument("--model", choices=["single", "two_layer"], default="single")
    p.add_argument("--fps-out", type=float, default=5.0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args(sys.argv[1:])
    main(start_s=args.start_s,
         end_s=args.end_s,
         epochs=args.epochs,
         device=args.device,
         fps_out=args.fps_out,
         augment=args.augment.lower() not in ("0", "false", "no"),
         model_type=args.model,
         stride=args.stride,
         batch_size=args.batch_size,
         num_workers=args.num_workers,
         use_cache=not args.no_cache)

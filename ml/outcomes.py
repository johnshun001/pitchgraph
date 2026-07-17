"""Outcome prediction from Metrica events aligned to tracking frames.

The trajectory model learns movement from tracking alone. This module adds the
event-supervised layer: next event type, shot within a short horizon, and whether
the possession is retained. The value model can use the shot probability as an
outcome-grounded xT-style state value.
"""

from __future__ import annotations

import os
import sys
import urllib.request

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .. import load_metrica
from ..config import PitchConfig
from .dataset import build_arrays
from . import value as V

HOME = "data/metrica/Sample_Game_2_Home.csv"
AWAY = "data/metrica/Sample_Game_2_Away.csv"
EVENTS = "data/metrica/Sample_Game_2_Events.csv"
EVENTS_URL = (
    "https://raw.githubusercontent.com/metrica-sports/sample-data/master/"
    "data/Sample_Game_2/Sample_Game_2_RawEventsData.csv"
)

OUTCOME_DIM = 18
TEAM_TO_ID = {"Home": 0, "Away": 1}
ID_TO_TEAM = {0: "Home", 1: "Away"}
LOST_TYPES = {"BALL LOST", "BALL OUT"}
OPP_GAIN_TYPES = {"PASS", "SHOT", "RECOVERY", "SET PIECE"}


def ensure_events(path=EVENTS, url=EVENTS_URL):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def tracking_raw_frames(home_csv=HOME, start_s=0.0, end_s=None,
                        fps_out=5.0, raw_fps=25.0):
    df = pd.read_csv(home_csv, skiprows=3, header=None, usecols=[0, 1, 2],
                     names=["Period", "Frame", "Time"])
    step = max(1, int(round(raw_fps / fps_out)))
    t = df["Time"].to_numpy()
    mask = t >= start_s
    if end_s is not None:
        mask &= t <= end_s
    idx = np.where(mask)[0][::step]
    return df["Frame"].to_numpy()[idx]


def load_events(path=EVENTS):
    ensure_events(path)
    events = pd.read_csv(path)
    required = {"Team", "Type", "Subtype", "Start Frame"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"event file missing columns: {sorted(missing)}")
    return events


def align_events(events: pd.DataFrame, raw_frames: np.ndarray):
    """Attach `sample_frame`, the nearest downsampled tracking index."""
    ev = events.copy()
    starts = ev["Start Frame"].to_numpy(dtype=float)
    right = np.searchsorted(raw_frames, starts)
    right = np.clip(right, 0, len(raw_frames) - 1)
    left = np.clip(right - 1, 0, len(raw_frames) - 1)
    use_left = np.abs(raw_frames[left] - starts) <= np.abs(raw_frames[right] - starts)
    sample = np.where(use_left, left, right)
    ev["sample_frame"] = sample.astype(int)
    ev["team_id"] = ev["Team"].map(TEAM_TO_ID).astype("Int64")
    ev = ev.dropna(subset=["team_id"]).copy()
    ev["team_id"] = ev["team_id"].astype(int)
    return ev.sort_values(["sample_frame", "Start Frame"]).reset_index(drop=True)


def _finite_mask(p):
    return np.isfinite(p).all(axis=1)


def outcome_state_features(p, v, team, is_ball, sign, cfg: PitchConfig, poss):
    """Robust value-style state vector used by the outcome heads."""
    valid = _finite_mask(p)
    bi = int(np.where(is_ball)[0][0])
    W, L = cfg.width_yards, cfg.length_yards
    bx, by = p[bi]
    bv = v[bi] if np.isfinite(v[bi]).all() else np.zeros(2)
    goal_y = L if sign > 0 else 0.0

    pmask = (team == poss) & ~is_ball & valid
    omask = (team == (1 - poss)) & ~is_ball & valid
    pc = p[pmask]
    oc = p[omask]

    def signed_y(y):
        return (y / L) if sign > 0 else ((L - y) / L)

    if len(pc):
        pd = np.linalg.norm(pc - p[bi], axis=1)
        pcx = float(np.mean(pc[:, 0]) / W)
        pcy = float(signed_y(np.mean(pc[:, 1])))
        dball = float(np.mean(pd) / L)
        nearest_tm = float(np.min(pd) / L)
        support = float((pd < 10.0).mean())
        ahead = float((np.array([signed_y(y) for y in pc[:, 1]]) > signed_y(by)).mean())
    else:
        pcx, pcy, dball, nearest_tm, support, ahead = 0.5, 0.5, 1.0, 1.0, 0.0, 0.0

    if len(oc):
        od = np.linalg.norm(oc - p[bi], axis=1)
        ocy = float(signed_y(np.mean(oc[:, 1])))
        nearest_opp = float(np.min(od) / L)
        pressure = float((od < 5.0).sum() / max(1, len(oc)))
    else:
        ocy, nearest_opp, pressure = 0.5, 1.0, 0.0

    dist_goal = np.linalg.norm(np.array([bx - W / 2.0, by - goal_y])) / L
    centrality = abs(bx - W / 2.0) / (W / 2.0)
    speed = np.linalg.norm(bv)
    return np.array([
        bx / W,
        signed_y(by),
        by / L,
        bv[0] / 5.0,
        (bv[1] * sign) / 5.0,
        speed / 5.0,
        dist_goal,
        centrality,
        pcx,
        pcy,
        ocy,
        dball,
        nearest_tm,
        nearest_opp,
        pressure,
        support,
        ahead,
        1.0 if poss == 0 else 0.0,
    ], dtype=np.float32)


def _challenge_lost(window, poss):
    if window.empty:
        return False
    typ = window["Type"].astype(str)
    sub = window["Subtype"].fillna("").astype(str)
    tid = window["team_id"].to_numpy()
    own_lost = ((tid == poss) & typ.isin(LOST_TYPES).to_numpy()).any()
    opp_event = ((tid != poss) & typ.isin(OPP_GAIN_TYPES).to_numpy()).any()
    opp_won = ((tid != poss) & (typ == "CHALLENGE").to_numpy() &
               sub.str.contains("WON", na=False).to_numpy()).any()
    return bool(own_lost or opp_event or opp_won)


def build_outcome_data(players, ball, cfg, events, horizon_s=3.0, fps=5.0):
    pos, team, is_ball = build_arrays(players, ball)
    dirs = V.infer_attack_dirs(pos, team, is_ball)
    H = max(1, int(round(horizon_s * fps)))

    event_frames = events["sample_frame"].to_numpy(dtype=int)
    event_types = events["Type"].fillna("UNKNOWN").astype(str).to_numpy()
    type_names = sorted(pd.Series(event_types).unique().tolist())
    type_to_idx = {name: i for i, name in enumerate(type_names)}

    X, y_event, y_shot, y_retained, frames = [], [], [], [], []
    T = pos.shape[0]
    for t in range(2, T - H - 1):
        bi = int(np.where(is_ball)[0][0])
        if not (np.isfinite(pos[t, bi]).all() and np.isfinite(pos[t - 1, bi]).all()):
            continue
        poss = V.possessing_team(pos, t, team, is_ball)
        sign = dirs[poss]
        v = pos[t] - pos[t - 1]

        j0 = np.searchsorted(event_frames, t, side="right")
        j1 = np.searchsorted(event_frames, t + H, side="right")
        if j0 >= len(events):
            continue
        window = events.iloc[j0:j1]
        next_type = event_types[j0]

        shot = ((window["Type"].astype(str) == "SHOT") &
                (window["team_id"] == poss)).any()
        future_poss = V.possessing_team(pos, t + H, team, is_ball)
        retained = (future_poss == poss) and not _challenge_lost(window, poss)

        X.append(outcome_state_features(pos[t], v, team, is_ball, sign, cfg, poss))
        y_event.append(type_to_idx[next_type])
        y_shot.append(float(shot))
        y_retained.append(float(retained))
        frames.append(t)

    return {
        "X": np.asarray(X, dtype=np.float32),
        "next_event": np.asarray(y_event, dtype=np.int64),
        "shot": np.asarray(y_shot, dtype=np.float32),
        "retained": np.asarray(y_retained, dtype=np.float32),
        "frames": np.asarray(frames, dtype=np.int64),
        "type_names": type_names,
        "dirs": dirs,
        "H": H,
        "horizon_s": horizon_s,
    }


class OutcomeNet(nn.Module):
    def __init__(self, in_dim=OUTCOME_DIM, n_types=8, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.next_event = nn.Linear(hidden, n_types)
        self.shot = nn.Linear(hidden, 1)
        self.retained = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.next_event(h), self.shot(h).squeeze(-1), self.retained(h).squeeze(-1)


def _auc(y, score):
    y = np.asarray(y).astype(bool)
    score = np.asarray(score)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y.astype(int), score))
    except Exception:
        order = np.argsort(score)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(score) + 1)
        pos_ranks = ranks[y].sum()
        n_pos, n_neg = y.sum(), (~y).sum()
        return float((pos_ranks - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _best_threshold(y, score):
    grid = np.linspace(0.05, 0.95, 91)
    acc = [((score >= th) == y).mean() for th in grid]
    return float(grid[int(np.argmax(acc))])


def _split(y_shot, val_frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    pos = np.where(y_shot > 0.5)[0]
    neg = np.where(y_shot <= 0.5)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    vp = max(1, int(round(len(pos) * val_frac))) if len(pos) else 0
    vn = max(1, int(round(len(neg) * val_frac))) if len(neg) else 0
    val = np.concatenate([pos[:vp], neg[:vn]])
    train = np.concatenate([pos[vp:], neg[vn:]])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def train_outcome_model(data, epochs=160, device="cpu", seed=0):
    X = data["X"]
    if len(X) < 100:
        raise ValueError("not enough outcome frames to train")
    tr, va = _split(data["shot"], seed=seed)
    dev = torch.device(device)
    Xt = torch.tensor(X[tr], device=dev)
    Xv = torch.tensor(X[va], device=dev)
    mu = Xt.mean(dim=0)
    sd = Xt.std(dim=0).clamp_min(1e-6)

    y_event_t = torch.tensor(data["next_event"][tr], device=dev)
    y_shot_t = torch.tensor(data["shot"][tr], device=dev)
    y_ret_t = torch.tensor(data["retained"][tr], device=dev)
    y_event_v = data["next_event"][va]
    y_shot_v = data["shot"][va]
    y_ret_v = data["retained"][va].astype(bool)

    n_types = len(data["type_names"])
    model = OutcomeNet(n_types=n_types).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)

    n_pos = y_shot_t.sum().clamp_min(1.0)
    n_neg = (len(y_shot_t) - y_shot_t.sum()).clamp_min(1.0)
    shot_loss = nn.BCEWithLogitsLoss(pos_weight=n_neg / n_pos)
    ret_pos = y_ret_t.sum().clamp_min(1.0)
    ret_neg = (len(y_ret_t) - y_ret_t.sum()).clamp_min(1.0)
    ret_loss = nn.BCEWithLogitsLoss(pos_weight=ret_neg / ret_pos)
    ce = nn.CrossEntropyLoss()

    Xtn = (Xt - mu) / sd
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        ev_logit, shot_logit, ret_logit = model(Xtn)
        loss = (0.2 * ce(ev_logit, y_event_t) +
                2.0 * shot_loss(shot_logit, y_shot_t) +
                ret_loss(ret_logit, y_ret_t))
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        ev_logit_t, shot_logit_t, ret_logit_t = model(Xtn)
        ev_logit, shot_logit, ret_logit = model((Xv - mu) / sd)
        shot_score_t = torch.sigmoid(shot_logit_t).cpu().numpy()
        ret_score_t = torch.sigmoid(ret_logit_t).cpu().numpy()
        shot_score = torch.sigmoid(shot_logit).cpu().numpy()
        ret_score = torch.sigmoid(ret_logit).cpu().numpy()
        ev_pred = ev_logit.argmax(dim=1).cpu().numpy()

    shot_auc = _auc(y_shot_v, shot_score)
    shot_base_auc = 0.5
    ret_th = _best_threshold(data["retained"][tr].astype(bool), ret_score_t)
    ret_acc = float(((ret_score >= ret_th) == y_ret_v).mean())
    ret_base = float(max(y_ret_v.mean(), 1.0 - y_ret_v.mean()))
    event_acc = float((ev_pred == y_event_v).mean())
    vals, counts = np.unique(y_event_v, return_counts=True)
    event_base = float(counts.max() / counts.sum())

    metrics = {
        "n_frames": int(len(X)),
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "shot_rate": float(y_shot_v.mean()),
        "shot_auc": shot_auc,
        "shot_base_auc": shot_base_auc,
        "retention_rate": float(y_ret_v.mean()),
        "retention_acc": ret_acc,
        "retention_base_acc": ret_base,
        "next_event_acc": event_acc,
        "next_event_base_acc": event_base,
        "retention_threshold": ret_th,
    }
    return {
        "kind": "outcome",
        "model": model,
        "mu": mu,
        "sd": sd,
        "dirs": data["dirs"],
        "H": data["H"],
        "horizon_s": data["horizon_s"],
        "type_names": data["type_names"],
        "metrics": metrics,
        "value_label": f"shot prob next {data['horizon_s']:.0f}s",
        "value_unit": "prob",
    }


def train_outcome_value(players, ball, cfg, events_path=EVENTS, start_s=0.0,
                        end_s=None, fps_out=5.0, horizon_s=3.0,
                        epochs=160, device="cpu"):
    raw_frames = tracking_raw_frames(HOME, start_s=start_s, end_s=end_s,
                                     fps_out=fps_out)
    events = align_events(load_events(events_path), raw_frames)
    data = build_outcome_data(players, ball, cfg, events, horizon_s=horizon_s,
                              fps=fps_out)
    bundle = train_outcome_model(data, epochs=epochs, device=device)
    m = bundle["metrics"]
    print(f"[outcomes] trained on {m['n_train']} frames | held out {m['n_val']}")
    print(f"[outcomes] shot-within-{horizon_s:.0f}s AUC {m['shot_auc']:.3f} "
          f"(base {m['shot_base_auc']:.3f}, rate {m['shot_rate']:.3f})")
    print(f"[outcomes] possession-retention accuracy {m['retention_acc']:.3f} "
          f"(base {m['retention_base_acc']:.3f}, rate {m['retention_rate']:.3f})")
    print(f"[outcomes] next-event accuracy {m['next_event_acc']:.3f} "
          f"(base {m['next_event_base_acc']:.3f})")
    return bundle


def predict_outcomes(vm, p, v, team, is_ball, cfg, poss):
    sign = vm["dirs"][poss]
    x = outcome_state_features(p, v, team, is_ball, sign, cfg, poss)
    xt = torch.tensor(x, dtype=torch.float32, device=vm["mu"].device)[None]
    with torch.no_grad():
        ev_logit, shot_logit, ret_logit = vm["model"]((xt - vm["mu"]) / vm["sd"])
        ev_prob = torch.softmax(ev_logit, dim=1)[0].cpu().numpy()
        shot = float(torch.sigmoid(shot_logit)[0].item())
        retained = float(torch.sigmoid(ret_logit)[0].item())
    i = int(ev_prob.argmax())
    return {
        "shot_prob": shot,
        "retention_prob": retained,
        "next_event": vm["type_names"][i],
        "next_event_prob": float(ev_prob[i]),
    }


def main(start_s=0.0, end_s=None, device="cpu", horizon_s=3.0,
         epochs=160, fps_out=5.0):
    ensure_events()
    cfg, players, ball, _ = load_metrica(HOME, AWAY, start_s=start_s,
                                         end_s=end_s, fps_out=fps_out)
    return train_outcome_value(players, ball, cfg, start_s=start_s, end_s=end_s,
                               fps_out=fps_out, horizon_s=horizon_s,
                               epochs=epochs, device=device)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(start_s=float(a[0]) if len(a) > 0 else 0.0,
         end_s=float(a[1]) if len(a) > 1 and a[1].lower() != "none" else None,
         device=a[2] if len(a) > 2 else "cpu",
         horizon_s=float(a[3]) if len(a) > 3 else 3.0,
         epochs=int(a[4]) if len(a) > 4 else 160)

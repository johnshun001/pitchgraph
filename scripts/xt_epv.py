"""Train shot-based xT/EPV models and rank passes/possessions by value delta.

This module replaces weak "good pass" labels with a learned value function:

    V(state) = P(shot within horizon) * (0.5 + 0.5 * P(possession retained))

The shot term is the xT-like threat signal. The retention term dampens states
where the team is likely to lose the ball. Pass value is `V(after) - V(before)`;
possession value is the sum of pass deltas inside that possession.

Run:
    python -m pitchgraph.scripts.xt_epv
"""

from __future__ import annotations

from pathlib import Path
import pickle
import sys

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from ..ml.build_warehouse import create_duckdb

STATE_FEATURES = [f"state_f{i:02d}" for i in range(18)]
POST_STATE_FEATURES = [f"post_state_f{i:02d}" for i in range(18)]


def _auc(y, score):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def _make_model(seed=0):
    try:
        return HistGradientBoostingClassifier(
            learning_rate=0.045,
            max_iter=220,
            l2_regularization=0.03,
            class_weight="balanced",
            random_state=seed,
        )
    except TypeError:
        return HistGradientBoostingClassifier(
            learning_rate=0.045,
            max_iter=220,
            l2_regularization=0.03,
            random_state=seed,
        )


def _fit_value_models(X, y_shot, y_retained):
    shot_model = _make_model(seed=11)
    ret_model = _make_model(seed=12)
    shot_model.fit(X, y_shot)
    ret_model.fit(X, y_retained)
    return shot_model, ret_model


def _predict_value(shot_model, ret_model, X):
    shot = shot_model.predict_proba(X)[:, 1]
    retained = ret_model.predict_proba(X)[:, 1]
    value = shot * (0.5 + 0.5 * retained)
    return shot, retained, value


def _cross_match_metrics(labels):
    rows = []
    matches = sorted(labels["match_id"].unique())
    for holdout in matches:
        train = labels["match_id"] != holdout
        test = labels["match_id"] == holdout
        if train.sum() == 0 or test.sum() == 0:
            continue
        X_train = labels.loc[train, STATE_FEATURES].fillna(0.0)
        X_test = labels.loc[test, STATE_FEATURES].fillna(0.0)
        y_shot_train = labels.loc[train, "shot_within_horizon"].astype(bool)
        y_ret_train = labels.loc[train, "possession_retained"].astype(bool)
        y_shot_test = labels.loc[test, "shot_within_horizon"].astype(bool)
        y_ret_test = labels.loc[test, "possession_retained"].astype(bool)
        shot_model, ret_model = _fit_value_models(X_train, y_shot_train, y_ret_train)
        shot_prob, ret_prob, value = _predict_value(shot_model, ret_model, X_test)
        rows.append({
            "holdout_match_id": holdout,
            "n_test": int(test.sum()),
            "shot_rate": float(y_shot_test.mean()),
            "shot_auc": _auc(y_shot_test, shot_prob),
            "shot_base_auc": 0.5,
            "retention_rate": float(y_ret_test.mean()),
            "retention_auc": _auc(y_ret_test, ret_prob),
            "retention_acc": float(accuracy_score(y_ret_test, ret_prob >= 0.5)),
            "retention_base_acc": float(max(y_ret_test.mean(), 1.0 - y_ret_test.mean())),
            "mean_value": float(np.mean(value)),
        })
    return pd.DataFrame(rows)


def _write_frame_scores(labels, shot_model, ret_model, out_root):
    X = labels[STATE_FEATURES].fillna(0.0)
    shot, retained, value = _predict_value(shot_model, ret_model, X)
    out = labels[["match_id", "frame_index", "horizon_s"]].copy()
    out["shot_prob"] = shot.astype("float32")
    out["retention_prob"] = retained.astype("float32")
    out["xt_epv"] = value.astype("float32")
    out["possessing_team_id"] = labels["state_f17"].round().astype("int8")
    root = Path(out_root) / "value_frame_scores"
    if root.exists():
        import shutil
        shutil.rmtree(root)
    for match_id, g in out.groupby("match_id"):
        path = root / f"match_id={match_id}"
        path.mkdir(parents=True, exist_ok=True)
        g.to_parquet(path / "value_frame_scores.parquet",
                     index=False, compression="zstd")
    return out


def _score_passes(pass_features, shot_model, ret_model, out_root):
    pre = pass_features[STATE_FEATURES].fillna(0.0)
    post_cols = [c if c in pass_features else s for c, s in zip(POST_STATE_FEATURES, STATE_FEATURES)]
    post = pass_features[post_cols].copy()
    post.columns = STATE_FEATURES
    post = post.fillna(0.0)
    pre_shot, pre_ret, pre_value = _predict_value(shot_model, ret_model, pre)
    post_shot, post_ret, post_value = _predict_value(shot_model, ret_model, post)

    scored = pass_features[[
        "match_id", "event_id", "period", "start_raw_frame", "start_time_s",
        "team", "team_id", "from_player", "to_player", "start_x_yd",
        "start_y_yd", "end_x_yd", "end_y_yd", "pass_length_yd",
        "signed_progress_yd", "shot_within_10s", "goal_within_10s",
        "possession_lost_within_5s",
    ]].copy()
    scored["pre_shot_prob"] = pre_shot.astype("float32")
    scored["post_shot_prob"] = post_shot.astype("float32")
    scored["pre_retention_prob"] = pre_ret.astype("float32")
    scored["post_retention_prob"] = post_ret.astype("float32")
    scored["pre_xt_epv"] = pre_value.astype("float32")
    scored["post_xt_epv"] = post_value.astype("float32")
    scored["xt_epv_delta"] = (post_value - pre_value).astype("float32")
    scored["rank_best"] = scored["xt_epv_delta"].rank(method="first", ascending=False).astype("int32")
    scored["rank_worst"] = scored["xt_epv_delta"].rank(method="first", ascending=True).astype("int32")

    root = Path(out_root) / "pass_scores"
    if root.exists():
        import shutil
        shutil.rmtree(root)
    for match_id, g in scored.groupby("match_id"):
        path = root / f"match_id={match_id}"
        path.mkdir(parents=True, exist_ok=True)
        g.to_parquet(path / "pass_scores.parquet", index=False, compression="zstd")
    return scored


def _possession_boundaries(events):
    events = events.sort_values(["match_id", "start_raw_frame", "event_id"]).copy()
    poss_rows = []
    for match_id, g in events.groupby("match_id", sort=False):
        current = None
        serial = 0
        for row in g.itertuples(index=False):
            team = int(row.team_id)
            boundary = False
            if current is None:
                current = {
                    "match_id": match_id,
                    "possession_id": f"{match_id}_poss_{serial:04d}",
                    "team": row.team,
                    "team_id": team,
                    "start_event_id": int(row.event_id),
                    "end_event_id": int(row.event_id),
                    "start_time_s": float(row.start_time_s),
                    "end_time_s": float(row.end_time_s),
                    "start_raw_frame": int(row.start_raw_frame),
                    "end_raw_frame": int(row.end_raw_frame),
                    "n_events": 0,
                    "n_passes": 0,
                    "n_shots": 0,
                }
            elif team != current["team_id"]:
                poss_rows.append(current)
                serial += 1
                current = {
                    "match_id": match_id,
                    "possession_id": f"{match_id}_poss_{serial:04d}",
                    "team": row.team,
                    "team_id": team,
                    "start_event_id": int(row.event_id),
                    "end_event_id": int(row.event_id),
                    "start_time_s": float(row.start_time_s),
                    "end_time_s": float(row.end_time_s),
                    "start_raw_frame": int(row.start_raw_frame),
                    "end_raw_frame": int(row.end_raw_frame),
                    "n_events": 0,
                    "n_passes": 0,
                    "n_shots": 0,
                }

            current["end_event_id"] = int(row.event_id)
            current["end_time_s"] = float(row.end_time_s)
            current["end_raw_frame"] = int(row.end_raw_frame)
            current["n_events"] += 1
            current["n_passes"] += int(row.event_type == "PASS")
            current["n_shots"] += int(row.event_type == "SHOT")
            boundary = row.event_type in ("SHOT", "BALL LOST", "BALL OUT")
            if boundary:
                poss_rows.append(current)
                serial += 1
                current = None
        if current is not None:
            poss_rows.append(current)
    return pd.DataFrame(poss_rows)


def _score_possessions(events, pass_scores, out_root):
    possessions = _possession_boundaries(events)
    rows = []
    for row in possessions.itertuples(index=False):
        passes = pass_scores[
            (pass_scores["match_id"] == row.match_id) &
            (pass_scores["event_id"] >= row.start_event_id) &
            (pass_scores["event_id"] <= row.end_event_id)
        ]
        deltas = passes["xt_epv_delta"].to_numpy(dtype=float)
        rows.append({
            "match_id": row.match_id,
            "possession_id": row.possession_id,
            "team": row.team,
            "team_id": int(row.team_id),
            "start_event_id": int(row.start_event_id),
            "end_event_id": int(row.end_event_id),
            "start_time_s": float(row.start_time_s),
            "end_time_s": float(row.end_time_s),
            "duration_s": float(row.end_time_s - row.start_time_s),
            "start_raw_frame": int(row.start_raw_frame),
            "end_raw_frame": int(row.end_raw_frame),
            "n_events": int(row.n_events),
            "n_passes": int(row.n_passes),
            "n_shots": int(row.n_shots),
            "xt_epv_delta_sum": float(deltas.sum()) if len(deltas) else 0.0,
            "best_pass_delta": float(deltas.max()) if len(deltas) else 0.0,
            "worst_pass_delta": float(deltas.min()) if len(deltas) else 0.0,
        })
    scored = pd.DataFrame(rows)
    scored["rank_best"] = scored["xt_epv_delta_sum"].rank(method="first", ascending=False).astype("int32")
    scored["rank_worst"] = scored["xt_epv_delta_sum"].rank(method="first", ascending=True).astype("int32")

    root = Path(out_root) / "possession_scores"
    if root.exists():
        import shutil
        shutil.rmtree(root)
    for match_id, g in scored.groupby("match_id"):
        path = root / f"match_id={match_id}"
        path.mkdir(parents=True, exist_ok=True)
        g.to_parquet(path / "possession_scores.parquet",
                     index=False, compression="zstd")
    return scored


def train_xt_epv(db_path="data/warehouse/soccer.duckdb",
                 warehouse_root="data/warehouse"):
    con = duckdb.connect(db_path)
    labels = con.execute("SELECT * FROM outcome_labels").fetchdf()
    pass_features = con.execute("SELECT * FROM pass_features").fetchdf()
    events = con.execute("SELECT * FROM events").fetchdf()
    con.close()

    if labels.empty or pass_features.empty:
        raise ValueError("warehouse is missing outcome_labels or pass_features")

    metrics = _cross_match_metrics(labels)
    X = labels[STATE_FEATURES].fillna(0.0)
    y_shot = labels["shot_within_horizon"].astype(bool)
    y_ret = labels["possession_retained"].astype(bool)
    shot_model, ret_model = _fit_value_models(X, y_shot, y_ret)

    parquet_root = Path(warehouse_root) / "parquet"
    frame_scores = _write_frame_scores(labels, shot_model, ret_model, parquet_root)
    pass_scores = _score_passes(pass_features, shot_model, ret_model, parquet_root)
    possession_scores = _score_possessions(events, pass_scores, parquet_root)

    models_dir = Path(warehouse_root) / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    with (models_dir / "xt_epv_models.pkl").open("wb") as f:
        pickle.dump({
            "shot_model": shot_model,
            "retention_model": ret_model,
            "state_features": STATE_FEATURES,
            "value_formula": "shot_prob * (0.5 + 0.5 * retention_prob)",
            "metrics": metrics.to_dict("records"),
        }, f)

    create_duckdb(warehouse_root)

    print("=== cross-match validation ===")
    print(metrics.to_string(index=False))
    print("\n=== best passes by learned xT/EPV delta ===")
    cols = ["match_id", "start_time_s", "team", "from_player", "to_player",
            "pass_length_yd", "signed_progress_yd", "pre_xt_epv",
            "post_xt_epv", "xt_epv_delta"]
    print(pass_scores.sort_values("xt_epv_delta", ascending=False)
          .head(10)[cols].to_string(index=False))
    print("\n=== worst passes by learned xT/EPV delta ===")
    print(pass_scores.sort_values("xt_epv_delta", ascending=True)
          .head(10)[cols].to_string(index=False))
    print("\n=== best possessions by summed pass value delta ===")
    pcols = ["match_id", "possession_id", "team", "start_time_s",
             "duration_s", "n_events", "n_passes", "n_shots",
             "xt_epv_delta_sum"]
    print(possession_scores.sort_values("xt_epv_delta_sum", ascending=False)
          .head(10)[pcols].to_string(index=False))
    print("\n=== worst possessions by summed pass value delta ===")
    print(possession_scores.sort_values("xt_epv_delta_sum", ascending=True)
          .head(10)[pcols].to_string(index=False))
    print(f"\nsaved frame scores -> {parquet_root / 'value_frame_scores'}")
    print(f"saved pass scores  -> {parquet_root / 'pass_scores'}")
    print(f"saved possessions  -> {parquet_root / 'possession_scores'}")
    print(f"saved models       -> {models_dir / 'xt_epv_models.pkl'}")
    return metrics, frame_scores, pass_scores, possession_scores


if __name__ == "__main__":
    a = sys.argv[1:]
    train_xt_epv(db_path=a[0] if len(a) > 0 else "data/warehouse/soccer.duckdb",
                 warehouse_root=a[1] if len(a) > 1 else "data/warehouse")

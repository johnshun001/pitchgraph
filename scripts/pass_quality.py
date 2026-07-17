"""Train a first-pass model to rank good and bad passes.

This uses weak labels built in `build_warehouse.py`:
  good_pass_label = shot soon OR large forward progress without quick loss
  bad_pass_label  = quick possession loss with little/no progress

It is intentionally a starting point. With more matches, replace the weak labels
with learned xT/EPV deltas and use the same feature table shape.

Run:
    python -m pitchgraph.scripts.pass_quality
"""

from __future__ import annotations

from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

MATCH_ID = "sample_game_2"


BASE_FEATURES = [
    "pass_dx_yd",
    "pass_dy_yd",
    "pass_length_yd",
    "signed_progress_yd",
    "centrality_after",
]
STATE_FEATURES = [f"state_f{i:02d}" for i in range(18)]
FEATURES = BASE_FEATURES + STATE_FEATURES


def _auc(y, p):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _fit_classifier(X_train, y_train, seed=0):
    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=180,
        l2_regularization=0.02,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    return model


def train_pass_quality(db_path="data/warehouse/soccer.duckdb",
                       out_root="data/warehouse/parquet/pass_scores"):
    con = duckdb.connect(db_path)
    df = con.execute("SELECT * FROM pass_features").fetchdf()
    if df.empty:
        raise ValueError("pass_features is empty; run build_warehouse first")

    X = df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_good = df["good_pass_label"].astype(bool).to_numpy()
    y_bad = df["bad_pass_label"].astype(bool).to_numpy()
    strat = y_good.astype(int) * 2 + y_bad.astype(int)
    # Some combinations are sparse; fall back to good-label stratification.
    _, counts = np.unique(strat, return_counts=True)
    if counts.min() < 2:
        strat = y_good

    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.25,
        random_state=7,
        stratify=strat,
    )
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    good_train, good_test = y_good[train_idx], y_good[test_idx]
    bad_train, bad_test = y_bad[train_idx], y_bad[test_idx]

    good_model = _fit_classifier(X_train, good_train, seed=1)
    bad_model = _fit_classifier(X_train, bad_train, seed=2)

    good_test_prob = good_model.predict_proba(X_test)[:, 1]
    bad_test_prob = bad_model.predict_proba(X_test)[:, 1]
    metrics = {
        "good_auc": _auc(good_test, good_test_prob),
        "good_base_rate": float(good_test.mean()),
        "good_accuracy": float(accuracy_score(good_test, good_test_prob >= 0.5)),
        "bad_auc": _auc(bad_test, bad_test_prob),
        "bad_base_rate": float(bad_test.mean()),
        "bad_accuracy": float(accuracy_score(bad_test, bad_test_prob >= 0.5)),
    }

    good_prob = good_model.predict_proba(X)[:, 1]
    bad_prob = bad_model.predict_proba(X)[:, 1]
    scored = df[[
        "match_id", "event_id", "period", "start_time_s", "team",
        "from_player", "to_player", "pass_length_yd", "signed_progress_yd",
        "shot_within_10s", "possession_lost_within_5s",
        "good_pass_label", "bad_pass_label",
    ]].copy()
    scored["good_pass_prob"] = good_prob.astype("float32")
    scored["bad_pass_prob"] = bad_prob.astype("float32")
    scored["pass_quality_score"] = (good_prob - bad_prob).astype("float32")
    scored["rank_best"] = scored["pass_quality_score"].rank(method="first", ascending=False).astype("int32")
    scored["rank_worst"] = scored["pass_quality_score"].rank(method="first", ascending=True).astype("int32")

    out = Path(out_root) / f"match_id={MATCH_ID}"
    out.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(out / "pass_scores.parquet", index=False, compression="zstd")

    pattern = str((Path(out_root).resolve() / "**/*.parquet")).replace("'", "''")
    con.execute(
        "CREATE OR REPLACE VIEW pass_scores AS "
        f"SELECT * FROM read_parquet('{pattern}', hive_partitioning=true)"
    )
    con.close()

    print("=== pass-quality held-out metrics ===")
    print(f"good-pass AUC {metrics['good_auc']:.3f} "
          f"(base rate {metrics['good_base_rate']:.3f}, acc {metrics['good_accuracy']:.3f})")
    print(f"bad-pass  AUC {metrics['bad_auc']:.3f} "
          f"(base rate {metrics['bad_base_rate']:.3f}, acc {metrics['bad_accuracy']:.3f})")
    print("\n=== top 10 passes ===")
    cols = ["start_time_s", "team", "from_player", "to_player",
            "pass_length_yd", "signed_progress_yd", "good_pass_prob",
            "bad_pass_prob", "pass_quality_score"]
    print(scored.sort_values("pass_quality_score", ascending=False)
          .head(10)[cols].to_string(index=False))
    print("\n=== worst 10 passes ===")
    print(scored.sort_values("pass_quality_score", ascending=True)
          .head(10)[cols].to_string(index=False))
    print(f"\nsaved -> {out / 'pass_scores.parquet'}")
    return metrics, scored


if __name__ == "__main__":
    a = sys.argv[1:]
    train_pass_quality(db_path=a[0] if len(a) > 0 else "data/warehouse/soccer.duckdb")

"""Measure Chelsea's 2025/26 Premier League matches from public match data.

This is match-level analysis, not tracking/event xT. The source is the
Football-Data EPL CSV, which includes full-time results and aggregate stats
such as shots, shots on target, corners, fouls, and cards.

Run:
    python -m pitchgraph.scripts.chelsea_season
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA_URL = "https://www.football-data.co.uk/mmz4281/2526/E0.csv"
SOURCE_PAGE = "https://www.football-data.co.uk/englandm.php"
NOTES_URL = "https://www.football-data.co.uk/notes.txt"
TEAM = "Chelsea"
SEASON = "2025-26"
COMPETITION = "Premier League"


def _num(row: pd.Series, col: str) -> float:
    return float(pd.to_numeric(row.get(col), errors="coerce"))


def _chelsea_side(row: pd.Series) -> str:
    if row["HomeTeam"] == TEAM:
        return "home"
    if row["AwayTeam"] == TEAM:
        return "away"
    raise ValueError(f"{TEAM} is not in match row: {row.to_dict()}")


def _result_for(gf: int, ga: int) -> str:
    if gf > ga:
        return "W"
    if gf < ga:
        return "L"
    return "D"


def _points_for(result: str) -> int:
    return {"W": 3, "D": 1, "L": 0}[result]


def _perspective_row(row: pd.Series) -> dict:
    side = _chelsea_side(row)
    home = side == "home"

    gf = int(_num(row, "FTHG" if home else "FTAG"))
    ga = int(_num(row, "FTAG" if home else "FTHG"))
    htgf = int(_num(row, "HTHG" if home else "HTAG"))
    htga = int(_num(row, "HTAG" if home else "HTHG"))
    result = _result_for(gf, ga)

    shots_for = int(_num(row, "HS" if home else "AS"))
    shots_against = int(_num(row, "AS" if home else "HS"))
    sot_for = int(_num(row, "HST" if home else "AST"))
    sot_against = int(_num(row, "AST" if home else "HST"))
    corners_for = int(_num(row, "HC" if home else "AC"))
    corners_against = int(_num(row, "AC" if home else "HC"))
    fouls_committed = int(_num(row, "HF" if home else "AF"))
    fouls_won = int(_num(row, "AF" if home else "HF"))
    yellow_for = int(_num(row, "HY" if home else "AY"))
    yellow_against = int(_num(row, "AY" if home else "HY"))
    red_for = int(_num(row, "HR" if home else "AR"))
    red_against = int(_num(row, "AR" if home else "HR"))

    shot_diff = shots_for - shots_against
    sot_diff = sot_for - sot_against
    corner_diff = corners_for - corners_against
    goal_diff = gf - ga

    # A transparent match-control proxy from aggregate stats. This is not xG,
    # xT, or EPV; it is a quick score for sorting matches from Chelsea's view.
    control_score = (
        3.00 * goal_diff
        + 0.35 * sot_diff
        + 0.12 * shot_diff
        + 0.08 * corner_diff
        - 0.10 * yellow_for
        - 1.50 * red_for
        + 0.25 * red_against
    )

    return {
        "season": SEASON,
        "competition": COMPETITION,
        "source": "football-data",
        "source_url": DATA_URL,
        "date": row["date"].date().isoformat(),
        "time": str(row.get("Time", "")),
        "match_no": 0,
        "venue": "H" if home else "A",
        "opponent": row["AwayTeam"] if home else row["HomeTeam"],
        "home_team": row["HomeTeam"],
        "away_team": row["AwayTeam"],
        "referee": row.get("Referee", ""),
        "gf": gf,
        "ga": ga,
        "goal_diff": goal_diff,
        "result": result,
        "points": _points_for(result),
        "ht_gf": htgf,
        "ht_ga": htga,
        "shots_for": shots_for,
        "shots_against": shots_against,
        "shot_diff": shot_diff,
        "sot_for": sot_for,
        "sot_against": sot_against,
        "sot_diff": sot_diff,
        "shot_accuracy_for": sot_for / shots_for if shots_for else np.nan,
        "shot_accuracy_against": sot_against / shots_against if shots_against else np.nan,
        "goals_per_shot": gf / shots_for if shots_for else np.nan,
        "goals_per_sot": gf / sot_for if sot_for else np.nan,
        "corners_for": corners_for,
        "corners_against": corners_against,
        "corner_diff": corner_diff,
        "fouls_committed": fouls_committed,
        "fouls_won": fouls_won,
        "foul_diff": fouls_committed - fouls_won,
        "yellow_for": yellow_for,
        "yellow_against": yellow_against,
        "red_for": red_for,
        "red_against": red_against,
        "clean_sheet": ga == 0,
        "failed_to_score": gf == 0,
        "match_control_score": float(control_score),
    }


def fetch_epl() -> pd.DataFrame:
    raw = pd.read_csv(DATA_URL)
    raw["date"] = pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce")
    if raw["date"].isna().any():
        bad = raw.loc[raw["date"].isna(), "Date"].head().tolist()
        raise ValueError(f"Could not parse match dates: {bad}")
    return raw.sort_values(["date", "Time", "HomeTeam", "AwayTeam"])


def measure_chelsea(raw: pd.DataFrame) -> pd.DataFrame:
    rows = raw[(raw["HomeTeam"] == TEAM) | (raw["AwayTeam"] == TEAM)].copy()
    if rows.empty:
        raise ValueError(f"No {TEAM} rows found in {DATA_URL}")
    out = pd.DataFrame([_perspective_row(row) for _, row in rows.iterrows()])
    out = out.sort_values(["date", "time"]).reset_index(drop=True)
    out["match_no"] = np.arange(1, len(out) + 1, dtype=np.int16)
    out["cum_points"] = out["points"].cumsum()
    out["cum_gf"] = out["gf"].cumsum()
    out["cum_ga"] = out["ga"].cumsum()
    out["cum_goal_diff"] = out["goal_diff"].cumsum()
    out["rolling_5_points"] = out["points"].rolling(5, min_periods=1).sum()
    out["rolling_5_control"] = out["match_control_score"].rolling(5, min_periods=1).mean()
    out["rank_best_control"] = out["match_control_score"].rank(method="first", ascending=False).astype("int16")
    out["rank_worst_control"] = out["match_control_score"].rank(method="first", ascending=True).astype("int16")
    return out


def summarize(matches: pd.DataFrame) -> pd.DataFrame:
    record = matches["result"].value_counts().reindex(["W", "D", "L"], fill_value=0)
    summary = {
        "season": SEASON,
        "competition": COMPETITION,
        "matches": int(len(matches)),
        "wins": int(record["W"]),
        "draws": int(record["D"]),
        "losses": int(record["L"]),
        "points": int(matches["points"].sum()),
        "points_per_match": float(matches["points"].mean()),
        "gf": int(matches["gf"].sum()),
        "ga": int(matches["ga"].sum()),
        "goal_diff": int(matches["goal_diff"].sum()),
        "shots_for": int(matches["shots_for"].sum()),
        "shots_against": int(matches["shots_against"].sum()),
        "shot_diff": int(matches["shot_diff"].sum()),
        "sot_for": int(matches["sot_for"].sum()),
        "sot_against": int(matches["sot_against"].sum()),
        "sot_diff": int(matches["sot_diff"].sum()),
        "corners_for": int(matches["corners_for"].sum()),
        "corners_against": int(matches["corners_against"].sum()),
        "clean_sheets": int(matches["clean_sheet"].sum()),
        "failed_to_score": int(matches["failed_to_score"].sum()),
        "avg_control_score": float(matches["match_control_score"].mean()),
        "best_control_match": str(matches.sort_values("match_control_score", ascending=False).iloc[0]["opponent"]),
        "worst_control_match": str(matches.sort_values("match_control_score", ascending=True).iloc[0]["opponent"]),
    }
    return pd.DataFrame([summary])


def write_outputs(matches: pd.DataFrame, summary: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    matches.to_csv(out_dir / "chelsea_2025_26_epl_matches.csv", index=False)
    summary.to_csv(out_dir / "chelsea_2025_26_epl_summary.csv", index=False)
    matches.to_parquet(out_dir / "chelsea_2025_26_epl_matches.parquet", index=False, compression="zstd")
    summary.to_parquet(out_dir / "chelsea_2025_26_epl_summary.parquet", index=False, compression="zstd")

    con = duckdb.connect(str(out_dir / "chelsea.duckdb"))
    con.execute("CREATE OR REPLACE TABLE chelsea_matches AS SELECT * FROM matches")
    con.execute("CREATE OR REPLACE TABLE chelsea_summary AS SELECT * FROM summary")
    con.close()


def plot_control(matches: pd.DataFrame, out_dir: Path) -> Path:
    colors = matches["result"].map({"W": "#1f9d55", "D": "#8a8f98", "L": "#cc3d3d"}).tolist()
    labels = matches["venue"] + " " + matches["opponent"].str.replace("Nott'm", "Nottm", regex=False)

    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].bar(matches["match_no"], matches["match_control_score"], color=colors, width=0.75)
    axes[0].axhline(0, color="#20252b", linewidth=1)
    axes[0].set_ylabel("Match-control score")
    axes[0].set_title("Chelsea 2025-26 Premier League: match-level control proxy")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].plot(matches["match_no"], matches["cum_points"], color="#1f5fbf", linewidth=2.5, label="Cumulative points")
    axes[1].plot(matches["match_no"], matches["rolling_5_points"], color="#d17900", linewidth=2.0, label="Rolling 5-match points")
    axes[1].set_ylabel("Points")
    axes[1].set_xlabel("Match")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="upper left", frameon=False)

    axes[1].set_xticks(matches["match_no"])
    axes[1].set_xticklabels(labels, rotation=75, ha="right", fontsize=8)
    fig.tight_layout()
    out = out_dir / "chelsea_2025_26_epl_match_control.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def write_markdown(matches: pd.DataFrame, summary: pd.DataFrame, chart_path: Path, out_dir: Path) -> Path:
    s = summary.iloc[0]
    best = matches.sort_values("match_control_score", ascending=False).head(5)
    worst = matches.sort_values("match_control_score", ascending=True).head(5)

    def table(df: pd.DataFrame) -> str:
        cols = ["date", "venue", "opponent", "gf", "ga", "result", "shots_for", "shots_against", "sot_for", "sot_against", "match_control_score"]
        pretty = df[cols].copy()
        pretty["match_control_score"] = pretty["match_control_score"].map(lambda x: f"{x:.2f}")
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = []
        for record in pretty.to_dict("records"):
            rows.append("| " + " | ".join(str(record[col]) for col in cols) + " |")
        return "\n".join([header, sep, *rows])

    body = f"""# Chelsea {SEASON} {COMPETITION} Measurement

Scope: {COMPETITION} only, from the Football-Data 2025/26 EPL CSV. This is match-level measurement, not tracking/event xT or EPV.

Sources:
- Football-Data England CSV index: {SOURCE_PAGE}
- Football-Data 2025/26 EPL CSV: {DATA_URL}
- Football-Data field notes: {NOTES_URL}

## Season Summary

- Record: {int(s.wins)}W-{int(s.draws)}D-{int(s.losses)}L
- Points: {int(s.points)} from {int(s.matches)} matches ({s.points_per_match:.2f} per match)
- Goals: {int(s.gf)} for, {int(s.ga)} against, {int(s.goal_diff):+d} differential
- Shots: {int(s.shots_for)} for, {int(s.shots_against)} against, {int(s.shot_diff):+d} differential
- Shots on target: {int(s.sot_for)} for, {int(s.sot_against)} against, {int(s.sot_diff):+d} differential
- Corners: {int(s.corners_for)} for, {int(s.corners_against)} against
- Clean sheets: {int(s.clean_sheets)}
- Failed to score: {int(s.failed_to_score)}

## Best Match-Control Scores

{table(best)}

## Worst Match-Control Scores

{table(worst)}

## Files

- `chelsea_2025_26_epl_matches.csv`
- `chelsea_2025_26_epl_matches.parquet`
- `chelsea_2025_26_epl_summary.csv`
- `chelsea_2025_26_epl_summary.parquet`
- `chelsea.duckdb`
- `{chart_path.name}`
"""
    out = out_dir / "README.md"
    out.write_text(body)
    return out


def main(out_dir: str = "data/chelsea") -> None:
    out = Path(out_dir)
    raw = fetch_epl()
    matches = measure_chelsea(raw)
    summary = summarize(matches)
    write_outputs(matches, summary, out)
    chart = plot_control(matches, out)
    readme = write_markdown(matches, summary, chart, out)

    s = summary.iloc[0]
    print(f"Wrote {len(matches)} Chelsea {COMPETITION} matches to {out}")
    print(f"Record: {int(s.wins)}W-{int(s.draws)}D-{int(s.losses)}L, {int(s.points)} pts, GD {int(s.goal_diff):+d}")
    print(f"Best control: {matches.sort_values('match_control_score', ascending=False).iloc[0]['date']} vs {matches.sort_values('match_control_score', ascending=False).iloc[0]['opponent']}")
    print(f"Worst control: {matches.sort_values('match_control_score', ascending=True).iloc[0]['date']} vs {matches.sort_values('match_control_score', ascending=True).iloc[0]['opponent']}")
    print(f"Chart: {chart}")
    print(f"Summary: {readme}")


if __name__ == "__main__":
    main()

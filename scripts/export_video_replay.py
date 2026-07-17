"""Export a side-by-side video + graph replay from video measurements.

Run:
    python -m pitchgraph.scripts.export_video_replay

The generated app is static HTML/JS. Serve the repository root, then open the
printed URL path so the browser can load both the replay data and the MP4.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


TEMPLATE = Path(__file__).with_name("video_replay_app.html")
DEFAULT_DB = Path("data/chelsea/video_measurements/video_measurements.duckdb")
DEFAULT_MATCH_ID = "chelsea_2025_08_17_crystal_palace"
DEFAULT_OUT = Path("data/chelsea/side_by_side_replay")
RECENT_CARRY_S = 30.0
GHOST_CONFIDENCE_HALFLIFE_S = 15.0
LOW_ESTIMATED_CONFIDENCE = 0.06
STALE_ESTIMATED_CONFIDENCE = 0.08
PLAYER_SLOTS_PER_TEAM = 11
GNN_NEIGHBOR_K = 6
GNN_OPTION_HORIZON_S = 2.0
GNN_MAX_PLAYER_SPEED_YD_S = 8.5
GNN_MAX_ACCEL_YD_S2 = 5.0


def _clean(value: object, ndigits: int = 3):
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return value
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def _time_label(seconds: float) -> str:
    seconds = max(0, int(round(float(seconds))))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def _relpath(path: Path, start: Path) -> str:
    return os.path.relpath(path.resolve(), start.resolve()).replace(os.sep, "/")


def _read_table(con: duckdb.DuckDBPyConnection, table: str, match_id: str) -> pd.DataFrame:
    return con.execute(
        f"SELECT * FROM {table} WHERE match_id = ? ORDER BY frame_index",
        [match_id],
    ).fetchdf()


def _team_prefix(team: str) -> str:
    return team[:1].upper() if team else "U"


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _vec_len(x: float, y: float) -> float:
    return math.hypot(x, y)


def _unit(x: float, y: float) -> tuple[float, float]:
    length = _vec_len(x, y)
    if length <= 1e-9:
        return 0.0, 0.0
    return x / length, y / length


def _limit_vec(x: float, y: float, max_len: float) -> tuple[float, float]:
    length = _vec_len(x, y)
    if length <= max_len or length <= 1e-9:
        return x, y
    scale = max_len / length
    return x * scale, y * scale


def _softmax(values: list[float]) -> list[float]:
    if not values:
        return []
    vmax = max(values)
    exp_values = [math.exp(v - vmax) for v in values]
    total = sum(exp_values) or 1.0
    return [v / total for v in exp_values]


def _stable_noise(key: str) -> float:
    """Deterministic [-1, 1] jitter that keeps option commits stable per slot."""
    acc = 2166136261
    for char in key:
        acc ^= ord(char)
        acc = (acc * 16777619) & 0xFFFFFFFF
    return (acc / 0xFFFFFFFF) * 2.0 - 1.0


def _attack_sign(team: str) -> int:
    return 1 if team == "home" else -1


def _pitch_clamped_point(
    x_yd: float,
    y_yd: float,
    pitch_width_yd: float,
    pitch_length_yd: float,
) -> tuple[float, float]:
    return (
        _clamp(x_yd, 0.0, pitch_width_yd),
        _clamp(y_yd, 0.0, pitch_length_yd),
    )


def _default_player_position(
    team: str,
    team_rank: int,
    pitch_width_yd: float,
    pitch_length_yd: float,
) -> tuple[float, float]:
    """Conservative team-shape estimate for tracks with no recent observation."""
    slot = team_rank % 11
    layer = team_rank // 11
    home_shape = [
        (0.50, 0.12),
        (0.18, 0.26),
        (0.38, 0.24),
        (0.62, 0.24),
        (0.82, 0.26),
        (0.24, 0.44),
        (0.50, 0.40),
        (0.76, 0.44),
        (0.22, 0.64),
        (0.50, 0.68),
        (0.78, 0.64),
    ]
    x_frac, y_frac = home_shape[slot]
    if team == "away":
        y_frac = 1.0 - y_frac

    # Repeat detector fragments in small rings around the same conservative XI
    # slots. This keeps estimated ghosts stable without implying a real shape.
    ring = layer % 4
    band = layer // 4
    lateral_jitter = [-0.035, 0.035, -0.02, 0.02][ring] * (band + 1)
    depth_sign = -1 if team == "away" else 1
    depth_jitter = [-0.018, -0.006, 0.006, 0.018][ring] * depth_sign * (band + 1)
    x_frac = _clamp(x_frac + lateral_jitter, 0.08, 0.92)
    y_frac = _clamp(y_frac + depth_jitter, 0.06, 0.94)

    return (
        _clamp(x_frac * pitch_width_yd, 2.0, pitch_width_yd - 2.0),
        _clamp(y_frac * pitch_length_yd, 2.0, pitch_length_yd - 2.0),
    )


def _player_base_payload(row: pd.Series) -> dict:
    team = str(row["team"])
    tracker_id = int(row["tracker_id"])
    return {
        "id": str(row["entity_id"]),
        "team": team,
        "trackerId": tracker_id,
        "label": f"{_team_prefix(team)}{tracker_id}",
    }


def _slot_base_payload(slot: dict) -> dict:
    return {
        "id": str(slot["id"]),
        "team": str(slot["team"]),
        "slot": int(slot["slot"]),
        "trackerId": int(slot["slot"]),
        "label": str(slot["label"]),
    }


def _player_slots(pitch_width_yd: float, pitch_length_yd: float) -> list[dict]:
    slots: list[dict] = []
    for team in ["home", "away"]:
        for slot_number in range(1, PLAYER_SLOTS_PER_TEAM + 1):
            x_yd, y_yd = _default_player_position(
                team,
                slot_number - 1,
                pitch_width_yd,
                pitch_length_yd,
            )
            slots.append(
                {
                    "id": f"{team}_{slot_number:02d}",
                    "team": team,
                    "slot": slot_number,
                    "label": f"{_team_prefix(team)}{slot_number}",
                    "default_x_yd": x_yd,
                    "default_y_yd": y_yd,
                }
            )
    return slots


def _observed_player(row: pd.Series) -> dict:
    player = _player_base_payload(row)
    player.update(
        {
            "x": _clean(row["x_yd"], 2),
            "y": _clean(row["y_yd"], 2),
            "source": "observed",
            "confidence": 1.0,
            "speedYdS": _clean(row.get("speed_yd_s"), 3),
        }
    )
    return player


def _observed_slot_player(slot: dict, row: pd.Series) -> dict:
    player = _slot_base_payload(slot)
    player.update(
        {
            "x": _clean(row["x_yd"], 2),
            "y": _clean(row["y_yd"], 2),
            "source": "observed",
            "confidence": 1.0,
            "speedYdS": _clean(row.get("speed_yd_s"), 3),
            "observedEntityId": str(row["entity_id"]),
            "observedTrackerId": int(row["tracker_id"]),
            "lastSeenS": _clean(row.get("time_s"), 3),
            "missingForS": 0.0,
            "appearance": [
                _clean(row.get("appearance_h"), 4),
                _clean(row.get("appearance_s"), 4),
                _clean(row.get("appearance_v"), 4),
            ] if all(pd.notna(row.get(key)) for key in (
                "appearance_h", "appearance_s", "appearance_v"
            )) else None,
        }
    )
    return player


def _ghost_player(
    track: pd.Series,
    x_yd: float,
    y_yd: float,
    source: str,
    confidence: float,
    last_seen_s: float | None,
    missing_for_s: float | None,
) -> dict:
    player = _player_base_payload(track)
    player.update(
        {
            "x": _clean(x_yd, 2),
            "y": _clean(y_yd, 2),
            "source": source,
            "confidence": _clean(confidence, 3),
            "lastSeenS": _clean(last_seen_s, 3),
            "missingForS": _clean(missing_for_s, 3),
        }
    )
    return player


def _ghost_slot_player(
    slot: dict,
    x_yd: float,
    y_yd: float,
    source: str,
    confidence: float,
    last_seen_s: float | None,
    missing_for_s: float | None,
) -> dict:
    player = _slot_base_payload(slot)
    player.update(
        {
            "x": _clean(x_yd, 2),
            "y": _clean(y_yd, 2),
            "source": source,
            "confidence": _clean(confidence, 3),
            "lastSeenS": _clean(last_seen_s, 3),
            "missingForS": _clean(missing_for_s, 3),
        }
    )
    return player


def _players_by_frame(
    tracking: pd.DataFrame,
    frame_times_s: list[float | None],
    pitch_width_yd: float,
    pitch_length_yd: float,
) -> dict[int, list[dict]]:
    slots = _player_slots(pitch_width_yd, pitch_length_yd)
    slots_by_team = {
        team: [slot for slot in slots if slot["team"] == team]
        for team in ["home", "away"]
    }
    player_rows = tracking.loc[tracking["entity_type"] == "player"].copy()
    visible_rows = player_rows.loc[
        player_rows["visible"].fillna(False)
        & player_rows["x_yd"].notna()
        & player_rows["y_yd"].notna()
        & player_rows["x_yd"].between(0, pitch_width_yd)
        & player_rows["y_yd"].between(0, pitch_length_yd)
    ].copy()
    team_rank = {"home": 0, "away": 1, "unknown": 2}
    if not visible_rows.empty:
        visible_rows["team_rank"] = visible_rows["team"].map(team_rank).fillna(3).astype(int)

    visible_by_frame: dict[int, list[pd.Series]] = {}
    for _, row in visible_rows.sort_values(["frame_index", "team_rank", "tracker_id"]).iterrows():
        visible_by_frame.setdefault(int(row["frame_index"]), []).append(row)

    last_seen: dict[str, dict[str, float]] = {}
    players_by_frame: dict[int, list[dict]] = {}
    for frame_index, frame_time_s in enumerate(frame_times_s):
        if frame_time_s is None:
            continue

        frame_visible = visible_by_frame.get(frame_index, [])
        assigned_rows_by_slot: dict[str, pd.Series] = {}
        frame_players: list[dict] = []

        for team, team_slots in slots_by_team.items():
            team_rows = [row for row in frame_visible if str(row["team"]) == team]
            pair_candidates: list[tuple[float, int, str]] = []
            for row_index, row in enumerate(team_rows):
                row_x = float(row["x_yd"])
                row_y = float(row["y_yd"])
                for slot in team_slots:
                    seen = last_seen.get(str(slot["id"]))
                    if seen is not None and float(frame_time_s) - seen["time_s"] <= RECENT_CARRY_S * 2:
                        target_x = seen["x_yd"]
                        target_y = seen["y_yd"]
                    else:
                        target_x = float(slot["default_x_yd"])
                        target_y = float(slot["default_y_yd"])
                    distance = math.hypot(row_x - target_x, row_y - target_y)
                    pair_candidates.append((distance, row_index, str(slot["id"])))

            used_rows: set[int] = set()
            used_slots: set[str] = set()
            for _, row_index, slot_id in sorted(pair_candidates, key=lambda item: item[0]):
                if row_index in used_rows or slot_id in used_slots:
                    continue
                assigned_rows_by_slot[slot_id] = team_rows[row_index]
                used_rows.add(row_index)
                used_slots.add(slot_id)
                if len(used_slots) >= PLAYER_SLOTS_PER_TEAM:
                    break

        for slot in slots:
            slot_id = str(slot["id"])
            observed = assigned_rows_by_slot.get(slot_id)
            if observed is not None:
                player = _observed_slot_player(slot, observed)
                last_seen[slot_id] = {
                    "time_s": float(frame_time_s),
                    "x_yd": float(observed["x_yd"]),
                    "y_yd": float(observed["y_yd"]),
                }
            else:
                seen = last_seen.get(slot_id)
                if seen is not None:
                    missing_for_s = max(0.0, float(frame_time_s) - seen["time_s"])
                    last_seen_s: float | None = seen["time_s"]
                else:
                    missing_for_s = None
                    last_seen_s = None

                if seen is not None and missing_for_s is not None and missing_for_s <= RECENT_CARRY_S:
                    confidence = math.pow(0.5, missing_for_s / GHOST_CONFIDENCE_HALFLIFE_S)
                    player = _ghost_slot_player(
                        slot,
                        seen["x_yd"],
                        seen["y_yd"],
                        "carried",
                        max(0.15, min(0.9, confidence)),
                        last_seen_s,
                        missing_for_s,
                    )
                else:
                    player = _ghost_slot_player(
                        slot,
                        float(slot["default_x_yd"]),
                        float(slot["default_y_yd"]),
                        "estimated",
                        STALE_ESTIMATED_CONFIDENCE if seen is not None else LOW_ESTIMATED_CONFIDENCE,
                        last_seen_s,
                        missing_for_s,
                    )

            frame_players.append(player)

        frame_players.sort(key=lambda p: (team_rank.get(p["team"], 3), p["slot"]))
        players_by_frame[frame_index] = frame_players
    return players_by_frame


def _player_source_counts(players_by_frame: dict[int, list[dict]]) -> dict[int, dict[str, int]]:
    counts_by_frame: dict[int, dict[str, int]] = {}
    for frame_index, players in players_by_frame.items():
        counts = {"observed": 0, "carried": 0, "estimated": 0}
        for player in players:
            source = str(player.get("source", "estimated"))
            counts[source] = counts.get(source, 0) + 1
        counts_by_frame[frame_index] = counts
    return counts_by_frame


def _state_for_replay_frames(frames: list[dict | None]) -> tuple[list[dict[str, dict]], list[dict | None]]:
    """Compute smoothed per-second velocity and acceleration for player slots and ball."""
    player_history: dict[str, dict] = {}
    ball_history: dict[str, float] | None = None
    player_states_by_frame: list[dict[str, dict]] = []
    ball_states_by_frame: list[dict | None] = []

    for frame in frames:
        if not frame:
            player_states_by_frame.append({})
            ball_states_by_frame.append(None)
            continue

        frame_time = float(frame.get("time") or 0.0)
        states: dict[str, dict] = {}
        for player in frame.get("players", []):
            if player.get("x") is None or player.get("y") is None:
                continue
            player_id = str(player["id"])
            x_yd = float(player["x"])
            y_yd = float(player["y"])
            previous = player_history.get(player_id)
            vx = vy = ax = ay = 0.0
            source = str(player.get("source", "estimated"))
            if previous is not None:
                dt = max(1e-6, frame_time - float(previous["time"]))
                raw_vx = (x_yd - float(previous["x"])) / dt
                raw_vy = (y_yd - float(previous["y"])) / dt
                if source == "estimated" or previous.get("source") == "estimated":
                    raw_vx = raw_vy = 0.0
                raw_vx, raw_vy = _limit_vec(raw_vx, raw_vy, GNN_MAX_PLAYER_SPEED_YD_S)

                measured_speed = player.get("speedYdS")
                raw_speed = _vec_len(raw_vx, raw_vy)
                if source == "observed" and measured_speed is not None and raw_speed > 1e-6:
                    speed = _clamp(float(measured_speed), 0.0, GNN_MAX_PLAYER_SPEED_YD_S)
                    raw_vx *= speed / raw_speed
                    raw_vy *= speed / raw_speed

                carry = 0.55 if source == "observed" else 0.75
                vx = carry * float(previous.get("vx", 0.0)) + (1.0 - carry) * raw_vx
                vy = carry * float(previous.get("vy", 0.0)) + (1.0 - carry) * raw_vy
                vx, vy = _limit_vec(vx, vy, GNN_MAX_PLAYER_SPEED_YD_S)
                ax = (vx - float(previous.get("vx", 0.0))) / dt
                ay = (vy - float(previous.get("vy", 0.0))) / dt
                ax, ay = _limit_vec(ax, ay, GNN_MAX_ACCEL_YD_S2)

            state = {
                "x": x_yd,
                "y": y_yd,
                "vx": vx,
                "vy": vy,
                "ax": ax,
                "ay": ay,
                "speed": _vec_len(vx, vy),
                "time": frame_time,
                "source": source,
            }
            states[player_id] = state
            player_history[player_id] = state

        ball = frame.get("ball")
        ball_state = None
        if ball and ball.get("x") is not None and ball.get("y") is not None:
            bx = float(ball["x"])
            by = float(ball["y"])
            bvx = bvy = 0.0
            if ball_history is not None:
                dt = max(1e-6, frame_time - float(ball_history["time"]))
                bvx = (bx - float(ball_history["x"])) / dt
                bvy = (by - float(ball_history["y"])) / dt
                bvx, bvy = _limit_vec(bvx, bvy, 35.0)
            ball_state = {
                "x": bx,
                "y": by,
                "vx": bvx,
                "vy": bvy,
                "speed": _vec_len(bvx, bvy),
                "time": frame_time,
            }
            ball_history = ball_state

        player_states_by_frame.append(states)
        ball_states_by_frame.append(ball_state)

    return player_states_by_frame, ball_states_by_frame


def _neighbor_payloads(players: list[dict], states: dict[str, dict], player: dict) -> list[dict]:
    origin = states[str(player["id"])]
    scored: list[tuple[float, dict, dict, float]] = []
    for other in players:
        other_id = str(other.get("id"))
        if other_id == str(player["id"]) or other_id not in states:
            continue
        other_state = states[other_id]
        dx = float(other_state["x"]) - float(origin["x"])
        dy = float(other_state["y"]) - float(origin["y"])
        distance = _vec_len(dx, dy)
        same_team = str(other.get("team")) == str(player.get("team"))
        confidence = float(other.get("confidence") or 0.0)
        base = -distance / 16.0
        if not same_team:
            base += 0.25
        base += 0.35 * confidence
        scored.append((distance, other, other_state, base))

    scored.sort(key=lambda item: item[0])
    nearby = scored[:GNN_NEIGHBOR_K]
    weights = _softmax([item[3] for item in nearby])
    out = []
    for (distance, other, other_state, _), weight in zip(nearby, weights):
        dx = float(other_state["x"]) - float(origin["x"])
        dy = float(other_state["y"]) - float(origin["y"])
        out.append(
            {
                "id": str(other["id"]),
                "team": str(other.get("team", "unknown")),
                "sameTeam": str(other.get("team")) == str(player.get("team")),
                "dx": _clean(dx, 3),
                "dy": _clean(dy, 3),
                "dvx": _clean(float(other_state.get("vx", 0.0)) - float(origin.get("vx", 0.0)), 3),
                "dvy": _clean(float(other_state.get("vy", 0.0)) - float(origin.get("vy", 0.0)), 3),
                "distYd": _clean(distance, 3),
                "weight": _clean(weight, 4),
            }
        )
    return out


def _soft_forces(
    player: dict,
    state: dict,
    neighbors: list[dict],
    frame: dict,
    pitch_width_yd: float,
    pitch_length_yd: float,
) -> dict:
    team = str(player.get("team", "unknown"))
    attack = _attack_sign(team)
    center_x = pitch_width_yd / 2.0
    ball = frame.get("ball")
    ball_fx = ball_fy = 0.0
    dist_ball = None
    ball_dir_x = ball_dir_y = 0.0

    if ball and ball.get("x") is not None and ball.get("y") is not None:
        bx = float(ball["x"])
        by = float(ball["y"])
        to_ball_x = bx - float(state["x"])
        to_ball_y = by - float(state["y"])
        dist_ball = _vec_len(to_ball_x, to_ball_y)
        ball_dir_x, ball_dir_y = _unit(to_ball_x, to_ball_y)
        possession = str(frame.get("possessionProxyTeam") or "unknown")
        if possession == team:
            ahead_x, ahead_y = _unit((center_x - bx) * 0.18, attack)
            ball_strength = 1.45 / (1.0 + dist_ball / 22.0)
            space_strength = 1.15 / (1.0 + dist_ball / 38.0)
            ball_fx = ball_dir_x * ball_strength + ahead_x * space_strength
            ball_fy = ball_dir_y * ball_strength + ahead_y * space_strength
        elif possession in ("home", "away"):
            target_x = bx * 0.72 + center_x * 0.28
            target_y = _clamp(by - attack * 8.0, 0.0, pitch_length_yd)
            defend_x, defend_y = _unit(target_x - float(state["x"]), target_y - float(state["y"]))
            defend_strength = 1.55 / (1.0 + _vec_len(target_x - float(state["x"]), target_y - float(state["y"])) / 30.0)
            ball_fx = defend_x * defend_strength
            ball_fy = defend_y * defend_strength
        else:
            ball_strength = 0.8 / (1.0 + dist_ball / 28.0)
            ball_fx = ball_dir_x * ball_strength
            ball_fy = ball_dir_y * ball_strength

    spacing_fx = spacing_fy = 0.0
    opponent_pressure = 0.0
    for neighbor in neighbors:
        dx = float(neighbor.get("dx") or 0.0)
        dy = float(neighbor.get("dy") or 0.0)
        distance = max(1e-6, float(neighbor.get("distYd") or _vec_len(dx, dy)))
        nx, ny = dx / distance, dy / distance
        weight = float(neighbor.get("weight") or 0.0)
        if bool(neighbor.get("sameTeam")):
            if distance < 8.0:
                strength = 0.85 * (8.0 - distance) / 8.0
                spacing_fx -= nx * strength * (0.6 + weight)
                spacing_fy -= ny * strength * (0.6 + weight)
            elif distance < 24.0:
                strength = 0.18 * (distance - 8.0) / 16.0
                spacing_fx += nx * strength * weight
                spacing_fy += ny * strength * weight
        else:
            close = max(0.0, 18.0 - distance) / 18.0
            opponent_pressure += close * weight
            strength = 1.55 * close + (0.18 * weight if distance < 28.0 else 0.0)
            spacing_fx -= nx * strength
            spacing_fy -= ny * strength

    bounds_fx = bounds_fy = 0.0
    margin = 5.5
    x = float(state["x"])
    y = float(state["y"])
    if x < margin:
        bounds_fx += 1.8 * (margin - x) / margin
    elif x > pitch_width_yd - margin:
        bounds_fx -= 1.8 * (x - (pitch_width_yd - margin)) / margin
    if y < margin:
        bounds_fy += 1.8 * (margin - y) / margin
    elif y > pitch_length_yd - margin:
        bounds_fy -= 1.8 * (y - (pitch_length_yd - margin)) / margin

    inertia_x = 0.74 * float(state.get("vx", 0.0))
    inertia_y = 0.74 * float(state.get("vy", 0.0))
    next_vx = inertia_x + ball_fx + spacing_fx + bounds_fx
    next_vy = inertia_y + ball_fy + spacing_fy + bounds_fy
    next_vx, next_vy = _limit_vec(next_vx, next_vy, GNN_MAX_PLAYER_SPEED_YD_S)

    return {
        "distBall": dist_ball,
        "ballDirX": ball_dir_x,
        "ballDirY": ball_dir_y,
        "opponentPressure": opponent_pressure,
        "inertia": {"x": inertia_x, "y": inertia_y},
        "ball": {"x": ball_fx, "y": ball_fy},
        "spacing": {"x": spacing_fx, "y": spacing_fy},
        "bounds": {"x": bounds_fx, "y": bounds_fy},
        "nextVelocity": {"vx": next_vx, "vy": next_vy, "speed": _vec_len(next_vx, next_vy)},
    }


def _option_fan(
    player: dict,
    state: dict,
    forces: dict,
    frame_time: float,
    pitch_width_yd: float,
    pitch_length_yd: float,
) -> tuple[list[dict], int, float]:
    next_v = forces["nextVelocity"]
    base_dx = float(next_v["vx"]) * GNN_OPTION_HORIZON_S
    base_dy = float(next_v["vy"]) * GNN_OPTION_HORIZON_S
    if _vec_len(base_dx, base_dy) < 1.2:
        base_dx = float(forces.get("ballDirX") or 0.0) * 2.2
        base_dy = float(forces.get("ballDirY") or 0.0) * 2.2
    ux, uy = _unit(base_dx, base_dy)
    if ux == 0.0 and uy == 0.0:
        uy = float(_attack_sign(str(player.get("team", "home"))))
    lx, ly = -uy, ux

    speed = float(state.get("speed") or 0.0)
    dist_ball = forces.get("distBall")
    pressure = float(forces.get("opponentPressure") or 0.0)
    confidence = float(player.get("confidence") or 0.0)
    ball_choice = 1.15 if dist_ball is not None and dist_ball < 22.0 else 0.0
    slow_choice = max(0.0, 1.2 - speed) * 0.45
    spread = 0.75 + pressure * 5.2 + ball_choice + slow_choice + (1.0 - confidence) * 0.35
    if speed > 3.0 and pressure < 0.08:
        spread *= 0.55
    spread = _clamp(spread, 0.55, 6.8)

    branch_noise = _stable_noise(f"{player.get('id')}:{int(frame_time // 20)}")
    committed = 0 if spread < 1.35 else (1 if branch_noise >= 0 else 2)
    candidate_offsets = [
        (base_dx, base_dy, 0.42),
        (base_dx + lx * spread, base_dy + ly * spread, 0.22),
        (base_dx - lx * spread, base_dy - ly * spread, 0.22),
        (base_dx * 0.65 + lx * spread * 1.55, base_dy * 0.65 + ly * spread * 1.55, 0.07),
        (base_dx * 0.65 - lx * spread * 1.55, base_dy * 0.65 - ly * spread * 1.55, 0.07),
    ]

    options = []
    for idx, (dx, dy, weight) in enumerate(candidate_offsets):
        ox, oy = _pitch_clamped_point(
            float(state["x"]) + dx,
            float(state["y"]) + dy,
            pitch_width_yd,
            pitch_length_yd,
        )
        options.append(
            {
                "x": _clean(ox, 2),
                "y": _clean(oy, 2),
                "weight": _clean(weight, 3),
                "committed": idx == committed,
            }
        )
    return options, committed, spread


def _ball_watch_payload(frame: dict, states: dict[str, dict]) -> list[dict]:
    ball = frame.get("ball")
    if not ball or ball.get("x") is None or ball.get("y") is None:
        return []
    bx = float(ball["x"])
    by = float(ball["y"])
    scored: list[tuple[float, dict, float]] = []
    for player in frame.get("players", []):
        player_id = str(player.get("id"))
        if player_id not in states:
            continue
        state = states[player_id]
        distance = _vec_len(float(state["x"]) - bx, float(state["y"]) - by)
        confidence = float(player.get("confidence") or 0.0)
        score = -distance / 18.0 + 0.25 * confidence
        scored.append((distance, player, score))
    scored.sort(key=lambda item: item[0])
    nearest = scored[:GNN_NEIGHBOR_K]
    weights = _softmax([item[2] for item in nearest])
    return [
        {
            "id": str(player["id"]),
            "team": str(player.get("team", "unknown")),
            "distYd": _clean(distance, 3),
            "weight": _clean(weight, 4),
        }
        for (distance, player, _), weight in zip(nearest, weights)
    ]


def _add_gnn_feel(
    frames: list[dict | None],
    pitch_width_yd: float,
    pitch_length_yd: float,
) -> None:
    player_states_by_frame, ball_states_by_frame = _state_for_replay_frames(frames)

    for frame, states, ball_state in zip(frames, player_states_by_frame, ball_states_by_frame):
        if not frame:
            continue
        players = [
            player
            for player in frame.get("players", [])
            if str(player.get("id")) in states
        ]
        focus_candidates: list[tuple[float, str]] = []

        for player in players:
            player_id = str(player["id"])
            state = states[player_id]
            neighbors = _neighbor_payloads(players, states, player)
            forces = _soft_forces(player, state, neighbors, frame, pitch_width_yd, pitch_length_yd)
            options, committed, spread = _option_fan(
                player,
                state,
                forces,
                float(frame.get("time") or 0.0),
                pitch_width_yd,
                pitch_length_yd,
            )

            player["vxYdS"] = _clean(state["vx"], 3)
            player["vyYdS"] = _clean(state["vy"], 3)
            player["axYdS2"] = _clean(state["ax"], 3)
            player["ayYdS2"] = _clean(state["ay"], 3)
            if player.get("speedYdS") is None:
                player["speedYdS"] = _clean(state["speed"], 3)

            next_velocity = forces["nextVelocity"]
            player["gnn"] = {
                "body": {
                    "xNorm": _clean(float(state["x"]) / pitch_width_yd, 4),
                    "yNorm": _clean(float(state["y"]) / pitch_length_yd, 4),
                    "vx": _clean(state["vx"], 3),
                    "vy": _clean(state["vy"], 3),
                    "speed": _clean(state["speed"], 3),
                    "ax": _clean(state["ax"], 3),
                    "ay": _clean(state["ay"], 3),
                },
                "ball": {
                    "distYd": _clean(forces["distBall"], 3),
                    "dirX": _clean(forces["ballDirX"], 4),
                    "dirY": _clean(forces["ballDirY"], 4),
                    "distGoal0Yd": _clean(float(state["y"]), 3),
                    "distGoalLYd": _clean(pitch_length_yd - float(state["y"]), 3),
                },
                "neighbors": neighbors,
                "forces": {
                    "inertia": {"x": _clean(forces["inertia"]["x"], 3), "y": _clean(forces["inertia"]["y"], 3)},
                    "ball": {"x": _clean(forces["ball"]["x"], 3), "y": _clean(forces["ball"]["y"], 3)},
                    "spacing": {"x": _clean(forces["spacing"]["x"], 3), "y": _clean(forces["spacing"]["y"], 3)},
                    "bounds": {"x": _clean(forces["bounds"]["x"], 3), "y": _clean(forces["bounds"]["y"], 3)},
                },
                "nextVelocity": {
                    "vx": _clean(next_velocity["vx"], 3),
                    "vy": _clean(next_velocity["vy"], 3),
                    "speed": _clean(next_velocity["speed"], 3),
                },
                "options": options,
                "committedOption": committed,
                "choiceSpreadYd": _clean(spread, 3),
            }

            dist_ball = forces.get("distBall")
            source_bonus = 1.4 if player.get("source") == "observed" else 0.0
            confidence = float(player.get("confidence") or 0.0)
            ball_bonus = 3.0 / (1.0 + (dist_ball or 80.0) / 14.0)
            focus_score = source_bonus + confidence + ball_bonus + float(spread) * 0.22
            focus_candidates.append((focus_score, player_id))

        ball_watch = _ball_watch_payload(frame, states)
        if frame.get("ball") and ball_state:
            frame["ball"]["vxYdS"] = _clean(ball_state["vx"], 3)
            frame["ball"]["vyYdS"] = _clean(ball_state["vy"], 3)
            if frame["ball"].get("speedYdS") is None:
                frame["ball"]["speedYdS"] = _clean(ball_state["speed"], 3)
        frame["gnn"] = {
            "focusPlayerId": max(focus_candidates, default=(0.0, ""))[1],
            "ballWatch": ball_watch,
        }


def _frame_images(out_dir: Path) -> dict[int, str]:
    image_dir = out_dir / "frames"
    if not image_dir.exists():
        return {}

    images: dict[int, str] = {}
    for path in image_dir.glob("frame_*.jpg"):
        try:
            frame_number = int(path.stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        images[frame_number - 1] = f"frames/{path.name}"
    return images


def _apply_causal_ghost_model(
    frames: list[dict | None],
    model_path: str,
    pitch_width_yd: float,
    pitch_length_yd: float,
) -> str:
    """Replace carried/default ghosts with an opt-in causal model rollout."""
    from ..ml.ghost_data import CameraState
    from ..ml.ghost_estimator import BallObservation, GhostStateEstimator
    from ..ml.slot_association import PlayerObservation

    estimator = GhostStateEstimator.from_checkpoint(model_path, device="cpu")
    previous_time: float | None = None
    for frame in frames:
        if frame is None:
            continue
        current_time = float(frame.get("time") or 0.0)
        dt = None if previous_time is None else max(current_time - previous_time, 1e-3)
        previous_time = current_time
        observations = []
        observed_points = []
        for player in frame.get("players", []):
            if player.get("source") != "observed":
                continue
            x, y = player.get("x"), player.get("y")
            if x is None or y is None:
                continue
            observed_points.append((float(x), float(y)))
            appearance = player.get("appearance")
            observations.append(
                PlayerObservation(
                    x=float(x), y=float(y), team=str(player.get("team", "unknown")),
                    tracker_id=player.get("observedTrackerId"),
                    # Do not trust the replay's old nearest-formation slot as an
                    # identity hint. The causal associator owns stable slots.
                    slot_id=None,
                    appearance=(np.asarray(appearance, dtype=float) if appearance is not None else None),
                    confidence=float(player.get("confidence", 1.0)),
                )
            )
        ball_payload = frame.get("ball")
        ball_observation = None
        if frame.get("ballObserved") and ball_payload and ball_payload.get("x") is not None:
            ball_observation = BallObservation(
                float(ball_payload["x"]), float(ball_payload["y"]), 1.0, "observed"
            )
        if observed_points:
            points = np.asarray(observed_points)
            center = np.nanmean(points, axis=0)
            longitudinal_span = float(np.ptp(points[:, 1])) if len(points) > 1 else pitch_length_yd * .4
            zoom = float(np.clip(longitudinal_span / max(pitch_length_yd, 1e-6), .2, 1.0))
        else:
            center = np.array([pitch_width_yd / 2, pitch_length_yd / 2])
            zoom = .5
        camera = CameraState(
            polygon_xy=np.zeros((4, 2), dtype=float), center_xy=center, zoom=zoom
        )
        estimate = estimator.step(observations, ball_observation, camera, dt=dt)
        previous = {str(player.get("id")): player for player in frame.get("players", [])}
        updated = []
        for player in estimate.players:
            payload = dict(previous.get(player.slot_id, {}))
            payload.update(
                {
                    "id": player.slot_id,
                    "slot": int(player.slot_id[1:]),
                    "team": player.team,
                    "x": _clean(player.x, 2), "y": _clean(player.y, 2),
                    "source": player.source,
                    "confidence": _clean(player.position_confidence, 3),
                    "identityConfidence": _clean(player.identity_confidence, 3),
                    "lastSeenS": _clean(current_time - player.missing_for_s, 3),
                    "missingForS": _clean(player.missing_for_s, 3),
                    "vxYdS": _clean(player.vx, 3), "vyYdS": _clean(player.vy, 3),
                    "covariance": player.covariance,
                }
            )
            updated.append(payload)
        frame["players"] = updated
        frame["observedPlayers"] = sum(p.source == "observed" for p in estimate.players)
        frame["ghostPlayers"] = sum(p.source != "observed" for p in estimate.players)
        frame["carriedPlayers"] = 0
        frame["estimatedPlayers"] = frame["ghostPlayers"]
        frame["ball"] = {
            "x": _clean(estimate.ball.x, 2), "y": _clean(estimate.ball.y, 2),
            "observed": estimate.ball.source == "observed",
            "source": estimate.ball.source,
            "confidence": _clean(estimate.ball.confidence, 3),
            "vxYdS": _clean(estimate.ball.vx, 3),
            "vyYdS": _clean(estimate.ball.vy, 3),
            "covariance": estimate.ball.covariance,
        }
    return estimator.model_version


def build_payload(
    db_path: Path,
    match_id: str,
    out_dir: Path,
    video_src: str | None = None,
    ghost_model_path: str | None = None,
) -> dict:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        summary = con.execute(
            "SELECT * FROM video_match_summary WHERE match_id = ?",
            [match_id],
        ).fetchdf()
        if summary.empty:
            raise ValueError(f"match_id not found in video_match_summary: {match_id}")
        summary_row = summary.iloc[0].to_dict()
        frame_features = _read_table(con, "video_frame_features", match_id)
        tracking = _read_table(con, "video_tracking", match_id)
    finally:
        con.close()

    frame_features = frame_features.sort_values("frame_index").reset_index(drop=True)
    frame_count = int(frame_features["frame_index"].max()) + 1
    time_s = [None] * frame_count
    period = [1] * frame_count
    frames = [None] * frame_count
    frame_images = _frame_images(out_dir)
    for row in frame_features.itertuples(index=False):
        i = int(row.frame_index)
        time_s[i] = _clean(row.time_s, 3)
        period[i] = int(row.period)

    pitch_width_yd = float(summary_row.get("pitch_width_yd") or 74.0)
    pitch_length_yd = float(summary_row.get("pitch_length_yd") or 115.0)
    players_by_frame = _players_by_frame(tracking, time_s, pitch_width_yd, pitch_length_yd)
    player_counts_by_frame = _player_source_counts(players_by_frame)
    for row in frame_features.itertuples(index=False):
        i = int(row.frame_index)
        ball_x = _clean(row.ball_x_yd, 2)
        ball_y = _clean(row.ball_y_yd, 2)
        source_counts = player_counts_by_frame.get(i, {})
        observed_players = int(source_counts.get("observed", 0))
        carried_players = int(source_counts.get("carried", 0))
        estimated_players = int(source_counts.get("estimated", 0))
        frames[i] = {
            "frame": i,
            "time": _clean(row.time_s, 3),
            "label": _time_label(row.time_s),
            "visiblePlayers": int(row.visible_players),
            "observedPlayers": observed_players,
            "ghostPlayers": carried_players + estimated_players,
            "carriedPlayers": carried_players,
            "estimatedPlayers": estimated_players,
            "visibleHome": int(row.visible_home),
            "visibleAway": int(row.visible_away),
            "ballObserved": bool(row.ball_observed),
            "nearestTeam": str(row.nearest_team),
            "nearestPlayer": str(row.nearest_player),
            "nearestDistanceYd": _clean(row.nearest_ball_distance_yd, 2),
            "possessionProxyTeam": str(row.possession_proxy_team),
            "ballWidthThird": str(row.ball_width_third),
            "ballLengthThird": str(row.ball_length_third),
            "ball": {
                "x": ball_x,
                "y": ball_y,
                "observed": bool(row.ball_observed),
                "speedYdS": _clean(row.ball_speed_yd_s, 3),
            }
            if ball_x is not None and ball_y is not None
            else None,
            "players": players_by_frame.get(i, []),
            "imageSrc": frame_images.get(i),
        }

    source_video = Path(str(summary_row["source_video"]))
    if video_src is None:
        video_src = _relpath(source_video, out_dir)

    diffs = np.diff([t for t in time_s if t is not None])
    sample_interval = float(np.nanmedian(diffs)) if len(diffs) else 0.0
    ghost_model_version = None
    if ghost_model_path:
        ghost_model_version = _apply_causal_ghost_model(
            frames, ghost_model_path, pitch_width_yd, pitch_length_yd
        )
    _add_gnn_feel(frames, pitch_width_yd, pitch_length_yd)
    video_duration_s = _clean(summary_row.get("duration_s"), 3)
    ffprobe_path = source_video.with_suffix(".ffprobe.json")
    if ffprobe_path.exists():
        try:
            ffprobe = json.loads(ffprobe_path.read_text())
            video_duration_s = _clean(ffprobe.get("format", {}).get("duration"), 3)
        except (OSError, json.JSONDecodeError):
            pass

    return {
        "meta": {
            "title": "Chelsea 0-0 Crystal Palace",
            "subtitle": "Full match side-by-side replay",
            "matchId": match_id,
            "videoSrc": video_src,
            "sourceVideo": str(source_video.resolve()),
            "frames": frame_count,
            "startLabel": _time_label(float(frame_features["time_s"].min())),
            "endLabel": _time_label(float(frame_features["time_s"].max())),
            "durationS": video_duration_s,
            "sampleIntervalS": _clean(sample_interval, 3),
            "sourceVideoFps": _clean(summary_row.get("source_video_fps"), 3),
            "outputFps": _clean(summary_row.get("output_fps"), 6),
            "stride": int(summary_row.get("stride", 0)),
            "trackedPlayers": PLAYER_SLOTS_PER_TEAM * 2,
            "playerSlots": PLAYER_SLOTS_PER_TEAM * 2,
            "detectorTracks": int(summary_row.get("tracked_players", 0)),
            "ballObservedPct": _clean(summary_row.get("ball_observed_pct"), 4),
            "meanVisiblePlayers": _clean(summary_row.get("mean_visible_players"), 3),
            "frameImages": len(frame_images),
            "playerLocationSources": ["observed", "carried", "estimated"],
            "ghostCarryWindowS": 0.0 if ghost_model_version else _clean(RECENT_CARRY_S, 1),
            "causalGhostModel": ghost_model_version,
            "playerLocationNote": (
                "Observed players are detector coordinates. Inferred ghosts come from "
                f"causal model {ghost_model_version} with uncertainty and are not ground truth."
                if ghost_model_version else
                "Observed players are detector coordinates. Carried and estimated ghosts "
                "are inferred placeholders and are not ground-truth tracking."
            ),
            "gnnFeel": {
                "nodeFeatures": 15,
                "playerNeighborK": GNN_NEIGHBOR_K,
                "optionHorizonS": GNN_OPTION_HORIZON_S,
                "playerLayer": "players-only kNN attention neighborhood",
                "ballLayer": "ball watches nearest player embeddings",
                "dynamics": ["inertia", "ball_pull", "opponent_spacing", "pitch_bounds"],
                "roleModel": "slot-shape display prior only; learned role is not modeled",
            },
        },
        "pitch": {
            "widthYards": _clean(pitch_width_yd, 2),
            "lengthYards": _clean(pitch_length_yd, 2),
        },
        "clock": {
            "time": time_s,
            "period": period,
        },
        "frames": frames,
    }


def export_video_replay(
    db_path: Path = DEFAULT_DB,
    match_id: str = DEFAULT_MATCH_ID,
    out_dir: Path = DEFAULT_OUT,
    video_src: str | None = None,
    ghost_model_path: str | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = build_payload(
        db_path, match_id, out_dir, video_src=video_src,
        ghost_model_path=ghost_model_path,
    )

    data_path = out_dir / "replay_data.js"
    with data_path.open("w") as f:
        f.write("window.REPLAY_DATA=")
        json.dump(payload, f, separators=(",", ":"), allow_nan=False)
        f.write(";\n")

    shutil.copyfile(TEMPLATE, out_dir / "index.html")
    print(f"exported side-by-side replay -> {out_dir / 'index.html'}")
    observed_total = sum((frame or {}).get("observedPlayers", 0) for frame in payload["frames"])
    ghost_total = sum((frame or {}).get("ghostPlayers", 0) for frame in payload["frames"])
    print(
        f"frames={payload['meta']['frames']} observed_points={observed_total} "
        f"ghost_points={ghost_total} "
        f"player_slots={payload['meta']['playerSlots']} "
        f"video={payload['meta']['videoSrc']}"
    )
    return out_dir / "index.html"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--match-id", default=DEFAULT_MATCH_ID)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--video-src", default=None)
    parser.add_argument(
        "--ghost-model", default=None,
        help="opt-in causal ghost checkpoint; old replay remains default until release gates pass",
    )
    args = parser.parse_args(argv)
    export_video_replay(
        args.db, args.match_id, args.out, video_src=args.video_src,
        ghost_model_path=args.ghost_model,
    )


if __name__ == "__main__":
    main()

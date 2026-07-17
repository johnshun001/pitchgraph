"""SoccerTrack v2 GSR/BAS loader normalized for causal ghost training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import ijson
import numpy as np

M_TO_YD = 1.0936133
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
SOURCE_FPS = 25.0
# The release documentation explicitly permits coordinates outside the field
# (for example, a player taking a throw-in).  Values farther than this generous
# apron are treated as likely schema/unit corruption rather than ordinary play.
PLAUSIBLE_OUTSIDE_APRON_YD = 25.0


@dataclass(frozen=True)
class BallEvent:
    half: int
    time_s: float
    label: str
    team: str | None
    player_id: str | None


@dataclass
class TrackingHalf:
    match_id: str
    half: int
    fps: float
    positions: np.ndarray  # [T,22,2], pitchgraph yards: x=width, y=length
    active: np.ndarray  # [T,22]
    player_ids: np.ndarray  # [T,22] object strings
    teams: np.ndarray  # [22], 0/1
    roles: np.ndarray  # [T,22], 0 player / 1 goalkeeper
    times_s: np.ndarray
    events: tuple[BallEvent, ...]

    @property
    def pitch_width_yd(self) -> float:
        return PITCH_WIDTH_M * M_TO_YD

    @property
    def pitch_length_yd(self) -> float:
        return PITCH_LENGTH_M * M_TO_YD


def list_matches(root: str | Path) -> list[str]:
    base = Path(root) / "gsr"
    return sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else []


def release_split(match_ids: Iterable[str]) -> dict[str, list[str]]:
    """Deterministic 7/1/2 match split for the ten-file public release."""
    ids = sorted(set(str(x) for x in match_ids))
    if len(ids) < 4:
        raise ValueError("at least four matches are required for a match-level split")
    return {"train": ids[:-3], "val": ids[-3:-2], "test": ids[-2:]}


def _identity(record: dict) -> str:
    player_id = record.get("player_id")
    if player_id not in (None, ""):
        return str(player_id)
    jersey = record.get("jersey_number")
    if jersey is not None:
        return f"{record.get('team_side')}:{jersey}"
    return f"track:{record.get('team_side')}:{record['track_id']}"


def _normalize_record(row: dict) -> dict | None:
    """Accept both documented flat GSR and released SoccerNet-style GSR."""
    if "attributes" not in row:
        return row
    if row.get("supercategory") != "object":
        return None
    attributes = row.get("attributes") or {}
    bbox = row.get("bbox_pitch") or {}
    x = bbox.get("x_bottom_middle")
    y = bbox.get("y_bottom_middle")
    if x is None or y is None:
        return None
    raw_image_id = int(row["image_id"])
    # Released IDs encode clip/video in the high digits; the final six digits
    # are a one-based frame counter (e.g. 3000002 -> frame index 1).
    frame_id = raw_image_id % 1_000_000 - 1 if raw_image_id >= 1_000_000 else raw_image_id
    jersey = attributes.get("jersey")
    try:
        jersey = int(jersey) if jersey not in (None, "", "null") else None
    except (TypeError, ValueError):
        jersey = None
    return {
        "image_id": frame_id,
        "track_id": row.get("track_id", row.get("id", 0)),
        "player_id": attributes.get("player_id"),
        "role": attributes.get("role"),
        "jersey_number": jersey,
        "team_side": attributes.get("team"),
        "x": float(x),
        "y": float(y),
        "bbox_image": row.get("bbox_image"),
    }


def _pitchgraph_xy(record: dict) -> np.ndarray:
    """Official centre-origin metres -> pitchgraph corner-origin yards."""
    length = (float(record["x"]) + PITCH_LENGTH_M / 2) * M_TO_YD
    width = (float(record["y"]) + PITCH_WIDTH_M / 2) * M_TO_YD
    return np.array([width, length], dtype=np.float32)


def _initial_slot_map(records: list[dict]) -> dict[str, int]:
    by_team: dict[str, list[dict]] = {"left": [], "right": []}
    seen: set[str] = set()
    for row in records:
        team = row.get("team_side")
        if team not in by_team or row.get("role") not in {"player", "goalkeeper"}:
            continue
        ident = _identity(row)
        if ident in seen:
            continue
        seen.add(ident)
        by_team[team].append(row)
    out: dict[str, int] = {}
    for team_index, team in enumerate(("left", "right")):
        ordered = sorted(
            by_team[team],
            key=lambda r: (
                0 if r.get("role") == "goalkeeper" else 1,
                _pitchgraph_xy(r)[1] if team == "left" else -_pitchgraph_xy(r)[1],
                _pitchgraph_xy(r)[0],
                _identity(r),
            ),
        )[:11]
        for local, row in enumerate(ordered):
            out[_identity(row)] = team_index * 11 + local
    return out


def _parse_events(path: Path) -> tuple[BallEvent, ...]:
    if not path.exists():
        return ()
    raw = json.loads(path.read_text())
    rows = raw.get("actions", raw.get("annotations", raw if isinstance(raw, list) else []))
    events = []
    for row in rows:
        game_time = str(row.get("gameTime", "1 - 00:00"))
        if " - " in game_time:
            half_str, _clock = game_time.split(" - ", 1)
            half = int(half_str)
        else:
            # One released match appends a third 45-minute period without a
            # half prefix. Preserve it as half 3 so the two-half loader can
            # reject it instead of silently misaligning it.
            minute = int(game_time.split(":", 1)[0])
            half = 1 if minute < 45 else 2 if minute < 90 else 3
        global_s = float(row.get("position", 0)) / 1000.0
        local_s = max(0.0, global_s - (half - 1) * 45 * 60)
        events.append(
            BallEvent(
                half=half,
                time_s=local_s,
                label=str(row.get("label", "Unknown")).title(),
                team=row.get("team"),
                player_id=None if row.get("player_id") is None else str(row["player_id"]),
            )
        )
    return tuple(sorted(events, key=lambda event: (event.half, event.time_s)))


def load_events(root: str | Path, match_id: str, half: int | None = None) -> tuple[BallEvent, ...]:
    events = _parse_events(
        Path(root) / "bas" / str(match_id) / f"{match_id}_12_class_events.json"
    )
    return events if half is None else tuple(event for event in events if event.half == half)


def _coordinate_summary(values: np.ndarray, width: float, length: float) -> dict:
    """Summarize legal off-pitch samples separately from implausible values."""
    if not len(values):
        return {
            "coordinate_range_yd": None,
            "outside_pitch_samples": 0,
            "outside_pitch_pct": 0.0,
            "extreme_coordinate_violations": 0,
        }
    outside = (
        (values[:, 0] < 0)
        | (values[:, 0] > width)
        | (values[:, 1] < 0)
        | (values[:, 1] > length)
    )
    apron = PLAUSIBLE_OUTSIDE_APRON_YD
    extreme = (
        (values[:, 0] < -apron)
        | (values[:, 0] > width + apron)
        | (values[:, 1] < -apron)
        | (values[:, 1] > length + apron)
    )
    return {
        "coordinate_range_yd": {
            "x_width": [round(float(values[:, 0].min()), 3), round(float(values[:, 0].max()), 3)],
            "y_length": [round(float(values[:, 1].min()), 3), round(float(values[:, 1].max()), 3)],
        },
        "outside_pitch_samples": int(outside.sum()),
        "outside_pitch_pct": round(float(outside.mean() * 100), 5),
        "extreme_coordinate_violations": int(extreme.sum()),
    }


def load_half(
    root: str | Path,
    match_id: str,
    half: int,
    fps_out: float = 10.0,
) -> TrackingHalf:
    """Load one half, causally maintaining 11 active roster slots per team."""
    root = Path(root)
    suffix = "1st" if half == 1 else "2nd"
    path = root / "gsr" / str(match_id) / f"{match_id}_{suffix}.json"
    slot_of: dict[str, int] = {}
    last_seen = np.full(22, -1, dtype=np.int64)
    pos_rows: list[np.ndarray] = []
    active_rows: list[np.ndarray] = []
    id_rows: list[np.ndarray] = []
    role_rows: list[np.ndarray] = []
    source_ids: list[int] = []

    def append_sample(frame_id: int, rows: list[dict]) -> None:
        ti = len(pos_rows)
        if not slot_of and rows:
            slot_of.update(_initial_slot_map(rows))
        pos_t = np.full((22, 2), np.nan, dtype=np.float32)
        active_t = np.zeros(22, dtype=bool)
        ids_t = np.full(22, "", dtype=object)
        roles_t = np.zeros(22, dtype=np.int8)
        current_ids = {_identity(row) for row in rows}
        for row in rows:
            ident = _identity(row)
            team_idx = 0 if row["team_side"] == "left" else 1
            if ident not in slot_of:
                lo, hi = team_idx * 11, team_idx * 11 + 11
                candidates = [
                    slot for slot in range(lo, hi)
                    if not any(owner == slot and pid in current_ids for pid, owner in slot_of.items())
                ]
                if not candidates:
                    continue
                slot = min(candidates, key=lambda idx: last_seen[idx])
                for pid, owner in list(slot_of.items()):
                    if owner == slot:
                        del slot_of[pid]
                slot_of[ident] = slot
            slot = slot_of[ident]
            pos_t[slot] = _pitchgraph_xy(row)
            active_t[slot] = True
            ids_t[slot] = ident
            roles_t[slot] = int(row.get("role") == "goalkeeper")
            last_seen[slot] = ti

        # Persist the active identity through temporary annotation gaps.  The
        # position stays NaN so visibility and label truth remain distinct.
        for ident, slot in slot_of.items():
            if last_seen[slot] >= 0 and ti - last_seen[slot] <= int(30 * fps_out):
                active_t[slot] = True
                if not ids_t[slot]:
                    ids_t[slot] = ident
        pos_rows.append(pos_t)
        active_rows.append(active_t)
        id_rows.append(ids_t)
        role_rows.append(roles_t)
        source_ids.append(frame_id)

    # Stream multi-gigabyte GSR arrays. Loading one JSON half with json.loads can
    # exceed the 16 GB target machine even though the numeric output is small.
    sample_index = 0
    next_source = int(round(sample_index * SOURCE_FPS / fps_out))
    current_frame: int | None = None
    frame_rows: list[dict] = []

    def flush(frame_id: int, rows: list[dict]) -> None:
        nonlocal sample_index, next_source
        while next_source < frame_id:
            append_sample(next_source, [])
            sample_index += 1
            next_source = int(round(sample_index * SOURCE_FPS / fps_out))
        if next_source == frame_id:
            append_sample(frame_id, rows)
            sample_index += 1
            next_source = int(round(sample_index * SOURCE_FPS / fps_out))

    with path.open("rb") as handle:
        first = handle.read(64).lstrip()[:1]
        handle.seek(0)
        item_path = "item" if first == b"[" else "annotations.item"
        for raw_row in ijson.items(handle, item_path):
            row = _normalize_record(raw_row)
            if row is None:
                continue
            if row.get("role") not in {"player", "goalkeeper"} or row.get("team_side") not in {"left", "right"}:
                continue
            frame_id = int(row["image_id"])
            if current_frame is None:
                current_frame = frame_id
            if frame_id != current_frame:
                flush(current_frame, frame_rows)
                current_frame, frame_rows = frame_id, []
            frame_rows.append(row)
    if current_frame is None:
        raise ValueError(f"no player records in {path}")
    flush(current_frame, frame_rows)

    pos = np.stack(pos_rows)
    active = np.stack(active_rows)
    ids = np.stack(id_rows)
    roles = np.stack(role_rows)
    times_s = np.asarray(source_ids, dtype=np.float64) / SOURCE_FPS

    # Common attacking direction: team 0 (official "left") attacks +length.
    # Width orientation is retained; only the corner-origin conversion is needed.
    events = tuple(
        event for event in load_events(root, match_id)
        if event.half == half and event.time_s <= times_s[-1] + 1.0
    )
    return TrackingHalf(
        match_id=str(match_id),
        half=half,
        fps=float(fps_out),
        positions=pos,
        active=active,
        player_ids=ids,
        teams=np.repeat(np.arange(2, dtype=np.int8), 11),
        roles=roles,
        times_s=times_s,
        events=events,
    )


def validate_release(root: str | Path, fps_out: float = 10.0) -> dict:
    """Validate schema, coordinates, identities, timing, and release split."""
    root = Path(root)
    match_ids = list_matches(root)
    report = {
        "match_ids": match_ids,
        "split": release_split(match_ids),
        "halves": [],
        "coordinate_policy": (
            "Off-pitch coordinates are legal in SoccerTrack v2 and are reported separately; "
            f"only samples more than {PLAUSIBLE_OUTSIDE_APRON_YD:g} yd beyond the field fail validation."
        ),
    }
    width = PITCH_WIDTH_M * M_TO_YD
    length = PITCH_LENGTH_M * M_TO_YD
    for match_id in match_ids:
        for half in (1, 2):
            suffix = "1st" if half == 1 else "2nd"
            source_path = root / "gsr" / match_id / f"{match_id}_{suffix}.json"
            if not source_path.exists():
                report["halves"].append(
                    {"match_id": match_id, "half": half, "missing": True, "path": str(source_path)}
                )
                continue
            item = load_half(root, match_id, half, fps_out=fps_out)
            finite = np.isfinite(item.positions).all(axis=2)
            values = item.positions[finite]
            duplicate_identity_frames = 0
            for frame_ids in item.player_ids:
                present_ids = [str(value) for value in frame_ids if value]
                duplicate_identity_frames += int(len(present_ids) != len(set(present_ids)))
            substitutions = 0
            for slot in range(22):
                sequence = [str(value) for value in item.player_ids[:, slot] if value]
                substitutions += sum(left != right for left, right in zip(sequence, sequence[1:]))
            coordinate_summary = _coordinate_summary(values, width, length)
            event_out_of_range = sum(event.time_s > item.times_s[-1] + 1 for event in item.events)
            report["halves"].append(
                {
                    "match_id": match_id,
                    "half": half,
                    "frames_10hz": len(item.times_s),
                    "duration_s": round(float(item.times_s[-1]), 1),
                    "mean_labeled_players": round(float(finite.sum(1).mean()), 3),
                    "mean_active_slots": round(float(item.active.sum(1).mean()), 3),
                    "max_labeled_players": int(finite.sum(1).max()),
                    "frames_missing_any_player_label": int((finite.sum(1) < 22).sum()),
                    "duplicate_identity_frames": duplicate_identity_frames,
                    "slot_identity_changes": int(substitutions),
                    **coordinate_summary,
                    "events": len(item.events),
                    "events_out_of_range": int(event_out_of_range),
                }
            )
    report["valid"] = all(
        not row.get("missing", False)
        and row["extreme_coordinate_violations"] == 0
        and row["events_out_of_range"] == 0
        and row["duplicate_identity_frames"] == 0
        and row["max_labeled_players"] <= 22
        for row in report["halves"]
    )
    return report

"""Export picture sheets for Metrica Sample Game 2.

Creates:
  - every-5-minute contact sheet
  - goal contact sheet
  - non-goal shot / scoring-chance contact sheet
  - all-shots contact sheet
  - pass-style example contact sheet

Run:
    python -m pitchgraph.scripts.export_game_pictures data/ml/game_pictures
"""

from __future__ import annotations

from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from .. import load_metrica
from ..ml.dataset import build_arrays
from .full_game_demo import _draw_frame, _to_px
from ..ml.outcomes import align_events, tracking_raw_frames


HOME = "data/metrica/Sample_Game_2_Home.csv"
AWAY = "data/metrica/Sample_Game_2_Away.csv"
EVENTS = "data/metrica/Sample_Game_2_Events.csv"


def _mmss(seconds: float) -> str:
    minutes = int(seconds // 60)
    sec = seconds - 60 * minutes
    return f"{minutes:02d}:{sec:04.1f}"


def _overlay_label(img, lines):
    out = img.copy()
    h, w = out.shape[:2]
    pad = 12
    line_h = 24
    box_h = pad * 2 + line_h * len(lines)
    cv2.rectangle(out, (0, h - box_h), (w, h), (0, 0, 0), -1)
    y = h - box_h + pad + 17
    for i, text in enumerate(lines):
        cv2.putText(
            out,
            str(text)[:95],
            (pad, y + i * line_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    return out


def _safe_text(value, default=""):
    return value if isinstance(value, str) and value else default


def _event_lines(row, clock, prefix):
    frame = int(row["sample_frame"])
    subtype = _safe_text(row.get("Subtype"), prefix)
    player = _safe_text(row.get("From"), "unknown player")
    return [
        f"{prefix}: {row['Team']} {subtype}",
        f"{clock.label(frame)} | event time {_mmss(float(row['Start Time [s]']))} | {player} | sample frame {frame}",
    ]


def _event_point(row, x_col, y_col, cfg):
    try:
        x_norm = float(row.get(x_col))
        y_norm = float(row.get(y_col))
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(x_norm) and np.isfinite(y_norm)):
        return None
    return float(y_norm) * cfg.width_yards, float(x_norm) * cfg.length_yards


def _pitch_geometry(img, cfg):
    height, width = img.shape[:2]
    margin = 55
    pitch_h = height - 2 * margin - 30
    pitch_w = int(round(pitch_h * cfg.width_yards / cfg.length_yards))
    x_margin = (width - pitch_w) // 2
    return x_margin, pitch_w, pitch_h


def _draw_dashed_line(img, start, end, color, thickness, dash_px, gap_px):
    a = np.array(start, dtype=float)
    b = np.array(end, dtype=float)
    length = float(np.linalg.norm(b - a))
    if length < 1:
        return
    direction = (b - a) / length
    t = 0.0
    while t < length:
        seg_start = a + direction * t
        seg_end = a + direction * min(t + dash_px, length)
        cv2.line(
            img,
            tuple(np.round(seg_start).astype(int)),
            tuple(np.round(seg_end).astype(int)),
            color,
            thickness,
            cv2.LINE_AA,
        )
        t += dash_px + gap_px


def _is_aerial(row) -> bool:
    subtype = _safe_text(row.get("Subtype"), "").upper()
    return any(token in subtype for token in ("HEAD", "AERIAL", "DEEP", "CROSS"))


def _draw_event_action(img, row, cfg):
    start = _event_point(row, "Start X", "Start Y", cfg)
    end = _event_point(row, "End X", "End Y", cfg)
    if start is None or end is None:
        return img

    x_margin, pitch_w, pitch_h = _pitch_geometry(img, cfg)
    a = _to_px(start[0], start[1], cfg, x_margin, pitch_w, pitch_h)
    b = _to_px(end[0], end[1], cfg, x_margin, pitch_w, pitch_h)
    event_type = str(row.get("Type", "")).upper()

    if event_type == "SHOT":
        cv2.arrowedLine(img, a, b, (0, 230, 255), 6, cv2.LINE_AA, tipLength=0.08)
    elif event_type == "PASS" and _is_aerial(row):
        _draw_dashed_line(img, a, b, (255, 230, 170), 4, dash_px=22, gap_px=13)
        cv2.circle(img, b, 5, (255, 230, 170), -1, cv2.LINE_AA)
    elif event_type == "PASS":
        _draw_dashed_line(img, a, b, (230, 230, 230), 4, dash_px=5, gap_px=8)
        cv2.circle(img, b, 4, (230, 230, 230), -1, cv2.LINE_AA)
    return img


def _write_event_images(df, prefix, folder_name, out_dir, cfg, clock, pos, team, is_ball):
    folder = out_dir / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    records = []
    for idx, row in enumerate(df.to_dict("records"), start=1):
        frame = max(0, min(int(row["sample_frame"]), pos.shape[0] - 1))
        img = _draw_frame(pos, team, is_ball, cfg, clock, frame, size=(900, 1200), trail=0)
        img = _draw_event_action(img, row, cfg)
        img = _overlay_label(img, _event_lines(row, clock, prefix))
        subtype = _safe_text(row.get("Subtype"), prefix.lower())
        safe_subtype = subtype.lower().replace(" ", "_").replace("/", "_")
        name = f"{idx:02d}_{row['Team'].lower()}_{safe_subtype}_frame_{frame:05d}.png"
        path = folder / name
        cv2.imwrite(str(path), img)
        paths.append(path)
        records.append(
            {
                "image": str(path),
                "team": row["Team"],
                "type": row["Type"],
                "subtype": subtype,
                "period": int(row["Period"]),
                "start_frame_raw": int(row["Start Frame"]),
                "sample_frame": frame,
                "event_time_s": float(row["Start Time [s]"]),
                "clock_label": clock.label(frame),
                "from_player": row.get("From"),
            }
        )
    return paths, pd.DataFrame(records)


def _contact_sheet(paths, out_path, title, thumb_size=(360, 480), cols=3):
    if not paths:
        return
    thumbs = []
    for path in paths:
        im = Image.open(path).convert("RGB")
        im.thumbnail(thumb_size)
        canvas = Image.new("RGB", thumb_size, (12, 12, 12))
        x = (thumb_size[0] - im.width) // 2
        y = (thumb_size[1] - im.height) // 2
        canvas.paste(im, (x, y))
        thumbs.append(canvas)

    rows = int(np.ceil(len(thumbs) / cols))
    title_h = 48
    sheet = Image.new("RGB", (cols * thumb_size[0], rows * thumb_size[1] + title_h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 14), title, fill=(245, 245, 245))
    for i, thumb in enumerate(thumbs):
        x = (i % cols) * thumb_size[0]
        y = title_h + (i // cols) * thumb_size[1]
        sheet.paste(ImageOps.expand(thumb, border=1, fill=(80, 80, 80)), (x, y))
    sheet.save(out_path)


def export_game_pictures(out_dir="data/ml/game_pictures"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for generated_dir in ["goals", "scoring_chances", "all_shots", "pass_examples"]:
        path = out / generated_dir
        if path.exists():
            shutil.rmtree(path)

    src_contact = Path("data/ml/snapshots_5min/contact_sheet_5min.png")
    if src_contact.exists():
        shutil.copyfile(src_contact, out / "01_every_5_minutes_contact_sheet.png")

    cfg, players, ball, clock = load_metrica(HOME, AWAY, fps_out=5.0)
    pos, team, is_ball = build_arrays(players, ball)
    raw_frames = tracking_raw_frames(HOME, fps_out=5.0)
    events = pd.read_csv(EVENTS)
    aligned = align_events(events, raw_frames)
    shots = aligned[aligned["Type"].astype(str).eq("SHOT")].copy()
    shots["is_goal"] = shots["Subtype"].fillna("").astype(str).str.contains("GOAL", case=False, na=False)
    goals = shots[shots["is_goal"]].copy()
    non_goal_shots = shots[~shots["is_goal"]].copy()
    passes = aligned[aligned["Type"].astype(str).eq("PASS")].copy()
    aerial_mask = passes.apply(_is_aerial, axis=1)
    pass_examples = pd.concat(
        [passes[aerial_mask].head(12), passes[~aerial_mask].head(12)],
        ignore_index=True,
    ).sort_values("Start Time [s]")

    goal_paths, goal_index = _write_event_images(
        goals, "GOAL", "goals", out, cfg, clock, pos, team, is_ball
    )
    chance_paths, chance_index = _write_event_images(
        non_goal_shots, "CHANCE", "scoring_chances", out, cfg, clock, pos, team, is_ball
    )
    shot_paths, shot_index = _write_event_images(
        shots, "SHOT", "all_shots", out, cfg, clock, pos, team, is_ball
    )
    pass_paths, pass_index = _write_event_images(
        pass_examples, "PASS", "pass_examples", out, cfg, clock, pos, team, is_ball
    )

    _contact_sheet(goal_paths, out / "02_goals_contact_sheet.png", "Metrica Sample Game 2 - Goals")
    _contact_sheet(
        chance_paths,
        out / "03_scoring_chances_contact_sheet.png",
        "Metrica Sample Game 2 - Non-goal shots / chances",
    )
    _contact_sheet(shot_paths, out / "04_all_shots_contact_sheet.png", "Metrica Sample Game 2 - All shots")
    _contact_sheet(
        pass_paths,
        out / "05_pass_style_examples_contact_sheet.png",
        "Metrica Sample Game 2 - Pass style examples",
    )

    goal_index.to_csv(out / "goals_index.csv", index=False)
    chance_index.to_csv(out / "scoring_chances_index.csv", index=False)
    shot_index.to_csv(out / "all_shots_index.csv", index=False)
    pass_index.to_csv(out / "pass_examples_index.csv", index=False)

    summary = pd.DataFrame(
        [
            {
                "game": "Metrica Sample Game 2",
                "source": "Metrica Sports sample-data, anonymized Home vs Away",
                "home_goals": int((goals["Team"] == "Home").sum()),
                "away_goals": int((goals["Team"] == "Away").sum()),
                "shots": int(len(shots)),
                "non_goal_shots": int(len(non_goal_shots)),
                "goal_images": int(len(goal_paths)),
                "chance_images": int(len(chance_paths)),
                "pass_example_images": int(len(pass_paths)),
            }
        ]
    )
    summary.to_csv(out / "game_picture_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"wrote -> {out}")
    return out


if __name__ == "__main__":
    import sys

    export_game_pictures(sys.argv[1] if len(sys.argv) > 1 else "data/ml/game_pictures")

"""Render the static side-by-side replay into a shareable MP4.

This creates a compressed review recording from the replay bundle exported by
``pitchgraph.scripts.export_video_replay``. It uses one real broadcast frame per
stored replay sample, so the whole match is represented without waiting for a
real-time screen recording.

Run:
    python -m pitchgraph.scripts.render_replay_recording
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DEFAULT_REPLAY_DIR = Path("data/chelsea/side_by_side_replay")
DEFAULT_OUT = DEFAULT_REPLAY_DIR / "chelsea_side_by_side_full_match_review.mp4"

BG = "#090c10"
SURFACE = "#10151b"
SURFACE_2 = "#141b22"
LINE = "#26313b"
TEXT = "#eef3f7"
MUTED = "#8d9aa6"
HOME = "#2ddf7f"
AWAY = "#ffcc4d"
BALL = "#f4f7fb"
ACCENT = "#5ec8ff"
PITCH = "#13261f"
PITCH_ALT = "#193326"
OPTION_RGB = (240, 200, 75)
COMMIT_RGB = (255, 240, 168)
HOME_RGB = (45, 223, 127)
AWAY_RGB = (255, 204, 77)
ACCENT_RGB = (94, 200, 255)
SENSE_MATE_RGB = (94, 200, 255)
SENSE_OPPONENT_RGB = (255, 109, 92)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


FONT_12 = _load_font(12)
FONT_13 = _load_font(13)
FONT_14 = _load_font(14)
FONT_18 = _load_font(18, bold=True)
FONT_24 = _load_font(24, bold=True)


def _load_replay_data(replay_dir: Path) -> dict:
    data_text = (replay_dir / "replay_data.js").read_text()
    match = re.match(r"window\.REPLAY_DATA=(.*);\s*$", data_text, re.S)
    if not match:
        raise ValueError(f"Could not parse replay data: {replay_dir / 'replay_data.js'}")
    return json.loads(match.group(1))


def _resize_cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "#000000")
    canvas.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return canvas


def _pitch_rect(size: tuple[int, int], pitch: dict) -> tuple[float, float, float, float]:
    width, height = size
    pad = 22
    avail_w = max(120, width - pad * 2)
    avail_h = max(120, height - pad * 2)
    ratio = pitch["lengthYards"] / pitch["widthYards"]
    rect_w = avail_w
    rect_h = rect_w / ratio
    if rect_h > avail_h:
        rect_h = avail_h
        rect_w = rect_h * ratio
    return ((width - rect_w) / 2, (height - rect_h) / 2, rect_w, rect_h)


def _to_screen(pos: dict, rect: tuple[float, float, float, float], pitch: dict) -> tuple[float, float]:
    x, y, w, h = rect
    return (
        x + (float(pos["y"]) / pitch["lengthYards"]) * w,
        y + (float(pos["x"]) / pitch["widthYards"]) * h,
    )


def _line(
    draw: ImageDraw.ImageDraw,
    rect: tuple[float, float, float, float],
    pitch: dict,
    y1: float,
    x1: float,
    y2: float,
    x2: float,
    fill: str,
    width: int = 1,
) -> None:
    draw.line([_to_screen({"x": x1, "y": y1}, rect, pitch), _to_screen({"x": x2, "y": y2}, rect, pitch)], fill=fill, width=width)


def _ellipse(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    radius: float,
    fill: str | None = None,
    outline: str | None = None,
    width: int = 1,
) -> None:
    x, y = center
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill, outline=outline, width=width)


def _rgba(rgb: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    return (*rgb, int(max(0.0, min(1.0, alpha)) * 255))


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    fill: tuple[int, int, int, int],
    width: int,
) -> None:
    draw.line([start, end], fill=fill, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    size = max(4.0, width * 2.8)
    head = [
        end,
        (end[0] - math.cos(angle - 0.62) * size, end[1] - math.sin(angle - 0.62) * size),
        (end[0] - math.cos(angle + 0.62) * size, end[1] - math.sin(angle + 0.62) * size),
    ]
    draw.polygon(head, fill=fill)


def _draw_ball_watch(
    draw: ImageDraw.ImageDraw,
    frame: dict,
    point_by_id: dict[str, dict],
    rect: tuple[float, float, float, float],
    pitch: dict,
) -> None:
    ball = frame.get("ball")
    watch = frame.get("gnn", {}).get("ballWatch", [])
    if not ball or not watch:
        return
    ball_screen = _to_screen(ball, rect, pitch)
    for item in watch:
        point = point_by_id.get(str(item.get("id")))
        if not point:
            continue
        weight = float(item.get("weight") or 0.0)
        draw.line(
            [ball_screen, point["screen"]],
            fill=_rgba(ACCENT_RGB, 0.14 + weight * 0.58),
            width=max(1, int(round(1 + weight * 4))),
        )


def _draw_attention_neighborhood(
    draw: ImageDraw.ImageDraw,
    focus: dict | None,
    point_by_id: dict[str, dict],
) -> None:
    if not focus:
        return
    for edge in focus["player"].get("gnn", {}).get("neighbors", []):
        target = point_by_id.get(str(edge.get("id")))
        if not target:
            continue
        weight = float(edge.get("weight") or 0.0)
        rgb = SENSE_MATE_RGB if edge.get("sameTeam") else SENSE_OPPONENT_RGB
        draw.line(
            [focus["screen"], target["screen"]],
            fill=_rgba(rgb, 0.22 + weight * 0.72),
            width=max(1, int(round(1 + weight * 5))),
        )


def _draw_option_fan(
    draw: ImageDraw.ImageDraw,
    point: dict,
    rect: tuple[float, float, float, float],
    pitch: dict,
    is_focus: bool,
) -> None:
    options = point["player"].get("gnn", {}).get("options", [])
    for option in options:
        target = _to_screen(option, rect, pitch)
        weight = float(option.get("weight") or 0.1)
        committed = bool(option.get("committed"))
        alpha = (0.92 if is_focus else 0.36) if committed else ((0.18 + weight * 0.8) if is_focus else (0.06 + weight * 0.28))
        fill = _rgba(COMMIT_RGB if committed else OPTION_RGB, alpha)
        draw.line(
            [point["screen"], target],
            fill=fill,
            width=3 if committed and is_focus else (2 if committed else 1),
        )
        if is_focus:
            _ellipse(draw, target, 3.8 if committed else 2.4, fill=fill)


def _draw_motion_glyph(
    draw: ImageDraw.ImageDraw,
    point: dict,
    rect: tuple[float, float, float, float],
    pitch: dict,
    horizon_s: float,
    is_focus: bool,
) -> None:
    next_velocity = point["player"].get("gnn", {}).get("nextVelocity")
    if not next_velocity:
        return
    vx = float(next_velocity.get("vx") or 0.0)
    vy = float(next_velocity.get("vy") or 0.0)
    if math.hypot(vx, vy) < 0.05:
        return
    target = {
        "x": point["pos"]["x"] + vx * horizon_s,
        "y": point["pos"]["y"] + vy * horizon_s,
    }
    rgb = AWAY_RGB if point["player"].get("team") == "away" else HOME_RGB
    _draw_arrow(
        draw,
        point["screen"],
        _to_screen(target, rect, pitch),
        _rgba(rgb, 0.82 if is_focus else 0.38),
        2 if is_focus else 1,
    )


def draw_graph(frame: dict, pitch: dict, size: tuple[int, int] = (596, 335)) -> Image.Image:
    image = Image.new("RGB", size, "#07100d")
    draw = ImageDraw.Draw(image, "RGBA")
    rect = _pitch_rect(size, pitch)
    x, y, w, h = rect
    draw.rectangle((x, y, x + w, y + h), fill=PITCH)
    for stripe in range(0, 8, 2):
        sx = x + w * stripe / 8
        draw.rectangle((sx, y, sx + w / 8, y + h), fill=PITCH_ALT)

    l = pitch["lengthYards"]
    pw = pitch["widthYards"]
    field_line = (232, 240, 246, 170)
    draw.rectangle((x, y, x + w, y + h), outline=field_line, width=2)
    _line(draw, rect, pitch, l / 2, 0, l / 2, pw, field_line, 2)
    center = _to_screen({"x": pw / 2, "y": l / 2}, rect, pitch)
    _ellipse(draw, center, (10 / pw) * h, outline=field_line, width=2)
    _ellipse(draw, center, 2, fill=field_line)

    for y0 in (0, l):
        sign = 1 if y0 == 0 else -1
        for box_w, box_d in ((44, 18), (20, 6)):
            x0 = (pw - box_w) / 2
            a = _to_screen({"x": x0, "y": y0}, rect, pitch)
            b = _to_screen({"x": x0 + box_w, "y": y0 + sign * box_d}, rect, pitch)
            draw.rectangle(
                (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])),
                outline=field_line,
                width=1,
            )
        _ellipse(draw, _to_screen({"x": pw / 2, "y": y0 + sign * 12}, rect, pitch), 2, fill=field_line)

    players = [
        {
            "player": player,
            "pos": {"x": player["x"], "y": player["y"]},
            "screen": _to_screen({"x": player["x"], "y": player["y"]}, rect, pitch),
        }
        for player in frame.get("players", [])
        if player.get("x") is not None and player.get("y") is not None
    ]
    ball = frame.get("ball")

    observed_players = [item for item in players if item["player"].get("source", "observed") == "observed"]
    ghost_players = [item for item in players if item["player"].get("source", "observed") != "observed"]
    point_by_id = {str(item["player"].get("id")): item for item in players}
    focus_id = str(frame.get("gnn", {}).get("focusPlayerId", ""))
    focus_player = point_by_id.get(focus_id) or (players[0] if players else None)

    _draw_ball_watch(draw, frame, point_by_id, rect, pitch)

    local_edges = 0
    for i, a in enumerate(observed_players):
        for b in observed_players[i + 1 :]:
            if local_edges > 34:
                break
            if a["player"]["team"] != b["player"]["team"]:
                continue
            distance = math.hypot(a["pos"]["x"] - b["pos"]["x"], a["pos"]["y"] - b["pos"]["y"])
            if distance > 22:
                continue
            draw.line([a["screen"], b["screen"]], fill=(232, 240, 246, 36), width=1)
            local_edges += 1

    _draw_attention_neighborhood(draw, focus_player, point_by_id)

    for item in players:
        dist_ball = item["player"].get("gnn", {}).get("ball", {}).get("distYd")
        source = item["player"].get("source", "observed")
        if item is focus_player or (source == "observed" and dist_ball is not None and float(dist_ball) < 28):
            _draw_option_fan(draw, item, rect, pitch, item is focus_player)

    horizon_s = float(frame.get("meta", {}).get("gnnFeel", {}).get("optionHorizonS", 2.0))
    for item in players:
        source = item["player"].get("source", "observed")
        if item is focus_player or source == "observed":
            _draw_motion_glyph(draw, item, rect, pitch, horizon_s, item is focus_player)

    for item in ghost_players:
        confidence = max(0.0, min(1.0, float(item["player"].get("confidence") or 0)))
        alpha = int(72 + confidence * 72) if item["player"].get("source") == "carried" else 64
        _ellipse(draw, item["screen"], 6, fill=(170, 178, 187, alpha), outline=(232, 240, 246, 105), width=1)
        label = str(item["player"].get("label", ""))
        if label:
            tx, ty = item["screen"]
            draw.text((tx + 8, ty - 7), label, fill=(232, 240, 246, 105), font=FONT_12)

    for item in observed_players:
        color = AWAY if item["player"]["team"] == "away" else HOME
        _ellipse(draw, item["screen"], 7, fill=color, outline=(255, 255, 255, 215), width=2)
        body = item["player"].get("gnn", {}).get("body", {})
        vx = float(body.get("vx") or 0.0)
        vy = float(body.get("vy") or 0.0)
        speed = math.hypot(vx, vy)
        if speed > 0.05:
            sx, sy = item["screen"]
            draw.line(
                [(sx, sy), (sx + (vy / speed) * 6.2, sy + (vx / speed) * 6.2)],
                fill=(7, 10, 13, 185),
                width=2,
            )
        label = str(item["player"].get("label", ""))
        if label:
            tx, ty = item["screen"]
            draw.text((tx + 9, ty - 8), label, fill=(238, 243, 247, 220), font=FONT_12)

    if focus_player:
        _ellipse(draw, focus_player["screen"], 10.6, outline=_rgba(COMMIT_RGB, 0.88), width=2)

    if ball:
        alpha = 255 if ball.get("observed") else 120
        bx, by = _to_screen(ball, rect, pitch)
        _ellipse(draw, (bx, by), 5.5, fill=(244, 247, 251, alpha), outline=(7, 10, 13, 255), width=2)

    return image


def _draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font, fill: str = TEXT) -> None:
    draw.text(xy, text, fill=fill, font=font)


def _panel_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], label: str, meta: str) -> None:
    x, y = xy
    _draw_text(draw, (x, y), label, FONT_14, TEXT)
    _draw_text(draw, (x + 96, y + 1), meta, FONT_13, MUTED)


def compose_frame(data: dict, replay_dir: Path, frame: dict, index: int, panel_size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGB", (1280, 720), BG)
    draw = ImageDraw.Draw(canvas, "RGBA")

    draw.rectangle((0, 0, 1280, 64), fill="#0b1015")
    draw.line((0, 64, 1280, 64), fill=LINE, width=1)
    title = data["meta"]["title"]
    _draw_text(draw, (28, 18), title, FONT_24)
    title_box = draw.textbbox((28, 18), title, font=FONT_24)
    subtitle_x = min(760, max(420, title_box[2] + 28))
    _draw_text(draw, (subtitle_x, 23), "full match side-by-side recording", FONT_14, MUTED)
    _draw_text(draw, (1068, 17), frame["label"], FONT_24, TEXT)
    _draw_text(draw, (1168, 24), f"{index + 1}/{data['meta']['frames']}", FONT_13, MUTED)

    left_x, right_x, panel_y = 32, 652, 96
    _panel_label(draw, (left_x, 74), "Broadcast", "real match frame")
    _panel_label(draw, (right_x, 74), "Graph Replay", f"{data['meta'].get('playerSlots', data['meta']['trackedPlayers'])} player slots")

    panel_w, panel_h = panel_size
    draw.rectangle((left_x - 1, panel_y - 1, left_x + panel_w + 1, panel_y + panel_h + 1), outline=LINE)
    draw.rectangle((right_x - 1, panel_y - 1, right_x + panel_w + 1, panel_y + panel_h + 1), outline=LINE)

    image_src = frame.get("imageSrc")
    if image_src:
        real = Image.open(replay_dir / image_src)
        canvas.paste(_resize_cover(real, panel_size), (left_x, panel_y))
    graph = draw_graph(frame, data["pitch"], panel_size)
    canvas.paste(graph, (right_x, panel_y))

    info_y = 462
    draw.rectangle((32, info_y, 1248, 626), fill=SURFACE, outline=LINE)
    stats = [
        ("Observed", str(frame.get("observedPlayers", frame.get("visiblePlayers", 0)))),
        ("Ghost", str(frame.get("ghostPlayers", 0))),
        ("Ball", "observed" if frame.get("ballObserved") else "held"),
        ("Nearest", f"{frame.get('nearestTeam', 'unknown')} {frame.get('nearestDistanceYd') or ''}".strip()),
        ("Proxy", frame.get("possessionProxyTeam", "unknown")),
    ]
    for i, (label, value) in enumerate(stats):
        x = 56 + i * 232
        _draw_text(draw, (x, info_y + 24), label, FONT_13, MUTED)
        _draw_text(draw, (x, info_y + 50), value or "unknown", FONT_18, TEXT)

    timeline_y = 670
    x0, x1 = 32, 1248
    draw.line((x0, timeline_y, x1, timeline_y), fill="#30404e", width=3)
    for minute in range(0, 121, 15):
        tick_x = x0 + (minute * 60 / data["meta"]["durationS"]) * (x1 - x0)
        if tick_x > x1:
            continue
        draw.line((tick_x, timeline_y - 8, tick_x, timeline_y + 8), fill="#53616d", width=1)
        _draw_text(draw, (int(tick_x) - 10, timeline_y + 14), f"{minute}", FONT_12, MUTED)
    pos_x = x0 + ((frame.get("time") or 0) / data["meta"]["durationS"]) * (x1 - x0)
    draw.line((pos_x, timeline_y - 18, pos_x, timeline_y + 18), fill="#ffffff", width=3)
    _draw_text(draw, (32, 638), "Match timeline, minutes", FONT_12, MUTED)

    return canvas


def render_recording(
    replay_dir: Path = DEFAULT_REPLAY_DIR,
    out_path: Path = DEFAULT_OUT,
    fps: float = 2.0,
    overwrite_frames: bool = True,
) -> Path:
    data = _load_replay_data(replay_dir)
    frames = [frame for frame in data["frames"] if frame]
    frame_dir = replay_dir / "recording_frames"
    if overwrite_frames and frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True, exist_ok=True)

    panel_size = (596, 335)
    for idx, frame in enumerate(frames):
        image = compose_frame(data, replay_dir, frame, idx, panel_size)
        image.save(frame_dir / f"recording_{idx + 1:04d}.jpg", quality=87, optimize=True)
        if idx == 0 or (idx + 1) % 100 == 0 or idx + 1 == len(frames):
            print(f"rendered {idx + 1}/{len(frames)} frames")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "recording_%04d.jpg"),
        "-vf",
        "format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    print(f"wrote {out_path}")
    return out_path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path, default=DEFAULT_REPLAY_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args(argv)
    render_recording(args.replay_dir, args.out, fps=args.fps)


if __name__ == "__main__":
    main()

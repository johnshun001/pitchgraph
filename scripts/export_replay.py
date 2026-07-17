"""Export a browser replay for full-match tracking and events.

The output folder contains:
  - index.html: canvas replay UI
  - replay_data.js: full tracking stream + event markers

Run:
    python -m pitchgraph.scripts.export_replay data/ml/replay 0 end 5
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from .. import load_metrica
from ..ml.dataset import build_arrays
from ..ml.outcomes import align_events, ensure_events, load_events, tracking_raw_frames

HOME = "data/metrica/Sample_Game_2_Home.csv"
AWAY = "data/metrica/Sample_Game_2_Away.csv"
TEMPLATE = Path(__file__).with_name("replay_app.html")


def _clean_series(values, ndigits=1):
    out = []
    for v in values:
        if np.isfinite(v):
            out.append(round(float(v), ndigits))
        else:
            out.append(None)
    return out


def _event_label(row):
    bits = []
    subtype = row.get("Subtype")
    if isinstance(subtype, str) and subtype:
        bits.append(subtype)
    frm = row.get("From")
    to = row.get("To")
    if isinstance(frm, str) and frm:
        bits.append(frm)
    if isinstance(to, str) and to:
        bits.append("to " + to)
    if not bits:
        bits.append(str(row["Type"]))
    return " / ".join(bits)


def _parse_end(value):
    if value is None or str(value).lower() in {"end", "none", "full"}:
        return None
    return float(value)


def export_replay(out_dir="data/ml/replay", start_s=0.0, end_s=None,
                  fps_out=5.0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg, players, ball, clock = load_metrica(HOME, AWAY, start_s=start_s,
                                             end_s=end_s, fps_out=fps_out)
    pos, team, is_ball = build_arrays(players, ball)
    raw_frames = tracking_raw_frames(HOME, start_s=start_s, end_s=end_s,
                                     fps_out=fps_out)
    ensure_events()
    events = align_events(load_events(), raw_frames)
    events = events[(events["sample_frame"] >= 0) &
                    (events["sample_frame"] < len(clock.time_s))]

    nodes = []
    for p in players:
        nodes.append({"kind": "player", "team": p.team, "number": p.number})
    nodes.append({"kind": "ball", "team": "ball", "number": None})

    payload = {
        "meta": {
            "title": "Metrica Sample Game 2",
            "fps": float(fps_out),
            "frames": int(pos.shape[0]),
            "startLabel": clock.label(0),
            "endLabel": clock.label(pos.shape[0] - 1),
        },
        "pitch": {
            "widthYards": float(cfg.width_yards),
            "lengthYards": float(cfg.length_yards),
        },
        "clock": {
            "time": _clean_series(clock.time_s, ndigits=2),
            "period": [int(p) for p in clock.period],
        },
        "nodes": nodes,
        "x": [_clean_series(pos[:, n, 0]) for n in range(pos.shape[1])],
        "y": [_clean_series(pos[:, n, 1]) for n in range(pos.shape[1])],
        "events": [
            {
                "frame": int(r["sample_frame"]),
                "time": float(r["Start Time [s]"]),
                "period": int(r["Period"]),
                "team": str(r["Team"]),
                "type": str(r["Type"]),
                "subtype": "" if not isinstance(r["Subtype"], str) else r["Subtype"],
                "label": _event_label(r),
            }
            for r in events.to_dict("records")
        ],
    }

    data_path = out / "replay_data.js"
    with data_path.open("w") as f:
        f.write("window.REPLAY_DATA=")
        json.dump(payload, f, separators=(",", ":"))
        f.write(";\n")

    shutil.copyfile(TEMPLATE, out / "index.html")
    print(f"exported replay app -> {out / 'index.html'}")
    print(f"frames: {pos.shape[0]} | nodes: {pos.shape[1]} | events: {len(payload['events'])}")
    print(f"clock: {clock.label(0)} -> {clock.label(pos.shape[0] - 1)}")
    return out / "index.html"


if __name__ == "__main__":
    a = sys.argv[1:]
    export_replay(out_dir=a[0] if len(a) > 0 else "data/ml/replay",
                  start_s=float(a[1]) if len(a) > 1 else 0.0,
                  end_s=_parse_end(a[2]) if len(a) > 2 else None,
                  fps_out=float(a[3]) if len(a) > 3 else 5.0)

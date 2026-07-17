"""One front door for the whole system: ingest -> graph -> GNN -> outputs.

    # full analysis on the real Metrica tracking game
    python -m pitchgraph.pipeline metrica --window 300

    # video: CV tracking -> graph reconstruction -> side-by-side
    python -m pitchgraph.pipeline video --video data/cv_video/2e57b9_0.mp4 --seconds 12

Everything else (ingest adapters, the graph, the trained model, prediction,
value/outcomes, viz, side-by-side) is reused — this just wires them into a single
command and writes all artifacts to one output directory with a manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import load_metrica, MultiLayerPitchGraph, VerticalPitchView
from .ml.predict import load_model
from .ml.dataset import build_arrays
from .ml.eval import evaluate

MODEL_PATH = "data/ml/model.pt"
HOME = "data/metrica/Sample_Game_2_Home.csv"
AWAY = "data/metrica/Sample_Game_2_Away.csv"


def _ensure_model(device):
    """Load the trained model, training a quick one if none exists yet."""
    if not os.path.exists(MODEL_PATH):
        print("no trained model found -> training a quick one (0-300s, 20 epochs)…")
        from .ml.train import main as train_main
        train_main(0, 300, 20, device, stride=2)
    return load_model(MODEL_PATH, device=device)


def run_metrica(window, device, out_dir, do_eval):
    """Ingest the real tracking game and run the full GNN analysis + visuals."""
    model, cfg = _ensure_model(device)
    from .ml import demo as demo_mod

    png = os.path.join(out_dir, "analysis.png")
    rec = demo_mod.main(out_png=png, start_s=0.0, end_s=float(window), device=device)

    if do_eval:
        _, players, ball, _ = load_metrica(HOME, AWAY, 0, float(window), 5.0)
        print("\n=== EVAL ===")
        evaluate(model, players, ball, cfg, device=device)

    return {"source": "metrica", "window_s": window,
            "analysis_png": png, "recreate_gif": png.replace(".png", "_recreate.gif"),
            "best_move": {k: (v.tolist() if hasattr(v, "tolist") else v)
                          for k, v in rec.get("best", {}).items()
                          if k in ("dir_deg", "gain", "value")}}


def run_video(video, seconds, stride, device, out_dir):
    """Ingest a video via CV and render the side-by-side reconstruction."""
    from .ml import side_by_side as sbs_mod
    from .ingest.video_cv import load_video_cv

    out_mp4 = os.path.join(out_dir, "side_by_side.mp4")
    sbs_mod.build(video, out_mp4, stride=stride, max_seconds=float(seconds),
                  device=device)
    return {"source": "video", "video": video, "seconds": seconds,
            "stride": stride, "side_by_side_mp4": out_mp4}


def main():
    p = argparse.ArgumentParser(description="pitchgraph end-to-end pipeline")
    sub = p.add_subparsers(dest="source", required=True)

    pm = sub.add_parser("metrica", help="real tracking game -> GNN analysis")
    pm.add_argument("--window", type=float, default=300)
    pm.add_argument("--device", default="cpu")
    pm.add_argument("--out-dir", default="output/pipeline/metrica")
    pm.add_argument("--eval", action="store_true")

    pv = sub.add_parser("video", help="video -> CV tracking -> side-by-side")
    pv.add_argument("--video", required=True)
    pv.add_argument("--seconds", type=float, default=12)
    pv.add_argument("--stride", type=int, default=5)
    pv.add_argument("--device", default="mps")
    pv.add_argument("--out-dir", default="output/pipeline/video")

    args = p.parse_args(sys.argv[1:])
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    if args.source == "metrica":
        manifest = run_metrica(args.window, args.device, args.out_dir, args.eval)
    else:
        manifest = run_video(args.video, args.seconds, args.stride, args.device,
                             args.out_dir)

    manifest["elapsed_s"] = round(time.time() - t0, 1)
    mpath = os.path.join(args.out_dir, "manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n=== pipeline done in {manifest['elapsed_s']}s ===")
    print(f"artifacts in {args.out_dir}/  (manifest: {mpath})")
    for k, v in manifest.items():
        if isinstance(v, str) and (v.endswith(".png") or v.endswith(".gif")
                                   or v.endswith(".mp4")):
            print(f"  {k}: {v}")
    return manifest


if __name__ == "__main__":
    main()

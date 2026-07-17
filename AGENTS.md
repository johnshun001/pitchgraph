# AGENTS.md

Context file for AI coding agents (Claude Code, Codex, Cursor, Aider, Copilot,
Gemini CLI, …). Keep it short, factual, and command-first. Update it in the same
change that introduces a new convention.

## What this is

`pitchgraph` builds a **ball-width lattice** over a vertical soccer pitch and a
**two-layer graph** (players on the bottom layer, ball on the top), then feeds
tracking sequences into a GNN and renders animated `mplsoccer` views.

## How to run things

This is a Python package named `pitchgraph`. **Run every command from the parent
directory** (`soccerdata/`, the directory that *contains* `pitchgraph/`), using
`python -m pitchgraph.<module>` — never `cd` into `pitchgraph/` to run a module.

```bash
# one front door: ingest -> graph -> GNN -> prediction/value -> visuals
python -m pitchgraph.pipeline metrica --window 300 [--eval]
python -m pitchgraph.pipeline video --video data/cv_video/2e57b9_0.mp4 --seconds 12

# smoke test (no downloads, synthetic data)
python -m pitchgraph.demo                 # prints grid + graph stats
python -m pitchgraph.demo out.gif         # also renders an animation

# train / evaluate the model
python -m pitchgraph.ml.train 0 180 12 cpu          # start_s end_s epochs device
python -m pitchgraph.ml.eval

# causal off-screen reconstruction (separate checkpoint and release gate)
python -m pitchgraph.scripts.prepare_soccertrack_v2
python -m pitchgraph.scripts.ghost_pipeline validate
python -m pitchgraph.scripts.ghost_pipeline train --device mps --seed 0
python -m pitchgraph.scripts.ghost_pipeline evaluate data/ml/ghost_imputer_v2.pt

# install deps
pip install -r requirements.txt
```

There is no test suite yet. **To verify a change, compile and import:**

```bash
# from soccerdata/ (the parent of pitchgraph/)
python -m compileall -q pitchgraph && python -c "import pitchgraph, pitchgraph.pipeline; print('ok')"
```

## Layout (where things live)

```
pitchgraph/
├── config.py        PitchConfig: dimensions + ball size -> grid resolution (single source of truth)
├── grid.py          PitchGrid: yard <-> cell mapping, neighbors, flat index
├── nodes.py         PlayerNode / BallNode dataclasses
├── graph.py         MultiLayerPitchGraph: snapshot() (networkx) + to_pyg() (HeteroData)
├── viz.py           VerticalPitchView.animate()/scrub(): players, arrows, ball trail
├── data.py          synthetic_sequence(): runnable tracking data, no downloads
├── sync.py          MatchClock / VideoSync
├── pipeline.py      THE unified entrypoint (wires ingest -> ml -> visuals, writes manifest.json)
├── demo.py          end-to-end smoke test
│
├── ingest/          load tracking data into the graph
│   ├── metrica.py       load_metrica()  (real Metrica tracking)
│   ├── soccertrack.py   SoccerTrack ingest
│   └── video_cv.py      load_video_cv() (CV tracking from broadcast video)
│
├── ml/              the GNN LIBRARY — imported by pipeline.py; keep this importable & clean
│   ├── dataset.py       build_arrays(), make_samples() -> PyG tensors
│   ├── features.py      knn_index, node/edge feature builders
│   ├── model.py         HierarchicalTwoLayerGNN
│   ├── ghost_model.py   causal 23-node graph-GRU state-space model
│   ├── ghost_estimator.py public online GhostStateEstimator API
│   ├── ghost_data.py    projective masks + confidence-labelled ball proxy
│   ├── ghost_eval.py    causal baselines, metrics, and release gate
│   ├── slot_association.py stable Hungarian roster-slot association
│   ├── train.py         training loop
│   ├── eval.py          evaluate()
│   ├── predict.py       load_model(), inference
│   ├── value.py         pitch value / xT-style scoring
│   ├── outcomes.py      align tracking frames to events
│   ├── build_warehouse.py  DuckDB warehouse builder
│   └── side_by_side.py  broadcast vs graph reconstruction (used by pipeline)
│
└── scripts/         STANDALONE runnable scripts — NOT imported by the library.
                     One-off exports, renders, batch jobs, ad-hoc analyses.
                     Run as `python -m pitchgraph.scripts.<name>`.
                     HTML templates (replay_app.html, video_replay_app.html) live
                     here next to the scripts that load them via __file__.with_name().
```

Data lives in `data/` and outputs in `output/` (each pipeline run writes one
folder with a `manifest.json`), both under `soccerdata/`, outside the package.

## Conventions & boundaries

- **`config.py` is the single source of truth** for pitch geometry. Don't hardcode
  grid dimensions; derive from `PitchConfig` / `cfg.summary()`.
- **Imports are relative** (`from .config import ...`, `from ..config import ...`).
  When you move a module between `ml/` and `scripts/` (both are direct subpackages
  of `pitchgraph`), `..`-level imports are unchanged, but a `from .sibling import`
  that points at a module staying in the *other* package must become
  `from ..ml.sibling import` (or vice-versa).
- **`ml/` must stay importable** — it's on `pipeline.py`'s import path. Don't put
  `argparse`/`__main__`-only throwaway code there; that belongs in `scripts/`.
- **`scripts/` is leaf-only** — nothing in the library imports from `scripts/`.
  A script may import from `ml/` and the core modules, never the reverse.
- New standalone analysis/export/render → add it under `scripts/`, document its
  `python -m pitchgraph.scripts.<name>` invocation in its module docstring.
- README.md is the human-facing doc; keep its `python -m ...` commands in sync
  with reality when you move or rename modules.

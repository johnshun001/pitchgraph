# scripts/ — standalone runnable scripts

Leaf code only. Nothing in the `pitchgraph` library imports from here.

- Run as `python -m pitchgraph.scripts.<name>` from the parent dir (`soccerdata/`).
- A script may import from `..ml.*`, `..ingest.*`, and the core modules
  (`..config`, `..graph`, …). The reverse is forbidden — if library code needs
  something here, that thing belongs in `ml/` or a core module instead.
- HTML templates (`replay_app.html`, `video_replay_app.html`) live here and are
  loaded via `Path(__file__).with_name(...)`; keep template + loader together.
- Put the `python -m pitchgraph.scripts.<name>` usage line in the module docstring.

# pitchgraph

A two-layer lattice graph representation of soccer, and a model that predicts the best next move from tracking data — fed either by real tracking data or by a computer-vision pipeline that extracts player positions from broadcast video.

![Predicted best move vs. real positions](assets/best_move.png)

*Model output at the 47:03 mark of a tracked match. Red and green dots are the two teams' real player positions; the gold marker is the model's predicted best move ("multimodal futures"). The white dot is the ball.*

![Animated recreation](assets/best_move_recreate.gif)

*Recreation animation — solid markers are real positions, hollow markers are the GNN's predicted positions, stepping through the play.*

## What it does

pitchgraph turns a soccer match into a graph where players, space, and time are nodes on a lattice, then learns over that structure to reason about positioning and the value of possible moves.

- **Graph representation** (`graph.py`, `grid.py`, `nodes.py`) — builds the two-layer lattice graph from player and ball positions.
- **Modeling** (`ml/`) — graph neural network that scores candidate moves and predicts near-future positions.
- **Ingestion** (`ingest/`, `data.py`) — loads Metrica tracking data, or player positions extracted from broadcast video via a computer-vision pipeline (Roboflow-based detection).
- **Playback & viz** (`play_match.py`, `play_video.py`, `viz.py`) — renders matches, predicted moves, and recreation animations like those above.

## Try it

```bash
pip install -r requirements.txt
python demo.py
```

`demo.py` runs the pipeline end-to-end on a sample play and produces the best-move visualization.

## Structure

| Path | What's inside |
|------|---------------|
| `graph.py`, `grid.py`, `nodes.py` | Two-layer lattice graph construction |
| `ml/` | Graph neural network model + training |
| `ingest/` | Tracking-data and video ingestion |
| `pipeline.py` | End-to-end orchestration |
| `viz.py`, `play_match.py`, `play_video.py` | Rendering and animation |
| `demo.py` | Runnable demo |

## Notes

This is the `pitchgraph` module extracted from a larger `soccerdata` working tree. Raw tracking data and match video (tens of GB) are excluded — the code ingests them from Metrica or from the video-CV pipeline.

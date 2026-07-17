"""pitchgraph: a ball-width lattice + two-layer (player / ball) graph over a
vertical soccer pitch, with an animated mplsoccer view.

Quick start
-----------
>>> from pitchgraph import MultiLayerPitchGraph, synthetic_sequence, VerticalPitchView
>>> g = MultiLayerPitchGraph()
>>> players, ball = synthetic_sequence(g.cfg)
>>> [g.add_player(p) for p in players]; g.set_ball(ball)
>>> anim = VerticalPitchView(g).animate()      # in Jupyter: HTML(anim.to_jshtml())
"""

from .config import PitchConfig, DEFAULT
from .grid import PitchGrid, Cell
from .nodes import PlayerNode, BallNode
from .graph import MultiLayerPitchGraph
from .data import synthetic_sequence
from .viz import VerticalPitchView
from .sync import MatchClock, VideoSync
from .ingest.metrica import load_metrica

try:
    from .ingest.video_cv import load_video_cv   # optional: needs ultralytics/supervision
except ImportError:
    load_video_cv = None

__all__ = [
    "PitchConfig", "DEFAULT", "PitchGrid", "Cell",
    "PlayerNode", "BallNode", "MultiLayerPitchGraph",
    "synthetic_sequence", "VerticalPitchView",
    "MatchClock", "VideoSync", "load_metrica",
]

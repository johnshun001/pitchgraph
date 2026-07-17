"""Two-layer multiplex graph over the pitch lattice.

Layers
------
- ``player`` (bottom): player nodes snapped onto grid cells. Edges track where
  each player is and how far they moved (displacement / cumulative distance).
- ``ball`` (top): the ball snapped onto the same cells, with trajectory edges
  linking the cells it travels through.

Both layers share the *same* grid cells (a multiplex graph): a cell node can be
referenced from the player layer and the ball layer. We materialize cells
*sparsely* — only those occupied by a player or the ball in a given frame, plus
(optionally) their local neighborhood — so the graph stays small enough to feed
a GNN frame-by-frame instead of carrying ~110k lattice nodes every step.

`snapshot(frame)` returns a networkx graph for one frame. `to_pyg(frame)`
exports a PyTorch-Geometric `HeteroData` if torch_geometric is installed.
"""

from __future__ import annotations

import networkx as nx

from .config import PitchConfig, DEFAULT
from .grid import PitchGrid, Cell
from .nodes import PlayerNode, BallNode


class MultiLayerPitchGraph:
    def __init__(self, config: PitchConfig = DEFAULT):
        self.cfg = config
        self.grid = PitchGrid(config)
        self.players: list[PlayerNode] = []
        self.ball: BallNode | None = None

    # --- assembly -------------------------------------------------------------
    def add_player(self, player: PlayerNode) -> None:
        self.players.append(player)

    def set_ball(self, ball: BallNode) -> None:
        self.ball = ball

    @property
    def n_frames(self) -> int:
        lengths = [len(p.path) for p in self.players]
        if self.ball:
            lengths.append(len(self.ball.path))
        return min(lengths) if lengths else 0

    # --- per-frame snapshot ---------------------------------------------------
    def snapshot(self, frame: int, neighborhood: int = 0) -> nx.Graph:
        """Build the multiplex graph for one frame.

        `neighborhood` > 0 also pulls in grid cells within that Chebyshev radius
        of each occupied cell (useful as receptive-field context for a GNN).
        """
        g = nx.Graph()

        def add_cell(cell: Cell) -> str:
            cid = f"cell:{cell.row}:{cell.col}"
            if cid not in g:
                x, y = self.grid.to_yards(cell)
                g.add_node(cid, kind="cell", layer="shared",
                           row=cell.row, col=cell.col, x=x, y=y,
                           index=self.grid.cell_index(cell))
            return cid

        # bottom layer: players
        for p in self.players:
            x, y = p.position(frame)
            cell = self.grid.to_cell(x, y)
            cid = add_cell(cell)
            dx, dy = p.displacement(frame)
            g.add_node(p.node_id, kind="player", layer="player",
                       team=p.team, number=p.number, x=x, y=y,
                       dx=dx, dy=dy,
                       distance=p.distance_covered(frame))
            # occupancy edge: player -> its cell (bottom layer)
            g.add_edge(p.node_id, cid, kind="occupies", layer="player",
                       dist=(dx ** 2 + dy ** 2) ** 0.5)
            if neighborhood:
                self._add_neighborhood(g, cell, neighborhood, add_cell)

        # top layer: ball + trajectory
        if self.ball is not None:
            x, y = self.ball.position(frame)
            cell = self.grid.to_cell(x, y)
            cid = add_cell(cell)
            g.add_node(self.ball.node_id, kind="ball", layer="ball", x=x, y=y)
            g.add_edge(self.ball.node_id, cid, kind="occupies", layer="ball")
            if frame > 0:
                px, py = self.ball.position(frame - 1)
                pcell = self.grid.to_cell(px, py)
                pcid = add_cell(pcell)
                g.add_edge(pcid, cid, kind="ball_move", layer="ball",
                           dist=((x - px) ** 2 + (y - py) ** 2) ** 0.5)
        return g

    def _add_neighborhood(self, g, cell, radius, add_cell):
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                r, c = cell.row + dr, cell.col + dc
                if 0 <= r < self.cfg.n_rows and 0 <= c < self.cfg.n_cols:
                    nb = Cell(r, c)
                    ncid = add_cell(nb)
                    cid = f"cell:{cell.row}:{cell.col}"
                    if nb != cell:
                        g.add_edge(cid, ncid, kind="lattice", layer="shared")

    # --- GNN export -----------------------------------------------------------
    def to_pyg(self, frame: int, neighborhood: int = 1):
        """Export one frame as a PyG HeteroData (requires torch_geometric)."""
        try:
            import torch
            from torch_geometric.data import HeteroData
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "to_pyg requires torch_geometric: pip install torch_geometric"
            ) from e

        g = self.snapshot(frame, neighborhood=neighborhood)
        data = HeteroData()

        # group nodes by kind, build contiguous indices per type
        kinds = {"cell": [], "player": [], "ball": []}
        local_idx: dict[str, tuple[str, int]] = {}
        for nid, attrs in g.nodes(data=True):
            k = attrs["kind"]
            local_idx[nid] = (k, len(kinds[k]))
            kinds[k].append((nid, attrs))

        for k, items in kinds.items():
            if not items:
                continue
            feats = []
            for _, a in items:
                if k == "player":
                    feats.append([a["x"], a["y"], a["dx"], a["dy"], a["distance"]])
                else:
                    feats.append([a["x"], a["y"]])
            data[k].x = torch.tensor(feats, dtype=torch.float)

        for u, v, a in g.edges(data=True):
            ku, iu = local_idx[u]
            kv, iv = local_idx[v]
            rel = (ku, a["kind"], kv)
            store = data[rel]
            ei = getattr(store, "edge_index", None)
            pair = torch.tensor([[iu], [iv]], dtype=torch.long)
            store.edge_index = pair if ei is None else torch.cat([ei, pair], dim=1)
        return data

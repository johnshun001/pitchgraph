"""Discretization of the pitch into a ball-width lattice.

`PitchGrid` is the bridge between continuous positions (yards) and discrete
cells (row, col). Both players and the ball are snapped onto this same lattice;
the two graph layers then live on top of it.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import PitchConfig, DEFAULT


@dataclass(frozen=True)
class Cell:
    row: int  # along length (0 = own goal line, n_rows-1 = far goal line)
    col: int  # across width (0 = left touchline, n_cols-1 = right touchline)


class PitchGrid:
    def __init__(self, config: PitchConfig = DEFAULT):
        self.cfg = config

    # --- continuous (yards) <-> discrete (cell) -------------------------------
    def to_cell(self, x_yd: float, y_yd: float) -> Cell:
        """Snap a yard position to a cell. x = width axis, y = length axis."""
        col = int(np.clip(x_yd / self.cfg.cell_yards, 0, self.cfg.n_cols - 1))
        row = int(np.clip(y_yd / self.cfg.cell_yards, 0, self.cfg.n_rows - 1))
        return Cell(row, col)

    def to_yards(self, cell: Cell) -> tuple[float, float]:
        """Return the (x, y) yard coordinate of a cell *center*."""
        x = (cell.col + 0.5) * self.cfg.cell_yards
        y = (cell.row + 0.5) * self.cfg.cell_yards
        return x, y

    def cell_index(self, cell: Cell) -> int:
        """Flat integer id for a cell (row-major), useful as a GNN node index."""
        return cell.row * self.cfg.n_cols + cell.col

    # --- topology -------------------------------------------------------------
    def neighbors(self, cell: Cell, diagonal: bool = False) -> list[Cell]:
        steps = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        if diagonal:
            steps += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        out = []
        for dr, dc in steps:
            r, c = cell.row + dr, cell.col + dc
            if 0 <= r < self.cfg.n_rows and 0 <= c < self.cfg.n_cols:
                out.append(Cell(r, c))
        return out

    @property
    def shape(self) -> tuple[int, int]:
        return self.cfg.n_rows, self.cfg.n_cols

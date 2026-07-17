"""Pitch geometry and grid-resolution configuration.

Everything downstream (grid, graph, viz) derives from a single `PitchConfig`
so that changing the ball size or pitch dimensions re-resolves the whole model.

Coordinate convention
----------------------
We use a *vertical* pitch: the long axis (length) runs bottom -> top (the y/row
axis), the short axis (width) runs left -> right (the x/col axis). This matches
mplsoccer's ``VerticalPitch`` and how a coach diagrams attacking play upfield.

A "cell" is one ball-width square. Players slide left/right across columns; the
ball moves freely over the same lattice on a separate layer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

INCHES_PER_YARD = 36.0


@dataclass(frozen=True)
class PitchConfig:
    length_yards: float = 103.0   # goal-to-goal, the vertical axis
    width_yards: float = 67.0     # touchline-to-touchline, the horizontal axis
    ball_inches: float = 9.0      # cell size = one ball width

    @property
    def length_inches(self) -> float:
        return self.length_yards * INCHES_PER_YARD

    @property
    def width_inches(self) -> float:
        return self.width_yards * INCHES_PER_YARD

    @property
    def n_rows(self) -> int:
        """Number of cells along the length (the 'vertical places')."""
        return int(round(self.length_inches / self.ball_inches))

    @property
    def n_cols(self) -> int:
        """Number of cells across the width (left/right places)."""
        return int(round(self.width_inches / self.ball_inches))

    @property
    def cell_yards(self) -> float:
        """Edge length of one cell, in yards."""
        return self.ball_inches / INCHES_PER_YARD

    def summary(self) -> str:
        return (
            f"Pitch {self.length_yards}x{self.width_yards} yd, "
            f"ball {self.ball_inches} in -> grid {self.n_rows} rows x "
            f"{self.n_cols} cols ({self.n_rows * self.n_cols:,} cells), "
            f"cell {self.cell_yards:.3f} yd"
        )


DEFAULT = PitchConfig()

if __name__ == "__main__":
    print(DEFAULT.summary())
    # Sanity check: how big would a 478-row pitch be?
    need = 478 * DEFAULT.ball_inches / INCHES_PER_YARD
    print(f"(note: 478 rows of {DEFAULT.ball_inches} in == {need:.1f} yd length)")

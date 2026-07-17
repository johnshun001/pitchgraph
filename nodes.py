"""Node types that live on the pitch lattice."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PlayerNode:
    """A player. Belongs to the *bottom* (player) layer.

    `path` is the per-frame (x, y) trajectory in yards; movement metrics are
    derived from it so we never store redundant state.
    """
    team: str          # "home" / "away"
    number: int
    path: list[tuple[float, float]] = field(default_factory=list)
    appearance: tuple[float, ...] | None = None  # optional track-level embedding

    @property
    def node_id(self) -> str:
        return f"player:{self.team}:{self.number}"

    def position(self, frame: int) -> tuple[float, float]:
        return self.path[frame]

    def visible(self, frame: int) -> bool:
        """False when the player isn't tracked this frame (NaN position)."""
        x, y = self.path[frame]
        return x == x and y == y  # NaN != NaN

    def displacement(self, frame: int) -> tuple[float, float]:
        """(dx, dy) since previous frame; (0, 0) on the first/occluded frame."""
        if frame == 0 or not self.visible(frame) or not self.visible(frame - 1):
            return 0.0, 0.0
        (x0, y0), (x1, y1) = self.path[frame - 1], self.path[frame]
        return x1 - x0, y1 - y0

    def distance_covered(self, upto: int | None = None) -> float:
        """Cumulative path length in yards through `upto` (inclusive); skips gaps."""
        end = len(self.path) if upto is None else upto + 1
        total = 0.0
        for i in range(1, end):
            if not self.visible(i) or not self.visible(i - 1):
                continue
            (x0, y0), (x1, y1) = self.path[i - 1], self.path[i]
            total += ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        return total


@dataclass
class BallNode:
    """The ball. Belongs to the *top* (ball) layer."""
    path: list[tuple[float, float]] = field(default_factory=list)
    node_id: str = "ball"

    def position(self, frame: int) -> tuple[float, float]:
        return self.path[frame]

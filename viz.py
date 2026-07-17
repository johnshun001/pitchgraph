"""Vertical-pitch view of the two-layer graph, with game-like time control.

Rendering is **stateless per frame**: `render_frame(t)` fully clears and redraws,
so you can seek to any `t` — forward, backward, or jump — exactly like scrubbing
a match timeline. Three entry points share that one renderer:

- `scrub()`   -> interactive ipywidgets timeline (play / pause / step / drag) for Jupyter,
- `animate()` -> a matplotlib FuncAnimation (for .to_jshtml() or saving a GIF/MP4),
- `render_frame(t)` -> draw a single frame onto the axes (used by both above).

Uses mplsoccer's ``VerticalPitch`` when available; otherwise a hand-drawn
fallback so the package still runs with only numpy + matplotlib.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib import animation

from .config import PitchConfig, DEFAULT
from .graph import MultiLayerPitchGraph

try:
    from mplsoccer import VerticalPitch
    _HAS_MPLSOCCER = True
except ImportError:
    _HAS_MPLSOCCER = False

TEAM_COLORS = {"home": "#39FF14", "away": "#FF3B30"}


class VerticalPitchView:
    def __init__(self, graph: MultiLayerPitchGraph, config: PitchConfig = DEFAULT,
                 clock=None):
        self.graph = graph
        self.cfg = config
        self.clock = clock          # optional MatchClock -> real match time in title
        self._pitch = None
        self._artists: list = []
        self._title = None

    # --- pitch setup ----------------------------------------------------------
    def _draw_pitch(self, figsize=(7, 10)):
        L, W = self.cfg.length_yards, self.cfg.width_yards
        if _HAS_MPLSOCCER:
            self._pitch = VerticalPitch(pitch_type="custom", pitch_length=L,
                                        pitch_width=W, line_color="#888",
                                        pitch_color="#0e1117")
            fig, ax = self._pitch.draw(figsize=figsize)
            fig.set_facecolor("#0e1117")
        else:
            self._pitch = None
            fig, ax = plt.subplots(figsize=figsize)
            fig.set_facecolor("#0e1117")
            ax.set_facecolor("#0e1117")
            ax.add_patch(plt.Rectangle((0, 0), W, L, fill=False, ec="#888"))
            ax.plot([0, W], [L / 2, L / 2], color="#888", lw=0.8)
            ax.set_xlim(-2, W + 2); ax.set_ylim(-2, L + 2)
            ax.set_aspect("equal"); ax.axis("off")
        self._title = ax.set_title("", color="white")
        return fig, ax

    # mplsoccer wants (x=length, y=width); fallback ax wants (x=width, y=length).
    # Our data stores x=width, y=length, so swap only for mplsoccer.
    def _xy(self, x, y):
        """Map our (width, length) data coords to the axes' plotting coords."""
        return (y, x) if self._pitch is not None else (x, y)

    def _scatter(self, ax, x, y, **kw):
        if self._pitch is not None:
            return self._pitch.scatter(y, x, ax=ax, **kw)
        return ax.scatter([x], [y], **kw)

    def _line(self, ax, xs, ys, **kw):
        if self._pitch is not None:
            return self._pitch.plot(list(ys), list(xs), ax=ax, **kw)[0]
        return ax.plot(xs, ys, **kw)[0]

    def _arrow(self, ax, x, y, dx, dy, color):
        x2, y2 = x + dx, y + dy
        if self._pitch is not None:
            return self._pitch.arrows(y, x, y2, x2, ax=ax, color=color,
                                      width=1.5, headwidth=4, alpha=0.7, zorder=3)
        return ax.annotate("", xy=(x2, y2), xytext=(x, y),
                           arrowprops=dict(arrowstyle="->", color=color,
                                           alpha=0.7), zorder=3)

    def _draw_grid(self, ax):
        cy = self.cfg.cell_yards
        L, W = self.cfg.length_yards, self.cfg.width_yards
        for r in range(0, self.cfg.n_rows, 10):
            self._line(ax, [0, W], [r * cy, r * cy], color="#222", lw=0.3, zorder=0)
        for c in range(0, self.cfg.n_cols, 10):
            self._line(ax, [c * cy, c * cy], [0, L], color="#222", lw=0.3, zorder=0)

    # --- the stateless per-frame renderer ------------------------------------
    def render_frame(self, ax, frame: int, trail: int = 12):
        """Clear and redraw everything for `frame`. Safe to call in any order."""
        for a in self._artists:
            try:
                a.remove()
            except (NotImplementedError, ValueError):
                pass
        self._artists.clear()

        # bottom layer: players + displacement arrows
        for p in self.graph.players:
            if not p.visible(frame):       # not tracked this frame (CV occlusion)
                continue
            x, y = p.position(frame)
            self._artists.append(
                self._scatter(ax, x, y, s=160, zorder=4,
                              color=TEAM_COLORS[p.team], edgecolors="white"))
            dx, dy = p.displacement(frame)
            if dx or dy:
                self._artists.append(self._arrow(ax, x, y, dx * 4, dy * 4,
                                                 TEAM_COLORS[p.team]))

        # top layer: ball + fading trail
        if self.graph.ball is not None:
            lo = max(0, frame - trail)
            pts = [self.graph.ball.position(f) for f in range(lo, frame + 1)]
            if len(pts) > 1:
                xs, ys = zip(*pts)
                self._artists.append(
                    self._line(ax, xs, ys, color="white", lw=2, alpha=0.5, zorder=2))
            bx, by = self.graph.ball.position(frame)
            self._artists.append(
                self._scatter(ax, bx, by, s=70, color="white",
                              edgecolors="black", zorder=5))

        if self.clock is not None:
            self._title.set_text(
                f"{self.clock.label(frame)}   (frame {frame}/{self.graph.n_frames - 1})")
        else:
            self._title.set_text(f"frame {frame} / {self.graph.n_frames - 1}")
        return self._artists

    # --- interactive timeline (Jupyter) --------------------------------------
    def scrub(self, show_grid: bool = False, fps: int = 12):
        """Return an ipywidgets timeline: play/pause, step ±1, and a drag slider.

        Usage in Jupyter:
            >>> VerticalPitchView(g).scrub()
        """
        import ipywidgets as widgets
        from IPython.display import display

        fig, ax = self._draw_pitch()
        if show_grid:
            self._draw_grid(ax)
        n = self.graph.n_frames

        slider = widgets.IntSlider(min=0, max=n - 1, value=0,
                                   description="frame", continuous_update=True)
        play = widgets.Play(min=0, max=n - 1, interval=int(1000 / fps),
                            value=0, description="play")
        back = widgets.Button(description="◀ step", layout=widgets.Layout(width="80px"))
        fwd = widgets.Button(description="step ▶", layout=widgets.Layout(width="80px"))
        widgets.jslink((play, "value"), (slider, "value"))

        def show(change):
            self.render_frame(ax, change["new"])
            fig.canvas.draw_idle()

        slider.observe(show, names="value")
        back.on_click(lambda _:
                      setattr(slider, "value", max(0, slider.value - 1)))
        fwd.on_click(lambda _:
                     setattr(slider, "value", min(n - 1, slider.value + 1)))

        self.render_frame(ax, 0)
        controls = widgets.HBox([play, back, fwd, slider])
        box = widgets.VBox([controls, fig.canvas])
        display(box)
        return box

    # --- non-interactive animation (GIF / to_jshtml) -------------------------
    def animate(self, show_grid: bool = False, trail: int = 12, interval: int = 80):
        fig, ax = self._draw_pitch()
        if show_grid:
            self._draw_grid(ax)

        def update(frame):
            return self.render_frame(ax, frame, trail=trail) + [self._title]

        return animation.FuncAnimation(
            fig, update, frames=self.graph.n_frames,
            interval=interval, blit=False)

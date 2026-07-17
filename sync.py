"""Time model: lock a frame index to a real match clock (and, later, a video).

A `MatchClock` is the single source of truth for "what moment is frame i?". It
holds, per output frame, the real match `time_s` and `period`. Because playback
is frame-indexed, the same clock can drive the pitch scrubber and — when you
have one — a video element, via `VideoSync`.

`frame = round((video_seconds - offset) * fps)` is the whole trick: give the
video's start an offset relative to kickoff and every video timestamp maps to a
tracking frame.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class MatchClock:
    time_s: np.ndarray   # real match seconds, one per output frame
    period: np.ndarray   # 1 or 2, one per output frame
    fps: float           # output frames per second (after any downsampling)

    @property
    def n_frames(self) -> int:
        return len(self.time_s)

    def label(self, frame: int) -> str:
        """e.g. 'P1 12:34.5' — what a match clock would show."""
        t = float(self.time_s[frame])
        m, s = divmod(t, 60)
        return f"P{int(self.period[frame])} {int(m):02d}:{s:04.1f}"

    def frame_at_seconds(self, match_seconds: float) -> int:
        """Nearest output frame to a given real match time."""
        return int(np.argmin(np.abs(self.time_s - match_seconds)))


@dataclass
class VideoSync:
    """Maps a video's playback time to tracking frames.

    `offset_s` = match time (seconds) shown at video t=0. If the video starts at
    kickoff, offset_s=0; if it starts 12s before kickoff, offset_s=-12.
    """
    clock: MatchClock
    offset_s: float = 0.0

    def video_to_frame(self, video_seconds: float) -> int:
        return self.clock.frame_at_seconds(video_seconds + self.offset_s)

    def frame_to_video(self, frame: int) -> float:
        return float(self.clock.time_s[frame]) - self.offset_s

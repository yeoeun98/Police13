"""Training-free frame-level persistence for noisy pose candidates."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class TemporalDecision:
    """State emitted after adding one processed video frame."""

    raw_candidate: bool
    confirmed: bool
    event_started: bool
    hits_in_window: int
    observations_in_window: int


class TemporalPersistence:
    """Confirm an event after repeated candidate frames in a short window."""

    def __init__(self, *, window: int = 1, min_hits: int = 1) -> None:
        if window < 1:
            raise ValueError("window must be at least 1")
        if min_hits < 1:
            raise ValueError("min_hits must be at least 1")
        if min_hits > window:
            raise ValueError("min_hits cannot exceed window")
        self.window = window
        self.min_hits = min_hits
        self._history: deque[bool] = deque(maxlen=window)
        self._confirmed = False

    def update(self, raw_candidate: bool) -> TemporalDecision:
        self._history.append(bool(raw_candidate))
        hits = sum(self._history)
        confirmed = hits >= self.min_hits
        event_started = confirmed and not self._confirmed
        self._confirmed = confirmed
        return TemporalDecision(
            raw_candidate=bool(raw_candidate),
            confirmed=confirmed,
            event_started=event_started,
            hits_in_window=hits,
            observations_in_window=len(self._history),
        )

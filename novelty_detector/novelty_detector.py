"""Novelty Detector: detect when an LLM agent's reflections stop adding new information.

Framework-agnostic: consumes a list of reflection strings, emits per-reflection
metrics and a stagnation alert. Only requires numpy (optional; falls back to stdlib).

Usage:
    from novelty_detector import NoveltyDetector
    d = NoveltyDetector()
    d.add("I forgot to open the microwave before heating.")
    d.add("I should have opened the microwave before heating.")  # low novelty
    print(d.summary())
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import Iterable, Optional


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def jaccard(t1: str, t2: str) -> float:
    """Lexical Jaccard similarity of two reflection strings."""
    a, b = set(_tokens(t1)), set(_tokens(t2))
    return len(a & b) / len(a | b) if (a | b) else 0.0


@dataclass
class ReflectionMetrics:
    index: int
    length: int
    richness: float
    novelty: float
    max_overlap: float

    def as_dict(self) -> dict:
        return asdict(self)


class NoveltyDetector:
    """Track reflection novelty and flag stagnation.

    Args:
        stagnation_slope: slope threshold below which novelty is "declining".
        window: number of recent reflections used to compute the slope.
        min_reflections: minimum count before an alert can fire.
        novelty_floor: absolute novelty level below which a reflection is "repetitive".
    """

    def __init__(
        self,
        stagnation_slope: float = -0.02,
        window: int = 3,
        min_reflections: int = 3,
        novelty_floor: float = 0.15,
    ):
        self.stagnation_slope = stagnation_slope
        self.window = window
        self.min_reflections = min_reflections
        self.novelty_floor = novelty_floor
        self.reflections: list[str] = []
        self.metrics: list[ReflectionMetrics] = []

    def add(self, text: str) -> ReflectionMetrics:
        """Add one reflection and return its metrics."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("reflection must be a non-empty string")
        idx = len(self.reflections)
        toks = _tokens(text)
        length = len(toks)
        richness = len(set(toks)) / length if length else 0.0
        if idx == 0:
            novelty, max_overlap = 1.0, 0.0
        else:
            overlaps = [jaccard(text, prior) for prior in self.reflections]
            max_overlap = max(overlaps)
            novelty = 1.0 - max_overlap
        m = ReflectionMetrics(idx, length, richness, novelty, max_overlap)
        self.reflections.append(text)
        self.metrics.append(m)
        return m

    def add_many(self, texts: Iterable[str]) -> list[ReflectionMetrics]:
        return [self.add(t) for t in texts]

    @property
    def novelties(self) -> list[float]:
        return [m.novelty for m in self.metrics]

    @staticmethod
    def _slope(ys: list[float]) -> Optional[float]:
        if len(ys) < 2:
            return None
        xs = list(range(len(ys)))
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        if denom == 0:
            return None
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom

    def recent_slope(self) -> Optional[float]:
        """Slope of novelty over the most recent `window` reflections (None if too few)."""
        ys = self.novelties
        return self._slope(ys[-self.window:]) if ys else None

    def overall_slope(self) -> Optional[float]:
        """Slope of novelty across the full reflection history (matches paper's H4 signal)."""
        return self._slope(self.novelties)

    def low_streak(self) -> int:
        """Number of consecutive most-recent reflections below novelty_floor."""
        n = 0
        for m in reversed(self.metrics):
            if m.novelty < self.novelty_floor:
                n += 1
            else:
                break
        return n

    def is_stagnating(self) -> bool:
        """True if reflections have stopped adding new information.

        Three signals (any one fires), designed to be robust to a single
        last-minute rebound:
          1. full-history novelty slope below threshold (paper's H4 signal);
          2. recent-window slope below threshold;
          3. a consecutive streak of near-zero-novelty reflections.
        """
        if len(self.metrics) < self.min_reflections:
            return False
        overall = self.overall_slope()
        recent = self.recent_slope()
        mean_nov = sum(self.novelties) / len(self.novelties)
        # full-history decline + overall low novelty is the main signal
        # A negative slope alone is not enough: novelty naturally decays from
        # the first reflection's 1.0. Require low absolute novelty as well.
        if mean_nov < 0.5:
            if overall is not None and overall < self.stagnation_slope:
                return True
            if recent is not None and recent < self.stagnation_slope:
                return True
        if self.low_streak() >= 2:
            return True
        return False

    def summary(self) -> dict:
        """Return a JSON-serializable diagnostic."""
        return {
            "n_reflections": len(self.metrics),
            "mean_novelty": (sum(self.novelties) / len(self.novelties)) if self.metrics else 0.0,
            "last_novelty": self.metrics[-1].novelty if self.metrics else None,
            "overall_slope": self.overall_slope(),
            "recent_slope": self.recent_slope(),
            "low_streak": self.low_streak(),
            "stagnating": self.is_stagnating(),
            "per_reflection": [m.as_dict() for m in self.metrics],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.summary(), indent=indent, ensure_ascii=False)


def detect_stagnation(
    reflections: Iterable[str],
    stagnation_slope: float = -0.02,
    window: int = 3,
    min_reflections: int = 3,
    novelty_floor: float = 0.15,
) -> tuple[bool, dict]:
    """Convenience function: run detector over a list of reflections."""
    d = NoveltyDetector(stagnation_slope, window, min_reflections, novelty_floor)
    d.add_many(reflections)
    return d.is_stagnating(), d.summary()

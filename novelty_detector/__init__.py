"""Novelty Detector: detect when LLM agent reflections stop adding new information."""

from .novelty_detector import (
    NoveltyDetector,
    ReflectionMetrics,
    detect_stagnation,
    jaccard,
)

__all__ = ["NoveltyDetector", "ReflectionMetrics", "detect_stagnation", "jaccard"]

"""Unit tests for novelty detector. Run: python -m novelty_detector.test_detector"""
import unittest

from novelty_detector import NoveltyDetector, jaccard, detect_stagnation


class TestNovelty(unittest.TestCase):
    def test_jaccard(self):
        self.assertAlmostEqual(jaccard("a b c", "a b d"), 0.5)
        self.assertAlmostEqual(jaccard("a b c", "a b c"), 1.0)
        self.assertAlmostEqual(jaccard("a b", "c d"), 0.0)

    def test_first_reflection_novelty_is_one(self):
        d = NoveltyDetector()
        m = d.add("first reflection text")
        self.assertEqual(m.novelty, 1.0)

    def test_repetitive_reflections_have_low_novelty(self):
        d = NoveltyDetector()
        d.add("I forgot to open the microwave before heating the apple")
        m2 = d.add("I forgot to open the microwave before heating the apple")
        self.assertLess(m2.novelty, 0.2)

    def test_diverse_reflections_have_high_novelty(self):
        d = NoveltyDetector()
        d.add("The plate was left on the countertop after cleaning")
        m2 = d.add("I should check the cabinet for a clean knife before cutting")
        self.assertGreater(m2.novelty, 0.6)

    def test_stagnation_fires_on_repetition(self):
        base = "I should have opened the microwave before heating the apple"
        d = NoveltyDetector(min_reflections=3)
        for i in range(6):
            d.add(f"{base} number {i}")
        self.assertTrue(d.is_stagnating())

    def test_stagnation_not_fires_on_diverse(self):
        texts = [
            "The plate was on the countertop",
            "I need to find a clean knife in the drawer",
            "The sinkbasin had a dirty mug inside",
            "I should check the fridge for the apple",
        ]
        d = NoveltyDetector()
        d.add_many(texts)
        self.assertFalse(d.is_stagnating())

    def test_summary_is_json_serializable(self):
        import json
        d = NoveltyDetector()
        d.add_many(["first", "second reflection"])
        json.dumps(d.summary())

    def test_convenience_function(self):
        texts = ["same old reflection"] * 6
        fired, summary = detect_stagnation(texts)
        self.assertTrue(fired)
        self.assertEqual(summary["n_reflections"], 6)


if __name__ == "__main__":
    unittest.main()

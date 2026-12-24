import unittest

from basketball_analysis.courtvision import Point, classify_approach


class RimOutcomeTests(unittest.TestCase):
    def assert_outcome(self, observations, expected):
        contact_time = 10
        approach = [
            (-0.80, -3.60, -0.70),
            (-0.55, -2.70, -2.10),
            (-0.29, -1.20, -1.65),
            (-0.04, -0.19, -0.33),
            (0, 0, -0.09),
        ]
        incoming = [Point(contact_time + t, x, y, 0.82) for t, x, y in approach]
        follow = [Point(contact_time + t, x, y, 0.82) for t, x, y in observations]
        events = classify_approach(incoming, [follow], span=1, crossings=None)
        self.assertEqual([event.result for event in events], [expected])

    def test_disconnected_late_descent_is_unresolved(self):
        self.assert_outcome([
            (0.018, -0.16, -0.04),
            (0.055, -0.19, 0.08),
            (0.200, -0.93, -0.65),
            (0.254, -0.91, -0.85),
            (0.327, -0.85, -0.85),
            (0.454, 0.09, 0.05),
            (0.491, 0.14, 0.16),
            (0.527, 0.14, 0.36),
            (0.563, 0.15, 0.66),
            (0.600, 0.14, 0.84),
        ], "unknown")

    def test_near_rim_detection_gap_is_unresolved(self):
        self.assert_outcome([
            (0.035, 0.04, -0.04),
            (0.220, 0.15, 0.34),
            (0.255, 0.16, 0.52),
            (0.290, 0.16, 0.74),
        ], "unknown")

    def test_continuous_descent_counts_as_a_make(self):
        self.assert_outcome([
            (0.034, 0.04, 0.11),
            (0.067, 0.04, 0.31),
            (0.100, 0.08, 0.55),
            (0.134, 0.11, 0.83),
        ], "made")

    def test_mild_rattle_preserves_a_continuous_make(self):
        self.assert_outcome([
            (0.04, 0.05, 0.06),
            (0.08, 0.07, -0.24),
            (0.12, 0.04, -0.37),
            (0.16, 0.03, -0.19),
            (0.20, 0.08, 0.10),
            (0.24, 0.09, 0.31),
            (0.28, 0.03, 0.51),
            (0.32, 0.08, 0.72),
        ], "made")

    def test_descent_beside_the_net_remains_a_miss(self):
        self.assert_outcome([
            (0.034, 0.43, 0.21),
            (0.067, 0.48, 0.31),
            (0.100, 0.59, 0.57),
            (0.134, 0.65, 0.83),
        ], "missed")

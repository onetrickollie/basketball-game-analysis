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


class SplitRimTrackTests(unittest.TestCase):
    def setUp(self):
        self.approach = [
            Point(10 + time, x, y, confidence)
            for time, x, y, confidence in [
                (-0.72, -8.15, -1.18, 0.85),
                (-0.56, -7.30, -1.65, 0.25),
                (-0.40, -5.64, -2.21, 0.86),
                (-0.33, -4.87, -2.33, 0.83),
                (-0.24, -4.04, -2.32, 0.86),
                (0, -1.97, -1.63, 0.84),
                (0.036, -1.50, -1.31, 0.69),
                (0.073, -1.21, -1.11, 0.84),
                (0.109, -0.94, -0.91, 0.85),
                (0.145, -0.79, -0.62, 0.23),
                (0.164, -0.81, -0.50, 0.15),
            ]
        ]
        self.descent = [
            Point(10 + time, x, y, 0.70)
            for time, x, y in [
                (0.145, 0.18, 0.04),
                (0.164, 0.24, 0),
                (0.200, -0.09, -0.22),
                (0.236, 0, 0.22),
                (0.273, -0.27, 0.40),
                (0.309, -0.43, 0.59),
                (0.345, -0.59, 0.68),
            ]
        ]

    def test_split_track_recovers_observed_crossing_and_keeps_both_fragments(self):
        event, = classify_approach(self.approach, [self.approach, self.descent], span=1, crossings=None)
        self.assertEqual((event.result, event.time), ("made", 10.218))
        self.assertIn(self.approach[4], event.trace)
        self.assertIn(self.descent[4], event.trace)

    def test_lateral_exit_before_centered_descent_does_not_count_as_a_make(self):
        self.descent[4] = Point(10.273, -0.40, 0.40, 0.70)
        events = classify_approach(self.approach, [self.approach, self.descent], span=1, crossings=None)
        self.assertNotIn("made", [event.result for event in events])

    def test_two_compatible_descent_fragments_do_not_resolve_the_outcome(self):
        other = [Point(p.time, p.x + 0.01, p.y, p.confidence) for p in self.descent]
        events = classify_approach(self.approach, [self.approach, self.descent, other], span=1, crossings=None)
        self.assertNotIn("made", [event.result for event in events])

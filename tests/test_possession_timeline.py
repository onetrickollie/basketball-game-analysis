import unittest

from basketball_analysis.courtvision import Point
from basketball_analysis.possession_timeline import contact_runs, detected_shots, rebound_event, rim_deflections


class BallDeflectionTest(unittest.TestCase):
    def test_requires_observed_departure_beside_rim(self):
        incoming = [Point(t, -3 + 6 * t, -2.2 + 3 * t, .8)
                    for t in (.0, .04, .08, .12, .16, .2, .24, .28, .32, .36, .4, .44)]
        incoming.append(Point(.48, -.18, -.55, .8))
        outgoing = [Point(.62 + index * .04, -.24 - index * .15, -1.05 + index * .10, .8)
                    for index in range(16)]
        self.assertEqual([(time, inbound, outbound)
                          for time, inbound, outbound, _ in rim_deflections([incoming, outgoing])],
                         [(.48, 0, 1)])
        transit = [Point(.55, -.12, .4, .9), Point(.67, -.03, .95, .8)]
        self.assertEqual(list(rim_deflections([incoming, outgoing, transit])), [])
        self.assertEqual(list(rim_deflections([incoming, outgoing[:6]])), [])
        span = {"tracking": {"tracks": [{"points": [vars(p) for p in track]}
                                          for track in [incoming, outgoing]]}}
        baseline = {"time": .50, "result": "unknown", "span": 1}
        [promoted] = detected_shots({"events": [baseline], "spans": [span]})
        self.assertEqual((promoted["time"], promoted["result"], promoted["original_shot_result"]),
                         (.50, "missed", "unknown"))
        [preserved] = detected_shots({"events": [{**baseline, "result": "made"}], "spans": [span]})
        self.assertEqual((preserved["time"], preserved["result"]), (.50, "made"))


class ControlTest(unittest.TestCase):
    def test_requires_an_approach_and_sustained_contact(self):
        joints = [[0, 0, 0] for _ in range(17)]
        joints[9] = [100, 100, .9]
        joints[10] = [120, 100, .9]
        times = (.80, .84, .88, .92, .96, 1., 1.04, 1.08)
        track = {"observations": [{"time": time, "bbox": [60, 45, 140, 245], "joints": joints}
                                  for time in times]}
        path = list(zip(times, [100] * len(times), (56, 60, 64, 95, 100, 102, 102, 103),
                        [.9] * len(times)))
        self.assertEqual(len(list(contact_runs(path, track))), 1)
        self.assertEqual(list(contact_runs(path[3:], track)), [])
        self.assertEqual(list(contact_runs(path[:6], track)), [])

    def test_rebound_type_requires_both_teams(self):
        control = {"kind": "control", "team": "Blue", "track_id": 1}
        shot = {"result": "missed", "team": "White", "track_id": 2}
        self.assertEqual(rebound_event(control, shot)["result"], "defensive")
        self.assertEqual(rebound_event(control, {**shot, "team": "Blue"})["result"], "offensive")
        self.assertIsNone(rebound_event(control, {**shot, "result": "unknown"}))
        unknown_type = rebound_event(control, {**shot, "team": None})
        self.assertEqual((unknown_type["kind"], unknown_type["team"], unknown_type["result"]),
                         ("rebound", "Blue", None))

    def test_ball_can_approach_just_before_player_pose_reappears(self):
        joints = [[0, 0, 0] for _ in range(17)]
        joints[9] = [100, 100, .9]
        path = [(time, 100, y, .9) for time, y in zip(
            (.80, .84, .90, .94, .98, 1.02, 1.06), (56, 64, 100, 101, 100, 101, 102))]
        track = {"observations": [{"time": time, "bbox": [60, 45, 140, 245], "joints": joints}
                                  for time in (.90, .94, .98, 1.02, 1.06)]}
        self.assertEqual(len(list(contact_runs(path, track))), 1)
        self.assertEqual(list(contact_runs(path[1:], track)), [])


if __name__ == "__main__":
    unittest.main()

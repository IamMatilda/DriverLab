"""Gaze stability, pose changes and missing measurements."""

import unittest

from analysis_core import Engine, StableZone, fit, zone
from tests.frames import DOWN, FORWARD, FRAME, pose


def warnings(engine, measurements):
    seq = [engine.measure(r) for r in measurements]
    events = [e for row in seq for e in row["events"]] + engine.finish()
    return [e for e in events if e["kind"] == "B" and e["alert"] is not None]


class GazeTests(unittest.TestCase):
    def test_no_latched_alert_after_short_excursion(self):
        frames = [pose(i / 10, 13 if i == 0 else 8) for i in range(25)]
        self.assertFalse(warnings(Engine({"forward": FORWARD}), frames))

    def test_sustained_gaze_and_supported_movement(self):
        for gaze, pitch, ear in ((19, 0, 0.30), (13, 10, 0.30), (13, 0, 0.24)):
            with self.subTest(gaze=gaze, pitch=pitch, ear=ear):
                frames = [pose(i / 10, gaze, pitch, ear) for i in range(24)]
                events = warnings(Engine({"forward": FORWARD}), frames)
                self.assertEqual(len(events), 1)
                self.assertAlmostEqual(events[0]["alert"], 2.0)

    def test_noise_and_yaw_do_not_create_down(self):
        ref = dict(FORWARD, s=[2, 2, 3, 8])
        self.assertNotEqual(Engine({"forward": ref}).measure(pose(0, 17))["b"], "down")
        e = Engine({"forward": FORWARD})
        self.assertEqual(e.measure(pose(0, horizontal=38))["b"], "right")
        self.assertNotEqual(e.measure(pose(0.1, 0, 18))["b"], "down")

    def test_gaze_returns_with_head_still_down(self):
        e = Engine({"forward": FORWARD})
        for i in range(10):
            e.measure(pose(i / 10, 38, 20))
        self.assertEqual(e.measure(pose(1, 16, 20, 0.37))["raw_b"], "forward")

    def test_missing_and_closed_clear_hold(self):
        for bad in (
            dict(pose(0.1), gaze=None),
            dict(pose(0.1), ear=[None, 0.3]),
            dict(pose(0.1), ear=[0.12, 0.28]),
            pose(0.1, 20, 10, 0.09),
        ):
            e = Engine({"forward": FORWARD})
            self.assertEqual(e.measure(pose(0, 19, 10))["b"], "down")
            self.assertIsNone(e.measure(bad)["b"])
            self.assertNotEqual(e.measure(pose(0.2, 8, 10))["b"], "down")

    def test_down_no_nod(self):
        engine = Engine({"forward": FORWARD})
        rr = [
            engine.measure(
                dict(FRAME, t=i / 25, head=[2, -8, 0, 0], gaze=[0, 14], ear=[0.20, 0.26])
            )
            for i in range(53)
        ]
        self.assertTrue(all(x["b"] == "down" and x["eye"] is None for x in rr))
        self.assertEqual(rr[-1]["active"]["B"]["alert"], 2.0)
        self.assertNotIn("A", rr[-1]["active"])

    def test_lateral_and_dropout(self):
        e = Engine({"forward": FORWARD})
        self.assertEqual(e.measure(dict(FRAME, t=0, gaze=[40, 14]))["b"], "right")
        self.assertEqual(e.measure(dict(FRAME, t=0.6, gaze=[0, 16]))["b"], "down")
        self.assertNotEqual(e.measure(dict(FRAME, t=1, gaze=[0, 8]))["b"], "down")
        self.assertNotIn("B", e.measure(dict(FRAME, t=1.1, gaze=[0, 0]))["active"])

    def test_ambiguous_pose_and_insufficient_calibration(self):
        self.assertIsNone(
            zone(dict(FRAME, head=[0, 7], gaze=[0, 10]), {"forward": FORWARD, "down": DOWN}, 4)
        )
        with self.assertRaises(ValueError):
            fit([FRAME] * 4)

    def test_down_calibration(self):
        down = dict(FRAME, head=[0, 14, 0, 0], gaze=[0, 20], ear=[0.19, 0.25])
        e = Engine({"forward": FORWARD, "down": fit([down] * 6)})
        r = e.measure(dict(down, t=0))
        self.assertEqual(r["b"], "down")
        self.assertIsNone(r["eye"])
        self.assertIsNone(e.measure(dict(down, t=0.05, ear=[0.08, 0.08]))["b"])
        self.assertIsNone(e.measure(dict(down, t=0.10, ear=[None, 0.28]))["b"])

    def test_calibrated_zone_before_side(self):
        down = dict(FRAME, head=[30, 14, 0, 0], gaze=[24, 20])
        ref = {"forward": FORWARD, "down": fit([down] * 6)}
        self.assertEqual(zone(down, ref, 4), "down")
        self.assertEqual(zone(down, ref, 2), "down")

    def test_flip_and_loss(self):
        z = StableZone()
        got = [
            z.update(i * 0.04, v, True)
            for i, v in enumerate(["forward", "forward", "down", "forward", "down", "down", "down"])
        ]
        self.assertEqual(got[:4], ["forward"] * 4)
        self.assertEqual(got[-1], "down")
        self.assertIsNone(z.update(0.29, None, False))
        self.assertEqual(z.update(0.32, "forward", True), "forward")
        self.assertEqual(z.update(2, "down", True), "down")

    def test_horizontal_and_panel(self):
        for sign, label in [(-1, "left"), (1, "right")]:
            self.assertEqual(zone(dict(FRAME, gaze=[40 * sign, 0]), {"forward": FORWARD}, 4), label)
        panel = dict(FRAME, gaze=[0, 10], head=[0, 7, 0, 0])
        e = Engine({"forward": FORWARD, "down": DOWN, "panel": fit([panel] * 6)})
        for i in range(10):
            r = e.measure(
                dict(panel, t=0.1 * i, phones=[dict(box=[0.2, 0.6, 0.4, 0.9], area="driver")])
            )
        self.assertEqual(r["b"], "panel")
        self.assertTrue(r["phone"])
        self.assertEqual(r["active"]["B"]["target"], "unknown")

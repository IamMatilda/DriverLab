"""Alert thresholds, missing observations and the rolling 30-second graph."""

import unittest

from analysis_core import Engine, Track
from tests.frames import FRAME


class Alerts(unittest.TestCase):
    def test_exact_limit_once(self):
        a = Track("B", 2)
        for t in (0, 0.5, 1, 1.5, 2, 2.1, 2.22):
            a.step(t, True)
        e = a.step(2.33, False)
        self.assertEqual(e["alert"], 2)
        self.assertAlmostEqual(e["observed"], 2.33)
        self.assertTrue(e["left_cut"])

    def test_return_example(self):
        for bridge in (0, 0.2):
            a = Track("B", 2, bridge)
            finished = [
                e
                for t, v in [
                    (9.910221, True),
                    (11.705801, False),
                    (11.878453, True),
                    (12.1, True),
                    (13.777624, False),
                    (14.1, False),
                ]
                if (e := a.step(t, v))
            ]
            self.assertEqual(len(finished), 1 if bridge else 2)
            self.assertAlmostEqual(sum(e["observed"] for e in finished), 3.694751)
            self.assertEqual(sum(e["alert"] is not None for e in finished), int(bridge > 0))

    def test_eyes_and_gap(self):
        e = Engine()

        def f(t, a):
            return e.measure(dict(FRAME, t=t, ear=[a, a]))

        for t in (0, 0.4, 0.8):
            r = f(t, 0.12)
        self.assertEqual(r["active"]["eyes"]["alert"], 0.8)
        self.assertEqual(f(0.9, None)["events"][0]["stop"], "gap")
        for t in (1, 1.4, 1.8):
            r = f(t, 0.12)
        self.assertIsNone(r["active"]["eyes"]["alert"])
        self.assertFalse(f(1.9, 0.30)["eye"])
        self.assertIsNone(f(2, None)["eye"])

    def test_occlusion(self):
        e = Engine()
        self.assertIsNone(e.measure(dict(FRAME, t=0, ear=[0.1, 0.3]))["eye"])
        self.assertIsNone(e.measure(dict(FRAME, t=1, mar=None))["mouth"])

    def test_reject_nonincreasing_timestamps(self):
        e = Engine()
        e.measure(dict(FRAME, t=1))
        with self.assertRaises(ValueError):
            e.measure(dict(FRAME, t=1))
        with self.assertRaises(ValueError):
            e.measure(dict(FRAME, t=0.9))

    def test_fraction_requires_enough_visible_time(self):
        e = Engine()
        for i in range(61):
            r = e.measure(dict(FRAME, t=i / 2, ear=[0.1, 0.1] if i < 30 else [0.3, 0.3]))
            if i < 36:
                self.assertIsNone(r["d"])
        self.assertEqual(r["d"], 0.5)

    def test_yawn_alert_uses_elapsed_time(self):
        for fps in (5, 10, 30):
            with self.subTest(fps=fps):
                engine = Engine()
                for i in range(2 * fps):
                    row = engine.measure(dict(FRAME, t=i / fps, mar=0.82))
                first_frame = (fps * 3 + 1) // 2
                self.assertAlmostEqual(row["active"]["mouth"]["alert"], first_frame / fps)
                self.assertAlmostEqual(engine.finish()[0]["end"], (2 * fps - 1) / fps)

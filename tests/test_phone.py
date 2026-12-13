"""Phone false positives, temporal confirmation, gaze association and model choice."""

import unittest
from unittest.mock import patch

from analysis_core import Engine, PhoneFilter, Track
from tests.frames import DOWN, FORWARD, FRAME
from vision import Vision


class PhoneFilterTests(unittest.TestCase):
    def setUp(self):
        self.filter = PhoneFilter()

    def find(self, i, box=(0.15, 0.60, 0.4, 0.92), score=0.3, hand=False, area="driver", **kw):
        p = dict(box=box, score=score, hand=hand, area=area)
        return bool(self.filter.apply(dict(FRAME, t=i * 0.05, phones=[p], **kw)))

    def test_reject_face_and_wide_reflections(self):
        cases = [
            ("eye", (0.24, 0.21, 0.34, 0.25), 0.95, True),
            ("cheek", (0.14, 0.28, 0.24, 0.39), 0.45, True),
            ("reflection", (0.42, 0.25, 0.91, 0.35), 0.3, False),
        ]
        for label, box, score, hand in cases:
            with self.subTest(label=label):
                self.filter = PhoneFilter()
                for i in range(10):
                    self.assertFalse(self.find(i, box, score, hand))

    def test_face_cache_is_short(self):
        self.find(0)
        eye = (0.24, 0.21, 0.34, 0.25)
        for i in (1, 2, 3, 4, 10):
            self.assertFalse(self.find(i, eye, 0.9, face=None))
        self.assertTrue(self.find(11, eye, 0.9, face=None))

    def test_weak_requires_three(self):
        self.assertEqual([self.find(i) for i in range(4)], [False, False, True, True])
        self.assertFalse(self.find(4, scene=False))
        self.assertFalse(self.find(5))
        self.assertFalse(self.find(6, area="holder"))

    def test_near_hand(self):
        self.assertFalse(self.find(0))
        self.assertTrue(self.find(1, hand=True))
        self.assertFalse(self.find(2, (0.6, 0.6, 0.8, 0.9), 0.99))
        self.assertFalse(self.find(11, hand=True))

    def test_phone_at_jaw(self):
        box = (0.54, 0.32, 0.6, 0.51)
        self.assertFalse(self.find(0, box, hand=True))
        self.assertTrue(self.find(1, box, hand=True))

    def test_holder_never_confirms(self):
        e = Engine({"forward": FORWARD})
        p = dict(area="ambiguous", score=0.95, box=[0.6, 0.6, 0.77, 0.94])
        for i in range(6):
            row = e.measure(dict(FRAME, t=i / 25, phones=[p]))
            self.assertFalse(row["view"] or row["phone"])


class PhoneEvents(unittest.TestCase):
    def test_phone_only(self):
        e = Engine({"forward": FORWARD, "down": DOWN})
        for i in range(25):
            r = e.measure(
                dict(FRAME, t=i * 0.1, phones=[dict(area="driver", box=[0.2, 0.6, 0.4, 0.9])])
            )
            self.assertFalse(r["active"])
            self.assertEqual(r["phone"], i >= 1)  # second matching frame confirms the phone

    def test_same_alert(self):
        for visible in (False, True):
            e = Engine({"forward": FORWARD, "down": DOWN}, limit=1)
            for i in range(13):
                r = e.measure(
                    dict(
                        FRAME,
                        gaze=[0, 20],
                        head=[0, 14, 0, 0],
                        t=i * 0.1,
                        phones=[dict(area="driver", box=[0.2, 0.6, 0.4, 0.9])] if visible else [],
                    )
                )
            self.assertEqual(r["active"]["B"]["alert"], 1)
            self.assertEqual(r["active"]["B"]["target"], "phone" if visible else "unknown")

    def test_phone_fraction_respects_visible_time(self):
        a = Track("B", 2)
        a.step(0, True, True, True, True)
        a.step(0.25, True, True)
        a.step(0.5, True, False)
        v = a.step(1, False)
        self.assertEqual(v["q"], 0.5)
        self.assertEqual(v["view"], 0.5)
        self.assertEqual(v["target"], "unknown")


class DetectorTests(unittest.TestCase):
    def test_model_cache_does_not_change_default(self):
        v = Vision.__new__(Vision)
        base = object()
        v.detectors = {"n": base}
        with patch("networks.phone_network") as loader:
            opt = v.detector("s")
            self.assertIs(v.detector("n"), base)
            self.assertIs(opt, v.detector("s"))
            loader.assert_called_once_with("s")

    def test_only_known_models(self):
        v = Vision.__new__(Vision)
        v.detectors = {"n": object()}
        self.assertIs(v.detector("n"), v.detectors["n"])
        for size in ["custom", None, {}, "../other.onnx"]:
            with self.assertRaises(ValueError):
                v.detector(size)

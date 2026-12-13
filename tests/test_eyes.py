import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from analysis_core import Engine
from eye_state import EyeDecision
from eye_vision import EyeVision, eye_input
from service import Stream
from tests.frames import sample


def eyes(t, lids=(0.3, 0.3), scores=(0.01, 0.01), visible=True):
    return dict(sample(t, valid=visible), lid_ear=lids, p_closed=scores)


class EyeTests(unittest.TestCase):
    def test_color_and_crop(self):
        pts = np.array([[24.0, 32.0], [0, 0], [0, 0], [40, 32]])
        rgb = np.zeros((64, 64, 3), np.uint8)
        rgb[:, :, 0] = np.arange(64, dtype=np.uint8) * 4
        rgb[:, :, 2] = 250
        crop = eye_input(rgb, pts)
        self.assertEqual(crop.shape, (1, 3, 32, 32))
        self.assertAlmostEqual(float(crop[0, 0, 0, 0]), 123 / 255, 6)
        self.assertIsNone(eye_input(rgb, pts - 22))
        self.assertIsNone(eye_input(np.zeros_like(rgb), pts))

    def test_omz_output_order_and_no_face(self):
        v = EyeVision.__new__(EyeVision)
        v.net = Mock()
        v.net.run.return_value = [np.array([0.02, 0.98])]
        points = [SimpleNamespace(x=0.4, y=0.5) for _ in range(478)]
        points[133].x = points[263].x = 0.65
        v.mesh = Mock()
        result = v.mesh.process.return_value
        result.multi_face_landmarks = [SimpleNamespace(landmark=points)]
        rgb = np.random.default_rng(1).integers(10, 200, (100, 100, 3), dtype=np.uint8)
        self.assertEqual(v.measure(rgb)["p_closed"], [0.02, 0.02])
        result.multi_face_landmarks = []
        self.assertEqual(v.measure(rgb)["p_closed"], [None, None])

    def test_indeterminate(self):
        for pair in [(None, 0.98), (0.99, 0.02), (0.4, 0.41), (float("nan"), 0.99), (-1.0, 0.9)]:
            out = EyeDecision().update(eyes(0, scores=pair))
            self.assertIsNone(out["cnn"])
            self.assertIsNone(out["hybrid"])

    def test_no_geometry_until_good_calibration(self):
        d = EyeDecision()
        for i in range(51):
            d.update(eyes(i / 25, (0.05, 0.04)), warming=True)
        self.assertIsNone(d.base)
        for i in range(51, 102):
            self.assertIsNone(d.update(eyes(i / 25))["ear"])
        self.assertEqual(d.base, [0.3, 0.3])
        r = d.update(eyes(4.12, (0.15, 0.15), (0.95, 0.97)))
        self.assertTrue(r["ear"])
        self.assertFalse(r["cnn"])

    def test_method_controls_alerts_and_fraction(self):
        for k in ("ear", "cnn", "hybrid"):
            stream = Stream(2, 0, eye_mode=k)
            for i in range(51):
                stream.process(eyes(i / 25))
            for i in range(51, 530):
                row = stream.process(eyes(i / 25, (0.21, 0.21), (0.01, 0.01)))
            self.assertEqual(row["eye"], k == "ear" if k != "hybrid" else None)
            if k == "hybrid":
                self.assertIsNone(row["d"])
            else:
                self.assertEqual(row["d"], float(k == "ear"))
            self.assertEqual("eyes" in row["active"], k == "ear")

    def test_closure_timer_restarts_after_a_gap_without_gaze_calibration(self):
        close = ((0.10, 0.11), (0.96, 0.93))
        seq = (
            [((0.3, 0.3), (0.1, 0.1))] * 51
            + [close] * 18
            + [((None, None), (None, None))]
            + [close] * 25
        )
        for mode in ("ear", "cnn", "hybrid"):
            with self.subTest(mode=mode):
                s = Stream(2, 0, eye_mode=mode)
                result = [
                    s.process(eyes(i / 25, *item, visible=False)) for i, item in enumerate(seq)
                ]
                self.assertIsNone(result[69].get("eye"))
                self.assertIsNone(result[89]["active"]["eyes"]["alert"])
                self.assertAlmostEqual(result[90]["active"]["eyes"]["alert"], 3.6)
                self.assertAlmostEqual(s.engine.finish()[0]["alert"], 3.6)

    def test_delayed_camera_and_invalid_mode(self):
        with self.assertRaises(ValueError):
            Engine(eye_mode="bogus")
        e = Engine(eye_mode="cnn")
        for t in (0, 0.2, 0.4, 1.2, 1.4, 1.6):
            self.assertIsNone(e.measure(eyes(t, scores=(0.99, 0.98)))["active"]["eyes"]["alert"])
        self.assertIsNone(e.measure(eyes(1.7, scores=(None, None)))["eye"])


def frame(t, pitch=14, scores=(0.1, 0.9), valid=True):
    return dict(sample(t, valid=valid, pitch=pitch), p_closed=scores, lid_ear=[0.15, 0.15])


def stream():
    s = Stream(2, 0, eye_mode="context")
    for i in range(51):
        s.process(dict(frame(i / 25, 0), lid_ear=[0.3, 0.3]))
    return s


class ContextTests(unittest.TestCase):
    def test_conflict_is_unknown_not_open(self):
        s = stream()
        self.assertIs(s.process(frame(2.04))["eye"], True)
        r = s.process(frame(2.08))
        self.assertIsNone(r["eye"])
        self.assertIs(r["eye_states"]["ear"], True)
        self.assertIsNone(r["eye_states"]["context"])
        self.assertNotIn("eyes", r["active"])
        self.assertIs(s.process(frame(2.12, scores=(0.9, 0.95)))["eye"], True)

    def test_no_veto_in_neutral_pose_or_without_reference(self):
        s = stream()
        for i in range(51, 75):
            r = s.process(frame(i / 25, 0))
        self.assertAlmostEqual(r["active"]["eyes"]["alert"], 2.84)
        e = Engine(eye_mode="context")
        e.eye_decision.base = [0.3, 0.3]
        for t in (0, 0.1, 0.2):
            self.assertIs(e.measure(frame(t))["eye"], True)

    def test_votes_reset_on_gap_or_missing_evidence(self):
        s = stream()
        for t in (2.04, 2.08):
            s.process(frame(t))
        self.assertIs(s.process(frame(2.4))["eye"], True)
        self.assertIsNone(s.process(frame(2.44))["eye"])
        s.process(frame(2.48, valid=False))
        self.assertIs(s.process(frame(2.52))["eye"], True)

    def test_downward_look_still_requires_gaze(self):
        s = stream()
        for i in range(51, 120):
            r = s.process(dict(frame(i / 25), gaze=None))
        self.assertIsNone(r["b"])
        self.assertNotIn("B", r["active"])
        self.assertIsNotNone(r["active"]["eyes"]["alert"])

    def test_same_duration_with_visible_downward_look(self):
        s = stream()
        for i in range(51, 111):
            r = s.process(frame(i / 25))
        self.assertIsNone(r["eye"])
        self.assertIsNotNone(r["active"]["B"]["alert"])
        self.assertNotIn("eyes", r["active"])

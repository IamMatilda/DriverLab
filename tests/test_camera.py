"""Camera and file calibration, user profiles and optional demo clips."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pilot
import service
from analysis_core import fit_reference
from service import Stream, validated_profile
from tests.frames import DOWN, FORWARD, FRAME, pose, sample


class CameraCalibration(unittest.TestCase):
    def test_slow_android_webcam(self):
        s = Stream(2, 0, live=True)
        for t in (0, 0.8, 1.547, 2.4):
            result = s.process(sample(t))
            self.assertEqual(result["progress"]["stage"], "forward")
        last = s.process(sample(3.2))
        self.assertIsNone(last["progress"]["stage"])
        self.assertEqual(last["refs"]["forward"]["n"], 5)
        self.assertEqual(s.process(sample(4))["b"], "forward")

    def test_missing_face_then_recovery(self):
        s = Stream(2, 0, live=True)
        for i in range(60):
            self.assertEqual(s.process(sample(i * 0.1, False))["progress"]["count"], 0)
        s.process(sample(6))
        for t in (6.2, 6.6, 7.2):
            s.process(sample(t))
        self.assertEqual(s.process(sample(8.1, False))["progress"]["count"], 4)
        self.assertIsNone(s.process(sample(8.3))["progress"]["stage"])

    def test_wait_for_two_seconds(self):
        s = Stream(2, 0, live=True)
        for i in range(200):
            self.assertEqual(s.process(sample(i / 100))["progress"]["stage"], "forward")
        self.assertIsNone(s.process(sample(2))["progress"]["stage"])

    def test_both_poses_slow(self):
        s = Stream(2, 0, True, live=True)
        for i in range(5):
            r = s.process(sample(i * 0.8))
        self.assertEqual(r["progress"]["stage"], "down")
        for i in range(5):
            r = s.process(sample(4 + i * 0.8, pitch=20))
        self.assertIsNone(r["progress"]["stage"])
        self.assertEqual(s.process(sample(8, pitch=20))["b"], "down")

    def test_file_window_still_fixed(self):
        s = Stream(2, 0)
        s.process(sample(0))
        with self.assertRaises(ValueError):
            s.process(sample(2.1))

    def test_guided_calibration(self):
        camera = Stream(2, 0, live=True, extended=True)
        for i in range(170):
            # Each prompt needs its own reference. Reusing the same frame
            # for all six poses would produce six identical distances.
            yaw, pitch = {
                "forward": (0, 0),
                "down": (0, 20),
                "left": (-28, 0),
                "right": (28, 0),
                "panel": (12, 12),
                "mirror": (10, -12),
                None: (0, 0),
            }[camera.stage]
            camera.process(dict(FRAME, t=0.1 * i, head=[yaw, pitch, 0, 0], gaze=[yaw, pitch]))
        self.assertIsNone(camera.stage)
        self.assertEqual(
            list(camera.engine.ref), ["forward", "down", "left", "right", "panel", "mirror"]
        )
        self.assertEqual(Stream(2, 0, extended=True).sequence, ["forward"])

    def test_camera_only_profile(self):
        profile = {"forward": FORWARD, "down": DOWN}
        stream = Stream(2, 0, live=True, profile=profile)
        self.assertIsNone(stream.stage)
        self.assertEqual(stream.process(dict(FRAME, t=0))["b"], "forward")
        self.assertEqual(Stream(2, 0, profile=profile).stage, "forward")

    def test_invalid_profiles(self):
        for bad in [
            {},
            {"forward": None},
            {"left": FORWARD},
            {"forward": dict(FORWARD, m=[float("nan")] * 6)},
            {"forward": dict(FORWARD, s=[0] * 4)},
            {"forward": dict(FORWARD, n=1)},
        ]:
            with self.assertRaises(ValueError):
                validated_profile(bad)


class ReferenceTests(unittest.TestCase):
    def test_exclude_blink_and_turn(self):
        ref = fit_reference([FRAME] * 6 + [pose(0.1, ear=0.09), pose(0.2, horizontal=32)])
        self.assertEqual(ref, FORWARD)

    def test_reject_inconsistent_reference(self):
        with self.assertRaisesRegex(ValueError, "меняется"):
            fit_reference([pose(i, gaze=(-1) ** i * 21) for i in range(10)])
        with self.assertRaises(ValueError):
            fit_reference([pose(i, ear=0.09) for i in range(10)])

    def test_recalibrate_invalid_profile(self):
        bad = dict(forward=FORWARD, down=FORWARD)
        with self.assertRaises(ValueError):
            validated_profile(bad)
        with self.assertRaisesRegex(ValueError, "движения вниз"):
            validated_profile(
                dict(forward=FORWARD, down=fit_reference([pose(0, horizontal=30)] * 6))
            )
        stream = Stream(2, 0, live=True, profile=bad)
        self.assertTrue(stream.process(pose(0))["progress"]["retry"])
        self.assertEqual(stream.engine.ref, {})
        self.assertEqual(validated_profile(dict(forward=FORWARD, down=DOWN))["down"], DOWN)

    def test_oblique_camera_requires_both_lid_and_vertical_evidence(self):
        def profile(gaze, ear):
            r = pose(0, gaze=gaze, horizontal=-18, ear=ear)
            return validated_profile(
                dict(forward=FORWARD, down=fit_reference([r] * 6, forward=False))
            )

        self.assertIn("down", profile(5, 0.23))
        for gaze, ear in [(0, 0.23), (5, 0.29), (15, 0.08)]:
            with self.assertRaises(ValueError):
                profile(gaze, ear)

    def test_keep_first_pose_on_retry(self):
        stream = Stream(2, 0, down=True, live=True)
        for t in (0, 0.5, 1, 1.5, 2, 3, 3.5, 4, 4.5, 5):
            out = stream.process(pose(t))
        self.assertEqual(out["progress"]["stage"], "down")
        self.assertIn("совпадают", out["progress"]["retry"])
        self.assertEqual(set(out["refs"]), {"forward"})
        self.assertEqual(stream.process(pose(5.1))["progress"]["count"], 0)
        for t in (6, 6.5, 7, 7.5, 8):
            out = stream.process(pose(t, 20, 14))
        self.assertIsNone(out["progress"]["stage"])
        self.assertFalse(out["progress"]["retry"])
        self.assertEqual(out["refs"]["down"]["m"], DOWN["m"])
        self.assertNotIn("cal", stream.process(pose(8.1)))

    def test_slow_stream_one_blink_needs_only_one_extra_frame(self):
        stream = Stream(2, 0, live=True)
        for i in range(5):
            out = stream.process(pose(i * 0.7, ear=0.08 if i == 2 else 0.3))
        self.assertEqual(out["progress"]["stage"], "forward")
        out = stream.process(pose(3.5))
        self.assertEqual(out["refs"]["forward"]["n"], 5)
        self.assertIsNone(out["progress"]["stage"])

    def test_file_fallback_explicit(self):
        stream = Stream(2, 0, down=True)
        for i in range(11):
            out = stream.process(pose(i * 0.5))
        self.assertIn("только вперёд", out["calibration_note"])
        self.assertEqual(set(stream.engine.ref), {"forward"})
        self.assertIn("b", out)


class DemoAvailability(unittest.TestCase):
    def test_optional_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "DriverMVT"
            out = Path(tmp) / "pilot"
            with (
                patch.object(service, "DATA", data),
                patch.object(pilot, "DATA", data),
                patch.object(service, "OUT", out),
            ):
                self.assertEqual(service.available_examples(), [])
                data.mkdir()
                (data / "catalog.csv").write_text(
                    "ID;Driver;Video\n4376;5;sample.mp4\n", encoding="utf8"
                )
                (data / "sample.mp4").touch()
                self.assertEqual(service.available_examples(), [])
                out.mkdir()
                (out / "4376.json").write_text("[]")
                self.assertEqual(service.available_examples(), ["4376"])

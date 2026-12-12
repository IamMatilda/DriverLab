"""Regression cases for slow webcams and temporary loss of the driver."""
import unittest
from service import Stream


def sample(t, valid=True, pitch=0):
    return dict(t=t,head=[0,pitch,0,0] if valid else None,
                gaze=[0,pitch] if valid else None,ear=[.30,.31] if valid else [None,None],
                face=[.25,.25,.6,.7] if valid else None,mar=.4,scene=True,phones=[])


class CameraCalibration(unittest.TestCase):
    def test_slow_android_webcam(self):
        s=Stream(2,0,live=True)
        for t in (0,.8,1.547,2.4):
            result=s.process(sample(t))
            self.assertEqual(result['progress']['stage'],'forward')
        last=s.process(sample(3.2))
        self.assertIsNone(last['progress']['stage'])
        self.assertEqual(last['refs']['forward']['n'],5)
        self.assertEqual(s.process(sample(4))['b'],'forward')

    def test_missing_face_then_recovery(self):
        s=Stream(2,0,live=True)
        for i in range(60):
            self.assertEqual(s.process(sample(i*.1,False))['progress']['count'],0)
        s.process(sample(6))
        for t in (6.2,6.6,7.2):
            s.process(sample(t))
        self.assertEqual(s.process(sample(8.1,False))['progress']['count'],4)
        self.assertIsNone(s.process(sample(8.3))['progress']['stage'])

    def test_wait_for_two_seconds(self):
        s=Stream(2,0,live=True)
        for i in range(200):
            self.assertEqual(s.process(sample(i/100))['progress']['stage'],'forward')
        self.assertIsNone(s.process(sample(2))['progress']['stage'])

    def test_both_poses_slow(self):
        s=Stream(2,0,True,live=True)
        for i in range(5):r=s.process(sample(i*.8))
        self.assertEqual(r['progress']['stage'],'down')
        for i in range(5):r=s.process(sample(4+i*.8,pitch=20))
        self.assertIsNone(r['progress']['stage'])
        self.assertEqual(s.process(sample(8,pitch=20))['b'],'down')

    def test_file_window_still_fixed(self):
        s=Stream(2,0)
        s.process(sample(0))
        with self.assertRaises(ValueError):s.process(sample(2.1))

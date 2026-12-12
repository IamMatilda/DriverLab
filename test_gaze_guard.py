import unittest

from analysis_core import Engine, fit_reference
from service import Stream, validated_profile
from test_driver import R, F, D


def sample(t, gaze=0, head=0, ear=.30, horizontal=0):
    return dict(R, t=t, head=[0,head,0,0], gaze=[horizontal,gaze], ear=[ear,ear])


def warnings(engine, measurements):
    seq = [engine.measure(r) for r in measurements]
    events = [e for row in seq for e in row['events']] + engine.finish()
    return [e for e in events if e['kind']=='B' and e['alert'] is not None]


class ReferenceTests(unittest.TestCase):
    def test_exclude_blink_and_turn(self):
        ref = fit_reference([R]*6 + [sample(.1,ear=.09),sample(.2,horizontal=32)])
        self.assertEqual(ref, F)

    def test_reject_inconsistent_reference(self):
        with self.assertRaisesRegex(ValueError, 'меняется'):
            fit_reference([sample(i, gaze=(-1)**i * 21) for i in range(10)])
        with self.assertRaises(ValueError):
            fit_reference([sample(i, ear=.09) for i in range(10)])

    def test_recalibrate_invalid_profile(self):
        bad = dict(forward=F, down=F)
        with self.assertRaises(ValueError):
            validated_profile(bad)
        with self.assertRaisesRegex(ValueError, 'движения вниз'):
            validated_profile(dict(forward=F, down=fit_reference([sample(0,horizontal=30)]*6)))
        stream = Stream(2, 0, live=True, profile=bad)
        self.assertTrue(stream.process(sample(0))['progress']['retry'])
        self.assertEqual(stream.engine.ref, {})
        self.assertEqual(validated_profile(dict(forward=F,down=D))['down'],D)

    def test_oblique_camera_requires_both_lid_and_vertical_evidence(self):
        def profile(gaze, ear):
            r = sample(0, gaze=gaze, horizontal=-18, ear=ear)
            return validated_profile(dict(forward=F,down=fit_reference([r]*6,forward=False)))
        self.assertIn('down',profile(5,.23))
        for gaze,ear in [(0,.23),(5,.29),(15,.08)]:
            with self.assertRaises(ValueError):
                profile(gaze,ear)

    def test_keep_first_pose_on_retry(self):
        stream = Stream(2, 0, down=True, live=True)
        for t in (0,.5,1,1.5,2,3,3.5,4,4.5,5):
            out = stream.process(sample(t))
        self.assertEqual(out['progress']['stage'],'down')
        self.assertIn('совпадают',out['progress']['retry'])
        self.assertEqual(set(out['refs']),{'forward'})
        self.assertEqual(stream.process(sample(5.1))['progress']['count'],0)
        for t in (6,6.5,7,7.5,8):
            out = stream.process(sample(t,20,14))
        self.assertIsNone(out['progress']['stage'])
        self.assertFalse(out['progress']['retry'])
        self.assertEqual(out['refs']['down']['m'],D['m'])
        self.assertNotIn('cal',stream.process(sample(8.1)))

    def test_slow_stream_one_blink_needs_only_one_extra_frame(self):
        stream = Stream(2, 0, live=True)
        for i in range(5):
            out = stream.process(sample(i*.7, ear=.08 if i==2 else .3))
        self.assertEqual(out['progress']['stage'],'forward')
        out = stream.process(sample(3.5))
        self.assertEqual(out['refs']['forward']['n'],5)
        self.assertIsNone(out['progress']['stage'])

    def test_file_fallback_explicit(self):
        stream = Stream(2,0,down=True)
        for i in range(11):
            out = stream.process(sample(i*.5))
        self.assertIn('только вперёд',out['calibration_note'])
        self.assertEqual(set(stream.engine.ref),{'forward'})
        self.assertIn('b',out)


class GuardTests(unittest.TestCase):
    def test_no_latched_alert_after_short_excursion(self):
        frames = [sample(i/10,13 if i==0 else 8) for i in range(25)]
        self.assertEqual(len(warnings(Engine({'forward':F},guarded=False),frames)),1)
        self.assertFalse(warnings(Engine({'forward':F}),frames))

    def test_sustained_gaze_and_supported_movement(self):
        for gaze, pitch, ear in ((19,0,.30),(13,10,.30),(13,0,.24)):
            with self.subTest(gaze=gaze,pitch=pitch,ear=ear):
                frames = [sample(i/10,gaze,pitch,ear) for i in range(24)]
                events = warnings(Engine({'forward':F}),frames)
                self.assertEqual(len(events),1)
                self.assertAlmostEqual(events[0]['alert'],2.)

    def test_noise_and_yaw_do_not_create_down(self):
        ref = dict(F,s=[2,2,3,8])
        self.assertNotEqual(Engine({'forward':ref}).measure(sample(0,17))['b'],'down')
        e = Engine({'forward':F})
        self.assertEqual(e.measure(sample(0,horizontal=38))['b'],'right')
        self.assertNotEqual(e.measure(sample(.1,0,18))['b'],'down')

    def test_gaze_returns_with_head_still_down(self):
        e = Engine({'forward':F})
        for i in range(10):
            e.measure(sample(i/10,38,20))
        self.assertEqual(e.measure(sample(1,16,20,.37))['raw_b'],'forward')

    def test_missing_and_closed_clear_hold(self):
        for bad in (dict(sample(.1),gaze=None),dict(sample(.1),ear=[None,.3]),
                    sample(.1,20,10,.09)):
            e = Engine({'forward':F})
            self.assertEqual(e.measure(sample(0,19,10))['b'],'down')
            self.assertIsNone(e.measure(bad)['b'])
            self.assertNotEqual(e.measure(sample(.2,8,10))['b'],'down')

    def test_two_pose_classification_unchanged(self):
        a,b = [Engine({'forward':F,'down':D},guarded=v) for v in (False,True)]
        for i in range(40):
            r = sample(i/10, 20 if i>5 else 0, 14 if i>5 else 0)
            self.assertEqual(a.measure(r),b.measure(r))
        self.assertEqual(a.finish(),b.finish())


if __name__ == '__main__':
    unittest.main()

import unittest

from analysis_core import Engine, PhoneFilter
from service import Stream, validated_profile
from fatigue_study import fixed_counts
from unittest.mock import patch
from test_driver import R, F, D
from vision import Vision


class AdaptiveTests(unittest.TestCase):
    def test_down_no_nod(self):
        engine=Engine({'forward':F})
        rr=[engine.measure(dict(R,t=i/25,head=[2,-8,0,0],gaze=[0,14],ear=[.20,.26]))
            for i in range(53)]
        self.assertTrue(all(x['b']=='down' and x['eye'] is None for x in rr))
        self.assertEqual(rr[-1]['active']['B']['alert'],2.)
        self.assertNotIn('A',rr[-1]['active'])

    def test_uncertain_eyes_do_not_carry_label(self):
        e=Engine({'forward':F})
        e.measure(dict(R,t=.01,gaze=[0,16]))
        self.assertIsNone(e.measure(dict(R,t=.05,gaze=[0,16],ear=[.12,.28]))['b'])
        self.assertIsNone(e.measure(dict(R,t=.1,gaze=[0,16],ear=[.10,.10]))['b'])
        self.assertIsNone(e.measure(dict(R,t=.15,gaze=None))['b'])

    def test_lateral_and_dropout(self):
        e=Engine({'forward':F})
        self.assertEqual(e.measure(dict(R,t=0,gaze=[40,14]))['b'],'right')
        self.assertEqual(e.measure(dict(R,t=.6,gaze=[0,16]))['b'],'down')
        self.assertNotEqual(e.measure(dict(R,t=1,gaze=[0,8]))['b'],'down')
        self.assertNotIn('B',e.measure(dict(R,t=1.1,gaze=[0,0]))['active'])

    def test_former_rules_reproducible(self):
        e=Engine({'forward':F},adaptive=False)
        self.assertIsNone(e.measure(dict(R,t=0,gaze=[0,14],ear=[.20,.26]))['b'])

    def test_edge_of_cheek(self):
        d=PhoneFilter()
        for i in range(6):
            p=dict(area='driver',score=.45,box=[.14,.28,.24,.39],hand=True)
            self.assertEqual(d.apply(dict(R,t=i/25,phones=[p])),[])

    def test_holder_never_confirms(self):
        e=Engine({'forward':F})
        p=dict(area='ambiguous',score=.95,box=[.6,.6,.77,.94])
        for i in range(6):
            row=e.measure(dict(R,t=i/25,phones=[p]))
            self.assertFalse(row['view'] or row['phone'])

    def test_camera_only_profile(self):
        profile={'forward':F,'down':D}
        stream=Stream(2,0,live=True,profile=profile)
        self.assertIsNone(stream.stage)
        self.assertEqual(stream.process(dict(R,t=0))['b'],'forward')
        self.assertEqual(Stream(2,0,profile=profile).stage,'forward')

    def test_invalid_profiles(self):
        for bad in [{},{'forward':None},{'left':F},{'forward':dict(F,m=[float('nan')]*6)},
                    {'forward':dict(F,s=[0]*4)}, {'forward':dict(F,n=1)}]:
            with self.assertRaises(ValueError):validated_profile(bad)

    def test_warning_latency_in_time_and_in_frames(self):
        for fps in (5,10,30):
            rr=[dict(R,t=i/fps,mar=.82) for i in range(fps*4)]
            e=Engine()
            for row in rr:
                m=e.measure(row)
            self.assertAlmostEqual(m['active']['mouth']['alert'],(fps*3+1)//2/fps)
            alerts=fixed_counts(rr)
            self.assertEqual(alerts['mouth'],[33/fps] if len(rr)>=34 else [])

    def test_model_cache_does_not_change_default(self):
        v=Vision.__new__(Vision)
        base=object()
        v.detectors={'n':base}
        with patch('networks.phone_network') as loader:
            opt=v.detector('s')
            self.assertIs(v.detector('n'),base)
            self.assertIs(opt,v.detector('s'))
            loader.assert_called_once_with('s')

    def test_only_known_models(self):
        v=Vision.__new__(Vision)
        v.detectors={'n':object()}
        self.assertIs(v.detector('n'),v.detectors['n'])
        for size in ['custom',None,{},'../other.onnx']:
            with self.assertRaises(ValueError):v.detector(size)

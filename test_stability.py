import unittest

from analysis_core import Engine, PhoneFilter, StableZone, zone, fit
from test_driver import R, F, D
from service import Stream


class Filtering(unittest.TestCase):
    def setUp(self):
        self.filter = PhoneFilter()

    def find(self, i, box=(.15,.60,.4,.92), score=.3, hand=False, area='driver', **kw):
        p = dict(box=box,score=score,hand=hand,area=area)
        return bool(self.filter.apply(dict(R,t=i*.05,phones=[p],**kw)))

    def test_confident_eye_is_never_phone(self):
        for i in range(10):
            self.assertFalse(self.find(i,(.24,.21,.34,.25),.95,True))

    def test_face_cache_is_short(self):
        self.find(0)
        eye=(.24,.21,.34,.25)
        for i in (1,2,3,4,10):
            self.assertFalse(self.find(i,eye,.9,face=None))
        self.assertTrue(self.find(11,eye,.9,face=None))

    def test_weak_wide_box(self):
        for i in range(7):
            self.assertFalse(self.find(i,(.42,.25,.91,.35)))

    def test_weak_requires_three(self):
        self.assertEqual([self.find(i) for i in range(4)], [False,False,True,True])
        self.assertFalse(self.find(4,scene=False))
        self.assertFalse(self.find(5))
        self.assertFalse(self.find(6,area='holder'))

    def test_near_hand(self):
        self.assertFalse(self.find(0))
        self.assertTrue(self.find(1,hand=True))
        self.assertFalse(self.find(2,(.6,.6,.8,.9),.99))
        self.assertFalse(self.find(11,hand=True))

    def test_phone_at_jaw(self):
        box=(.54,.32,.6,.51)
        self.assertFalse(self.find(0,box,hand=True))
        self.assertTrue(self.find(1,box,hand=True))

    def test_down_calibration(self):
        down=dict(R,head=[0,14,0,0],gaze=[0,20],ear=[.19,.25])
        e=Engine({'forward':F,'down':fit([down]*6)})
        r=e.measure(dict(down,t=0))
        self.assertEqual(r['b'],'down')
        self.assertIsNone(r['eye'])
        self.assertIsNone(e.measure(dict(down,t=.05,ear=[.08,.08]))['b'])
        self.assertIsNone(e.measure(dict(down,t=.10,ear=[None,.28]))['b'])

    def test_calibrated_zone_before_side(self):
        down=dict(R,head=[30,14,0,0],gaze=[24,20])
        ref={'forward':F,'down':fit([down]*6)}
        self.assertEqual(zone(down,ref,4),'down')
        self.assertEqual(zone(down,ref,2),'down')

    def test_flip_and_loss(self):
        z=StableZone()
        got=[z.update(i*.04,v,True) for i,v in enumerate(['forward','forward','down','forward','down','down','down'])]
        self.assertEqual(got[:4],['forward']*4)
        self.assertEqual(got[-1],'down')
        self.assertIsNone(z.update(.29,None,False))
        self.assertEqual(z.update(.32,'forward',True),'forward')
        self.assertEqual(z.update(2,'down',True),'down')

    def test_no_invented_gaze(self):
        e=Engine({'forward':F,'down':D})
        e.measure(dict(R,t=.05))
        self.assertIsNone(e.measure(dict(R,t=.10,gaze=None))['b'])
        self.assertIsNone(e.measure(dict(R,t=.15,ear=[.05,.05]))['b'])

    def test_horizontal_and_panel(self):
        for sign,label in [(-1,'left'),(1,'right')]:
            self.assertEqual(zone(dict(R,gaze=[40*sign,0]),{'forward':F},4),label)
        panel=dict(R,gaze=[0,10],head=[0,7,0,0])
        e=Engine({'forward':F,'down':D,'panel':fit([panel]*6)})
        for i in range(10):
            r=e.measure(dict(panel,t=.1*i,phones=[dict(box=[.2,.6,.4,.9],area='driver')]))
        self.assertEqual(r['b'],'panel')
        self.assertTrue(r['phone'])
        self.assertEqual(r['active']['B']['target'],'unknown')

    def test_guided_calibration(self):
        camera=Stream(2,0,live=True,extended=True)
        for i in range(170):
            # Each prompt needs its own reference. Reusing the same frame
            # for all six poses would produce six identical distances.
            yaw,pitch={'forward':(0,0),'down':(0,20),'left':(-28,0),'right':(28,0),
                       'panel':(12,12),'mirror':(10,-12),None:(0,0)}[camera.stage]
            camera.process(dict(R,t=.1*i,head=[yaw,pitch,0,0],gaze=[yaw,pitch]))
        self.assertIsNone(camera.stage)
        self.assertEqual(list(camera.engine.ref),['forward','down','left','right','panel','mirror'])
        self.assertEqual(Stream(2,0,extended=True).sequence,['forward'])

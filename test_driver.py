import unittest
from analysis_core import Engine,Track,fit,zone
from evaluation import score
from copy import deepcopy


R=dict(head=[0,0,0,0],gaze=[0,0],ear=[.3,.3],mar=.33,face=[.2,.1,.6,.5],phones=[],scene=True)
F=fit([R]*6)
D=fit([dict(R,head=[0,14,0,0],gaze=[0,20])]*6)


class Checks(unittest.TestCase):
    def test_exact_limit_once(self):
        a=Track('B',2)
        for t in (0,.5,1,1.5,2,2.1,2.22):a.step(t,True)
        e=a.step(2.33,False)
        self.assertEqual(e['alert'],2)
        self.assertAlmostEqual(e['observed'],2.33)
        self.assertTrue(e['left_cut'])

    def test_return_example(self):
        for bridge in (0,.2):
            a=Track('B',2,bridge)
            finished=[e for t,v in [(9.910221,True),(11.705801,False),(11.878453,True),
                        (12.1,True),(13.777624,False),(14.1,False)] if (e:=a.step(t,v))]
            self.assertEqual(len(finished),1 if bridge else 2)
            self.assertAlmostEqual(sum(e['observed'] for e in finished),3.694751)
            self.assertEqual(sum(e['alert'] is not None for e in finished),int(bridge>0))

    def test_eyes_and_gap(self):
        e=Engine()
        def f(t,a):return e.measure(dict(R,t=t,ear=[a,a]))
        for t in (0,.4,.8):r=f(t,.12)
        self.assertEqual(r['active']['eyes']['alert'],.8)
        self.assertEqual(f(.9,None)['events'][0]['stop'],'gap')
        for t in (1,1.4,1.8):r=f(t,.12)
        self.assertIsNone(r['active']['eyes']['alert'])
        self.assertFalse(f(1.9,.30)['eye'])
        self.assertIsNone(f(2,None)['eye'])

    def test_occlusion(self):
        e=Engine();self.assertIsNone(e.measure(dict(R,t=0,ear=[.1,.3]))['eye'])
        self.assertIsNone(e.measure(dict(R,t=1,mar=None))['mouth'])

    def test_phone_only(self):
        e=Engine({'forward':F,'down':D})
        for i in range(25):
            r=e.measure(dict(R,t=i*.1,phones=[dict(area='driver',box=[.2,.6,.4,.9])]))
            self.assertFalse(r['active'])
            self.assertEqual(r['phone'], i>=1)  # second matching frame confirms the phone

    def test_same_alert(self):
        for visible in (False,True):
            e=Engine({'forward':F,'down':D},limit=1)
            for i in range(13):
                r=e.measure(dict(R,gaze=[0,20],head=[0,14,0,0],t=i*.1,
                                 phones=[dict(area='driver',box=[.2,.6,.4,.9])] if visible else []))
            self.assertEqual(r['active']['B']['alert'],1)
            self.assertEqual(r['active']['B']['target'],'phone' if visible else 'unknown')

    def test_q(self):
        a=Track('B',2)
        a.step(0,True,True,True,True)
        a.step(.25,True,True)
        a.step(.5,True,False)
        v=a.step(1,False)
        self.assertEqual(v['q'],.5)
        self.assertEqual(v['view'],.5)
        self.assertEqual(v['target'],'unknown')

    def test_time(self):
        e=Engine();e.measure(dict(R,t=1))
        with self.assertRaises(ValueError):e.measure(dict(R,t=1))
        with self.assertRaises(ValueError):e.measure(dict(R,t=.9))

    def test_window(self):
        e=Engine()
        for i in range(61):
            r=e.measure(dict(R,t=i/2,ear=[.1,.1] if i<30 else [.3,.3]))
            if i<36:self.assertIsNone(r['d'])
        self.assertEqual(r['d'],.5)

    def test_yawn(self):
        e=Engine()
        for i in range(20):r=e.measure(dict(R,t=i*.1,mar=.81))
        self.assertEqual(r['active']['mouth']['alert'],1.5)
        self.assertAlmostEqual(e.finish()[0]['end'],1.9)

    def test_pairs(self):
        for th in (.3,.5,.7):
            r=score([(1,3)],[(1,3,2),(1,3.2,2)],3600,th)
            self.assertEqual((r['tp'],r['fp'],r['fn'],r['false_per_hour']),(1,1,0,1))
            self.assertEqual(r['pairs'][0]['prediction'],0)
        self.assertIsNone(score([],[],60)['recall'])
        self.assertEqual(score([(1,2)],[],5)['recall'],0)
        with self.assertRaises(ValueError):score([],[],0)

    def test_unknown(self):
        self.assertIsNone(zone(dict(R,head=[0,7],gaze=[0,10]),{'forward':F,'down':D},4))
        with self.assertRaises(ValueError):fit([R]*4)


if __name__=='__main__':unittest.main()

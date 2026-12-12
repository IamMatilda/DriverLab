import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from extended_gaze import IDS, SOURCE, windows
from review_score import labels
from yawdd_study import groups, measure


class ExtendedStudy(unittest.TestCase):
    def test_unique_sources_and_no_calibration_in_windows(self):
        self.assertEqual(len(set(SOURCE.values())),44)
        data=list(windows())
        self.assertEqual(len(data),32)
        self.assertEqual(len({u for u,_ in data}),31)
        self.assertEqual(sum(len(x[-1]) for _,x in data),15)
        for u,((s,e),(a,b),truth) in data:
            self.assertIn(u,IDS)
            self.assertTrue(s<e and a<b and (e<=a or b<=s))
            prev=a
            for x,y in truth:
                self.assertTrue(prev<=x<y<=b)
                prev=y
            for k,(_,span,_) in data:
                if k==u and span!=(a,b):
                    self.assertTrue(span[1]<=a or span[0]>=b)
                    self.assertTrue(span[1]<=s or span[0]>=e)

    def test_review_uses_time_and_excludes_uncertain(self):
        times={2:1,3:2,4:2.99,5:4.99,6:6}
        entry=dict(first=2,stop=6,ranges=[[2,4],[4,5]],state='open')
        self.assertIsNone(labels(entry,times))
        entry['state']='unsure'
        self.assertIsNone(labels(entry,times))
        entry['state']='done'
        self.assertEqual(len(labels(entry,times)),1)
        entry['ranges']=[]
        self.assertEqual(labels(entry,times),[])

    def test_bad_review_ranges(self):
        for intervals in ([[0,5]],[[1,8]],[[1,5],[2,6]],[[4,4]],[[4,3]]):
            with self.assertRaises(ValueError):
                labels(dict(first=1,stop=8,state='done',ranges=intervals),list(range(9)))

    def test_selects_one_complete_triplet(self):
        with TemporaryDirectory() as d,patch('yawdd_study.ROOT',Path(d)):
            for name in ('1-FemaleGlasses','1-FemaleNoGlasses','1-MaleGlasses'):
                for label in ('Normal','Talking','Yawning'):
                    (Path(d)/(name+'-'+label+'.avi')).touch()
            (Path(d)/'2-MaleGlasses-Normal.avi').touch()
            selected=groups()
            self.assertEqual(set(selected),{'1F','1M'})
            self.assertEqual(selected['1F']['Normal'].name,'1-FemaleGlasses-Normal.avi')

    def test_mouth_count_rule_and_reset(self):
        raw=[[i,i/10,.80,[.3,.3]] for i in range(50)]
        self.assertEqual(measure(raw,1)['counts_alarm'],1)
        self.assertEqual(measure(raw,2)['counts_alarm'],0)
        self.assertEqual(measure(raw,2)['time_alarm'],1)
        self.assertEqual(measure(raw[:8],1)['time_alarm'],0)

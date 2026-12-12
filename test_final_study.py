"""Protocol invariants. No source media or weights required."""
import json
from pathlib import Path
import unittest

from final_study import REVIEW, segments
from evaluation import score


class FinalProtocol(unittest.TestCase):
    def test_unknown_breaks_a_run(self):
        labels = ['alert', 'microsleep', 'microsleep', None, 'microsleep', 'alert']
        self.assertEqual(list(segments(labels)), [(0,1,'alert'),(1,3,'microsleep'),
                                                (3,4,None),(4,5,'microsleep'),(5,6,'alert')])
        self.assertEqual(list(segments([])), [])

    def test_review_windows(self):
        data = json.loads(Path(__file__).with_name('review_v6.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(len({(v['uid'],v['window'][0]) for v in data}), 36)
        self.assertEqual([x['id'] for x in data if x['exclude']], ['d28'])
        for d in data:
            start, end = d['window']
            self.assertEqual(len(d['local']),len(d['intervals']))
            last = 0
            for (i,j),(a,b) in zip(d['local'],d['intervals']):
                self.assertTrue(last<=i<j<=end-start and 0<=a<b)
                last = j
        for key, n in [('s',6),('d',14)]:
            self.assertEqual(sum(b-a>=2 for row in data if row['id'].startswith(key)
                                 and not row['exclude'] for a,b in row['intervals']),n)

    def test_target_review(self):
        self.assertEqual(set(REVIEW),{3,5,6,7})
        for chars in REVIEW.values():
            self.assertEqual(len(chars),10)
            for s in chars:
                self.assertEqual(len(s),5)
                self.assertTrue(set(s)<=set('DFER?'))

    def test_alert_during_look_can_fail_overlap(self):
        result = score([[1.775,14.838]], [[2.110,4.254,4.120]], 16)
        self.assertEqual((result['tp'],result['fp'],result['fn']),(0,1,1))

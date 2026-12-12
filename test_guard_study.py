import unittest

from guard_study import run_case, summary
from test_gaze_guard import sample


class PairedStudyTests(unittest.TestCase):
    def compare(self, marks, unstable=False):
        cal = [dict(sample(i*.1, gaze=20*(-1)**i if unstable else 0), i=i) for i in range(10)]
        frames = [dict(sample(1+i*.1, gaze=19), i=i+10) for i in range(25)]
        rows = run_case('synthetic','test','10',cal,frames,1,2.5,marks,None)
        return rows, list(summary(rows))

    def test_activity_class_does_not_create_event_labels(self):
        rows, stats = self.compare(None)
        for row in rows:
            self.assertEqual(row['count'],1)
            self.assertIsNone(row['fp'])
        for stat in stats:
            self.assertIsNone(stat['tp'])
            self.assertIsNone(stat['controls'])
            self.assertEqual(stat['alerts'],1)

    def test_time_threshold_uses_unrounded_pts(self):
        for row in self.compare([[0,1.999999]])[0]:
            self.assertEqual((row['tp'],row['fp']),(0,1))
        for row in self.compare([[0,2.]])[0]:
            self.assertEqual((row['tp'],row['fp']),(1,0))

    def test_rejection_removes_both_members_from_comparison(self):
        rows, stats = self.compare([], unstable=True)
        self.assertEqual([x['rejected'] for x in stats],[0,1])
        self.assertEqual(rows[0]['count'],1)
        self.assertIsNone(rows[1]['count'])
        for stat in stats:
            self.assertEqual(stat['paired'],0)
            self.assertIsNone(stat['coverage'])
            self.assertIsNone(stat['per_hour'])


if __name__ == '__main__':
    unittest.main()

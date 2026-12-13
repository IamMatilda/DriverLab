"""Experimental veto on disputed lid closures during downward movement."""
from collections import deque
from eye_state import EyeDecision, pair


class ContextEyes(EyeDecision):
    def __init__(self, ref, both=False):
        super().__init__()
        self.ref = ref
        self.both = both
        self.votes = deque(maxlen=24)

    def update(self, row, *, warming=False):
        t = row['t']
        if self.last is not None and t - self.last > .25:
            self.votes.clear()
        result = super().update(row, warming=warming)
        if warming:
            return
        result['context'] = result['ear']
        scores = row['p_closed']
        head, gaze = row['head'], row['gaze']
        if (not self.ref or not head or not gaze or not pair(scores)
                or not pair(row['ear']) or not pair(row['lid_ear'])
                or min(scores) < 0 or max(scores) > 1):
            self.votes.clear()
            return result
        m = self.ref['m']
        down = gaze[1] - m[3] >= 12 or head[1] - m[1] >= 8
        open_eye = (max if self.both else min)(scores) <= .35
        visible = min(m[4:]) >= .1 and max(a/b for a,b in zip(row['ear'],m[4:])) >= .60
        vote = down and visible and open_eye
        self.votes.append((t, vote))
        while t-self.votes[0][0] > .25:
            self.votes.popleft()
        count = sum(v for _,v in self.votes)
        # A conflicting measurement is missing evidence, not an open eye.
        if (result['ear'] is True and down and visible and min(scores) < .65
                and count >= 2 and 2 * count > len(self.votes)):
            result['context'] = None
        return result

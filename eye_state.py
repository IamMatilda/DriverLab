"""Causal eye decisions. True means closed, False open, None unobservable."""
from collections import deque
from math import isfinite
from statistics import median


MODES = ('legacy', 'ear', 'cnn', 'hybrid', 'context')


def pair(values):
    return len(values) == 2 and all(x is not None and isfinite(x) for x in values)


class EyeDecision:
    """One instance per stream. Calibration never uses test labels or future frames."""
    def __init__(self):
        self.base = self.start = self.last = self.ear = None
        self.block = []
        self.recent = deque()

    def calibrate(self, t, lids):
        if self.base is not None:
            return
        if self.start is None:
            self.start = t
        self.block.append(lids)
        if t - self.start < 2 - 1e-9:
            return
        usable = [v for v in self.block if pair(v)]
        if len(usable) >= max(5, len(self.block)/2):
            center = [median(c) for c in zip(*usable)]
            if min(center) >= .12:
                self.base = center
        self.block.clear()
        self.start = None

    def update(self, row, *, warming=False):
        t = row['t']
        lids, scores = row['lid_ear'], row['p_closed']
        if self.last is not None and t - self.last > .5:
            self.ear = self.start = None
            self.recent.clear()
            self.block.clear()
        self.last = t
        ready = self.base is not None
        self.calibrate(t, lids)
        if warming:
            return
        norm = None
        if ready and pair(lids):
            norm = [a/b for a,b in zip(lids,self.base)]
            if max(norm) < .8:
                self.ear = True
            elif min(norm) > .88:
                self.ear = False
            elif min(norm) < .8 or max(norm) > .88:
                self.ear = None
        else:
            self.ear = None

        cnn = hybrid = None
        if pair(scores) and all(0 <= s <= 1 for s in scores):
            self.recent.append((t,scores))
            while self.recent[0][0] < t - .20 - 1e-9:
                self.recent.popleft()
            smoothed = [median(c) for c in zip(*(v for _,v in self.recent))]
            if min(smoothed) >= .65:
                cnn = True
            elif max(smoothed) <= .35:
                cnn = False
            # Accept a clear EAR change with support from at least one eye.
            # With a less pronounced change require agreement of both classifiers.
            if norm is not None:
                if self.ear is True and (cnn is True or
                        (max(norm) < .60 and max(smoothed) >= .65)):
                    hybrid = True
                elif self.ear is False and min(smoothed) <= .35:
                    hybrid = False
        else:
            self.recent.clear()
        return dict(ear=self.ear, cnn=cnn, hybrid=hybrid)

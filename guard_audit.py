"""Audit calibration on the seven archived examples and losses on SDDD."""
from statistics import median
import json

from analysis_core import Engine, features, fit, fit_reference
from evaluation import score
from guard_study import cases, write
from service import check_pose
from study_inputs import CHECKS, OUT


def archived():
    for uid, front, lower, (a,b), truth in CHECKS:
        files = (OUT/(uid+'.jsonl')).read_text().splitlines()
        x = {r['i']: r for r in map(json.loads, files)}
        start = x[a]['t']
        durations = [(x[l]['t']-start, x[h]['t']-start) for l,h in truth]
        for old in (True,False):
            f = [x[i] for i in range(*front)]
            refs = {'forward':fit(f) if old else fit_reference(f)}
            if lower:
                d = [x[i] for i in range(*lower)]
                down = fit(d) if old else fit_reference(d,forward=False)
                if not old:
                    check_pose('down',down,refs)
                refs['down'] = down
            eng = Engine(refs,guarded=not old)
            seq = [eng.measure(x[i]) for i in range(a,b+1)]
            events = [e for row in seq for e in row['events']] + eng.finish()
            signals = [[e[k]-start for k in ('start','end','alert')] for e in events
                       if e['kind']=='B' and e['alert'] is not None]
            metrics = score(durations,signals,x[b]['t']-start)
            yield dict(uid=uid, first=a, stop=b, poses=len(refs), version='old' if old else 'new',
                       tp=metrics['tp'], fp=metrics['fp'], fn=metrics['fn'], alerts=json.dumps(signals),
                       reference=json.dumps(durations))


def audit():
    for name,uid,hz,cal,frames,base,seconds,marks,_ in cases():
        if name != 'SDDD-review':
            continue
        ref = fit_reference(cal)
        eng = Engine({'forward':ref})
        readings = [eng.measure(r) for r in frames]
        for a,b in marks:
            ids = [i for i,r in enumerate(frames) if a <= r['t']-base < b]
            observed = [v for i in ids if (v:=features(frames[i])) is not None]
            z = [readings[i]['b'] for i in ids]
            start = None
            longest = 0.
            for i,val in zip(ids,z):
                if val != 'down':
                    start = None
                    continue
                if start is None:
                    start = frames[i]['t']
                end = frames[i+1]['t'] if i+1<len(frames) else frames[i]['t']
                longest = max(longest,end-start)
            delta = [round(median(v[j] for v in observed)-ref['m'][j],2)
                     if observed else None for j in range(4)]
            yield dict(uid=uid,hz=hz,start=a+base,stop=b+base,duration=b-a,
                       eligible=int(b-a>=2),samples=len(ids),measured=len(observed),
                       head_yaw=delta[0],head_pitch=delta[1],gaze_yaw=delta[2],gaze_pitch=delta[3],
                       down=z.count('down'),side=sum(v in ('right','left','side') for v in z),
                       unknown=z.count(None),longest_down=round(longest,3))


if __name__ == '__main__':
    write('archived.csv',list(archived()))
    write('episodes.csv',list(audit()))

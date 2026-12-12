"""Prespecified production rules and diagnostic replays on the same measurement streams."""
from extended_gaze import read, fit, Engine, OUT, score, write
import csv
import json
import numpy as np


def data(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def replay():
    results=[]
    for row in data('windows.csv'):
        if row['method']!='B':
            continue
        uid,hz=row['uid'],row['hz']
        start,stop=int(row['first']),int(row['stop'])
        a,b=int(row['cal_start']),int(row['cal_stop'])
        truth=json.loads(row['reference'])
        samples=read(uid,hz)
        ref=fit([r for r in samples if a<=r['i']<b])
        rr=[r for r in samples if start<=r['i']<stop]
        # Times relative to the source MP4 frame. No interpolation in the input.
        t0=float(row['pts_start'])
        for adaptive in (False,True):
            engine=Engine({'forward':ref},adaptive=adaptive,guarded=False)
            seq=[engine.measure(r) for r in rr]
            signals=[e for r in seq for e in r['events']]+engine.finish()
            alarms=[(e['start']-t0,e['end']-t0,e['alert']-t0)
                    for e in signals if e['kind']=='B' and e['alert'] is not None]
            s=score(truth,alarms,float(row['seconds']))
            if adaptive:
                assert (s['tp'],s['fp'])==(int(row['tp']),int(row['fp']))
            results.append(dict(uid=uid,hz=hz,start=start,adaptive=int(adaptive),
                                baseline_pitch=ref['m'][3],tp=s['tp'],fp=s['fp'],fn=s['fn'],
                                controls=int(not truth),known=sum(r['b'] in ('forward','down') for r in seq)))
    write('replay.csv',results)


def bootstrap():
    rows=data('yaw.csv')
    paired=[]
    for hz in ('10','5'):
        for positive in (True,False):
            people={}
            for r in rows:
                if r['hz']!=hz or (r['label']=='Yawning')!=positive:
                    continue
                new=int(int(r['time_alarm'])>0)
                old=int(int(r['counts_alarm'])>0)
                people.setdefault(r['person'],[]).append((old,new))
            assert len(people)==85 and all(len(g)==(1 if positive else 2) for g in people.values())
            pairs=np.array(list(people.values()))
            delta=(pairs[:,:,1]-pairs[:,:,0]).mean(axis=1)
            rng=np.random.default_rng(20261212)
            means=rng.choice(delta,(10000,len(delta)),replace=True).mean(axis=1)
            lo,hi=np.percentile(means,[2.5,97.5])
            paired.append(dict(hz=hz,group='yaw' if positive else 'control',clips=pairs.size//2,
                               counts_hits=pairs[:,:,0].sum(),time_hits=pairs[:,:,1].sum(),
                               difference=delta.mean(),low=lo,high=hi))
    write('paired.csv',paired)


if __name__=='__main__':
    bootstrap()
    replay()

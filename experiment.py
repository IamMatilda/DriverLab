"""Evaluate the fixed DriverMVT control sample. No videos or detections in git."""
import argparse
import csv
import json
from itertools import groupby
from pathlib import Path
import av

from analysis_core import Engine, fit
from evaluation import score
from networks import load_models
from pilot import DATA, table
from vision import Vision

OUT = Path('runs-v2')
# Zero-based frame numbers. Bounds are half-open. Visual proxy labels.
# forward calibration, down calibration, scoring interval, down inside that interval
GAZE = {
    '788': ((0,60),None,(670,1303),(710,1289)),
    '2419': ((180,240),(100,135),(1368,1430),(1375,1418)),
    '602': ((20,100),(450,550),(687,831),(707,810)),
    '3379': ((23,51),(65,100),(360,493),(381,481)),
}
# Every 100th frame. Skip cases where a sleeve conceals most of the phone.
CONTROL = {'788':1777, '2419':1685, '602': 1781, '3379': 1697, '2763': 1729, '1780': 1678}
EXCLUDE = {'788':{800,900}, '2419':{1200}, '1780': {400,1400}}
ABSENT = {'788':{0,100,200,300,400,500,600,700,1700}, '2419':{1300,1400,1500,1600}, '602': {0,100,400}}
PILOT = {'4376':[(278,421)], '4132':[(0,329),(1135,1278)],
         '4129':[(285,356),(565,716)], '2':[(1355,1386)], '513':[(860,966)]}


def extract():
    v=Vision(load_models())
    try:
        for uid,n in CONTROL.items():
            save(v,uid,DATA/'Контроль'/(uid+'.mp4'),set(range(n)))
        for uid,_,name,*_ in table('catalog.csv'):
            if uid in PILOT:
                rows=json.loads((Path('pilot')/(uid+'.json')).read_text())
                save(v,'pilot'+uid,next(DATA.rglob(name)),{r['i'] for r in rows})
    finally:
        v.close()


def save(v,uid,path,indices):
    with av.open(str(path)) as video, (OUT/(uid+'.jsonl')).open('w') as f:
        for i,fr in enumerate(video.decode(video=0)):
            if i in indices:
                r=v.measure(fr.to_ndarray(format='rgb24'))
                print(json.dumps(dict(**r,i=i,t=fr.time)),file=f)


def read(uid):
    with (OUT/(uid+'.jsonl')).open() as f:
        return [json.loads(line) for line in f]


def analyze(rr,ref,enhanced):
    engine=Engine(ref,enhanced=enhanced,adaptive=False)
    rows=[dict(**r,**engine.measure(r)) for r in rr]
    return rows, [e for r in rows for e in r['events']]+engine.finish()


def changes(labels):
    return sum(1 for _ in groupby(labels))-1


def gaze(uid,rows,enhanced):
    f,d,(a,b),(lo,hi)=GAZE[uid]
    ref={'forward':fit(rows[slice(*f)])}
    if d:
        ref['down']=fit(rows[slice(*d)])
    # Include the following frame only to close the right edge.
    rr,events=analyze(rows[a:b+1],ref,enhanced)
    start=rr[0]['t']
    t=lambda i: rows[i]['t']-start
    reference=[(t(lo),t(hi))] if t(hi)-t(lo)>=2 else []
    for key in ('a','b'):
        labels=[r[key] for r in rr[:-1]]
        known=sum(z in ('forward','down') for z in labels)
        ok=sum(z==('down' if lo<=i<hi else 'forward') for i,z in enumerate(labels,a))
        signals=[e for e in events if e['kind']==key.upper() and e['alert'] is not None]
        m=score(reference,[(e['start']-start,e['end']-start,e['alert']-start) for e in signals],t(b))
        candidates=[e for e in events if e['kind']==key.upper() and e['observed']>=.15]
        linked=sum(e.get('target')=='phone' for e in candidates) if key=='b' else ''
        yield [uid,int(enhanced),key,b-a,known,ok,changes(labels),changes([r['raw_'+key] for r in rr[:-1]]),round(t(hi)-t(lo),3),
               len(candidates),linked,m['tp'],m['fp'],m['fn'],m['median_delay'],
               m['pairs'][0]['iou'] if m['pairs'] else None]
    write(f'trace-{uid}-{int(enhanced)}',['i','seconds','visual','a','b','phone'],
          ([r['i'],r['t']-start,int(lo<=r['i']<hi),r['a'],r['b'],int(r['phone'])] for r in rr[:-1]))


def write(name,head,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


def evaluate():
    phones,windows,results=[],[],[]
    for uid,n in CONTROL.items():
        rr=read(uid)
        assert [r['i'] for r in rr]==list(range(n))
        baseline,_=analyze(rr,{},False)
        filtered,_=analyze(rr,{},True)
        for i in range(0,n,100):
            if i not in EXCLUDE.get(uid,()):
                phones.append([uid,i,int(i not in ABSENT.get(uid,())),int(baseline[i]['phone']),int(filtered[i]['phone'])])
        if uid in GAZE:
            for mode in (False,True):
                results.extend(gaze(uid,rr,mode))
    for uid,intervals in PILOT.items():
        rows=read('pilot'+uid)
        ref={}
        if uid=='4376':
            ref={k:fit([r for r in rows if a<=r['i']<b]) for k,a,b in [('forward',278,287),('down',287,339)]}
        for mode in (False,True):
            rr,_=analyze(rows,ref,mode)
            for a,b in intervals:
                group=[r for r in rr if a<=r['i']<b]
                assert len(group)==b-a
                windows.append([uid,a,b,int(mode),sum(r['phone'] for r in group),
                                changes([r['b'] for r in group]) if ref else ''])
    write('phones',['id','i','visible','base','filtered'],phones)
    write('pilot-summary',['id','from','to','filtered','phone','changes_b'],windows)
    write('gaze',['id','filtered','method','frames','known','correct','changes','raw_changes','visual_sec',
                  'candidates','linked','tp','fp','fn','delay','iou'],results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--extract',action='store_true')
    OUT.mkdir(exist_ok=True)
    if parser.parse_args().extract:
        extract()
    evaluate()

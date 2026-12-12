"""Evaluate the frozen rules, including a revision of two sparse visual labels."""
import csv
import json
from statistics import median
from itertools import groupby

from analysis_core import Engine,fit
from evaluation import score
from experiment import GAZE,read
from study_inputs import CHECKS,OUT

# Preserve experiment.py for reproducing the first pilot. A denser visual check
# revealed a short return to the road in each of these two windows.
REVISIONS={'788':[(710,1219),(1229,1289)], '3379':[(381,437),(449,481)]}


def data():
    for uid,(f,d,span,down) in GAZE.items():
        rr=read(uid)
        for size in ('224','448'):
            sample={}
            for line in (OUT/(uid+'-sizes.jsonl')).read_text().splitlines():
                x=json.loads(line)
                i=x['i']
                g,ms=x['sizes'].get(size,(None,None))
                sample[i]=dict(rr[i],gaze=g,net_ms=ms)
            yield 'tune',uid,size,sample,f,d,span,REVISIONS.get(uid,[down])
    for uid,f,d,span,positives in CHECKS:
        sample={r['i']:r for r in map(json.loads,(OUT/(uid+'.jsonl')).read_text().splitlines())}
        yield 'check',uid,'224',sample,f,d,span,positives


def evaluate(group,uid,size,sample,f,d,span,positives):
    refs={'forward':fit([sample[i] for i in range(*f)])}
    if d:refs['down']=fit([sample[i] for i in range(*d)])
    a,b=span
    def t(i):return sample[i]['t']-sample[a]['t']
    intervals=[(t(i),t(j)) for i,j in positives if t(j)-t(i)>=2.]
    times=[x['net_ms'] for x in sample.values() if x.get('net_ms') is not None]
    target=[any(start<=i<stop for start,stop in positives) for i in range(a,b)]
    for algo in ['base','v2','v3']:
        engine=Engine(refs,enhanced=algo!='base',adaptive=algo=='v3',guarded=False)
        seq=[engine.measure(sample[i]) for i in range(a,b+1)]
        events=[e for r in seq for e in r['events']]+engine.finish()
        with (OUT/f'{uid}-{a}-{size}-{algo}.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['i','t','visual','A','B','phone','eye','mouth'])
            for i,(r,y) in enumerate(zip(seq,target),a):
                writer.writerow([i,t(i),int(y),r['a'],r['b'],int(r['phone']),r['eye'],r['mouth']])
        for method in ('A','B'):
            labels=[r[method.lower()] for r in seq[:-1]]
            known=sum(z in ('forward','down') for z in labels)
            ok=sum(z==('down' if y else 'forward') for y,z in zip(target,labels))
            hits=sum(y and z=='down' for y,z in zip(target,labels))
            alarm=[e for e in events if e['kind']==method and e['alert'] is not None]
            signals=[(e['start']-sample[a]['t'],e['end']-sample[a]['t'],e['alert']-sample[a]['t']) for e in alarm]
            m=score(intervals,signals,t(b))
            sensitivity={str(int(th*10)):score(intervals,signals,t(b),threshold=th)['tp'] for th in (.3,.7)}
            yield dict(tp03=sensitivity['3'],tp07=sensitivity['7'],
                       duration_error=m['pairs'][0]['duration_error'] if m['pairs'] else None,group=group,uid=uid,start=a,size=size,algo=algo,method=method,frames=b-a,
                       seconds=round(t(b),5),known=known,correct=ok,down=sum(target),hits=hits,
                       switches=sum(1 for _ in groupby(labels))-1,tp=m['tp'],fp=m['fp'],fn=m['fn'],
                       delay=m['median_delay'],iou=m['pairs'][0]['iou'] if m['pairs'] else None,
                       alerts_with_phone=sum(e.get('target')=='phone' for e in alarm) if method=='B' else None,
                       net_ms=median(times) if times else None)


def run():
    rows=[row for settings in data() for row in evaluate(*settings)]
    with (OUT/'gaze.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    run()

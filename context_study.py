"""Paired comparison of disputed eye closures. No training or changes to thresholds."""
import json
from pathlib import Path

from analysis_core import Engine, Track
from dmd_study import fixed_reference, rows, write, aggregate
from dmd_plan import FPS
from evaluation import score
from eye_state import EyeDecision
from eye_study import recordings, intervals
from extract_context import load
from context_eyes import ContextEyes


OUT = Path('runs-v9')
MODES = ('ear', 'both', 'either')


def decision(ref, mode):
    return EyeDecision() if mode == 'ear' else ContextEyes(ref, both=mode=='both')


def replay(q, c, ref, base, mode):
    a,b = c['a'],c['b']
    eng = Engine({'forward':ref}, eye_mode='ear' if mode=='ear' else 'context')
    if mode=='both':
        eng.eye_decision.both = True
    eng.eye_decision.base = base
    seq = [eng.measure(r) for r in rows(q,a,b)]
    events = [e for s in seq for e in s['events']] + eng.finish()
    def signals(kind):
        return [e for e in events if e['kind']==kind and e['alert'] is not None]
    truth = [((x-a)/FPS,(y-a)/FPS) for x,y in c['ref']]
    alarms = [(e['start'],e['end'],e['alert']) for e in signals('B')]
    times = [a+round(z*FPS) for _,_,z in alarms]
    lids = [a+round(e['alert']*FPS) for e in signals('eyes')]
    matched = [any(x<=t<y for t in times) for x,y in c['ref']]
    return dict(uid=q['uid'],group=q['group'],kind=c['kind'].split('_')[0],start=a,mode=mode,
                refs=len(truth),hits=sum(matched),iou50=score(truth,alarms,(b-a)/FPS)['tp'],
                signals=len(times),outside=sum(not any(x<=t<y for x,y in c['ref']) for t in times),
                lids=len(lids),during=sum(any(x<=t<y for x,y in c['ref']) for t in lids),
                unknown=sum(s['eye'] is None for s in seq),total=len(seq),
                closures=lids,gaze=times,matched=matched)


def dmd():
    for f in sorted(Path('runs-v8/samples').glob('*.json'), key=lambda f:int(f.stem)):
        q = json.loads(f.read_bytes())
        ref,base = fixed_reference(q)
        if not ref:
            continue
        for c in q['clips']:
            if not c['kind'].startswith('phonecall'):
                for mode in MODES:
                    yield replay(q,c,ref,base,mode)


def night(record):
    uid = record['uid']
    data,ref = load(record)
    truth = intervals(record['truth'])
    control = intervals(record['controls'])
    for mode in MODES:
        eyes = decision(ref,mode)
        track = Track('eyes',.8)
        times = []
        unknown = 0
        def capture(event):
            if event and event['alert'] is not None:
                times.append(round(event['alert']*25))
        for i,r in enumerate(data):
            state = eyes.update(r,warming=i<51)
            if i>=51:
                flag = state['ear' if mode=='ear' else 'context']
                unknown += flag is None
                capture(track.step(i/25,flag))
        capture(track.close(data[-1]['t'],'end'))
        matched = [any(x<=t<y for t in times) for x,y in truth]
        yield dict(uid=uid,mode=mode,calibrated=int(ref is not None),refs=len(truth),
                   hits=sum(matched),control=sum(any(x<=t<y for x,y in control) for t in times),
                   other=sum(not any(x<=t<y for x,y in truth+control) for t in times),
                   unknown=unknown,total=len(data)-51,closures=times,matched=matched)


def main():
    OUT.mkdir(exist_ok=True)
    data = list(dmd())
    n = [r for rec in recordings() for r in night(rec)]
    for name,detail,groups,keys in [
        ('dmd',data,['group','kind','mode'],['refs','hits','iou50','signals','outside','lids','during','unknown','total']),
        ('night',n,['mode'],['calibrated','refs','hits','control','other','unknown','total'])]:
        write(OUT/(name+'.csv'),detail)
        summary = aggregate(detail,groups,keys)
        if name=='night':
            for r in summary:
                r['files'] = r.pop('clips')
                del r['subjects']
        write(OUT/(name+'_summary.csv'),summary)
        for r in summary:
            print(*r.values())


if __name__=='__main__':
    main()

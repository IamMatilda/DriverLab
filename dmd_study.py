"""Compare phone detections across cameras and alerts during DMD texting intervals."""
from collections import defaultdict
from statistics import median
import csv
import json

from analysis_core import Engine, fit_reference
from dmd_index import OUT, DEV
from dmd_plan import STRIDE, FPS
from evaluation import score


def rows(q,a,b):
    for i in range(a,b,STRIDE):
        yield dict(**q['observations'][str(i)],i=i,t=(i-a)/FPS,mar=None,
                   phones=[],scene=True,face=None)


def fixed_reference(q):
    cal=list(rows(q,*q['cal']))
    try:
        ref=fit_reference(cal)
    except ValueError:
        return None,None
    pairs=[r['lid_ear'] for r in cal if None not in r['lid_ear']]
    base=None
    if len(pairs)>=max(5,len(cal)/2):
        candidate=[median(col) for col in zip(*pairs)]
        if min(candidate)>=.12:
            base=candidate
    return ref,base


def gaze(q,c,ref,base):
    a,b=c['a'],c['b']
    assert a>=q['cal'][1] and c['unlabelled']==0
    gt=[((x-a)/FPS,(y-a)/FPS) for x,y in c['ref']]
    truth=[(x,y) for x,y in c['ref']]
    for mode in ('legacy','ear'):
        if mode=='ear' and base is None:
            continue
        machine=Engine({'forward':ref},eye_mode=mode)
        if machine.eye_decision:
            machine.eye_decision.base=base
        seq=[machine.measure(r) for r in rows(q,a,b)]
        events=[e for s in seq for e in s['events']]+machine.finish()
        closures=[a+round(e['alert']*FPS) for e in events if e['kind']=='eyes' and e['alert'] is not None]
        for k in ('A','B') if mode=='legacy' else ('B',):
            alarms=[(e['start'],e['end'],e['alert']) for e in events
                    if e['kind']==k and e['alert'] is not None]
            matched=score(gt,alarms,(b-a)/FPS)
            times=[a+round(z*FPS) for _,_,z in alarms]
            inside=[any(i<=s<j for s in times) for i,j in truth]
            binary=sum(r[k.lower()] in ('forward','down') for r in seq)
            yield dict(method=k if mode=='legacy' else 'B_ear',
                       n=len(gt),hit=sum(inside),iou50=matched['tp'],signals=len(times),
                       frames=len(seq),binary=binary,ref=truth,det=times,matched=inside,
                       eye_signals=len(closures),eye_during_ref=sum(any(x<=t<y for x,y in truth)
                                                                  for t in closures))


def evaluate(q):
    ref,base=fixed_reference(q)
    gaze_rows=[]
    phone_rows=[]
    record=dict(uid=q['uid'],group=q['group'])
    for c in q['clips']:
        kind=c['kind'].split('_')[0]
        item=dict(**record,kind=kind,side=c['kind'].split('_')[-1] if kind!='safe' else '',
                  start=c['a'],end=c['b'])
        ps=[q['phone'][str(t)] for t in c['points']]
        valid=[p for p in ps if p['labeled']==int(kind!='safe')]
        face=[p['face']>=.25 for p in valid]
        body=[p['body']>=.25 for p in valid]
        phone_rows.append(dict(**item,frames=len(valid),ignored=len(ps)-len(valid),
            face=sum(face),body=sum(body),both=sum(x and y for x,y in zip(face,body)),
            face_majority=int(sum(face)>=3),body_majority=int(sum(body)>=3)))
        if kind=='phonecall':
            continue
        if ref is None:
            continue
        for m in gaze(q,c,ref,base):
            gaze_rows.append(dict(**item,boundary=int(c['cut']),**m))
    refrow=dict(**record,shift=q['shift']['body'],neutral_start=q['cal'][0],valid=ref['n'] if ref else 0,
                eye_base=base,check_frames=q['checked'],gaze_evaluated=int(ref is not None),
                total_refs=sum(len(c['ref']) for c in q['clips'] if c['kind'].startswith('texting')))
    return [refrow],phone_rows,gaze_rows


def aggregate(data,keys,counts):
    bins=defaultdict(list)
    for row in data:
        bins[tuple(row[key] for key in keys)].append(row)
    return [dict(**dict(zip(keys,k)),subjects=len(set(r['uid'] for r in v)),clips=len(v),
                 **{metric:sum(r[metric] for r in v) for metric in counts})
            for k,v in sorted(bins.items())]


def write(path,data):
    with path.open('w',encoding='utf-8-sig',newline='') as fp:
        out=csv.DictWriter(fp,fieldnames=list(data[0]))
        out.writeheader()
        for r in data:
            out.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()})


def report(samples):
    cal,p,g=[],[],[]
    for q in samples:
        assert q['group']==('dev' if q['uid'] in DEV else 'check')
        one,phone,gaze_rows=evaluate(q)
        cal.extend(one)
        p.extend(phone)
        g.extend(gaze_rows)
    s1=aggregate(p,['group','kind'],['frames','ignored','face','body','both','face_majority','body_majority'])
    s2=aggregate(g,['group','kind','method'],['n','hit','iou50','signals','frames','binary','boundary',
                                            'eye_signals','eye_during_ref'])
    return dict(calibration=cal,phones=p,gaze=g,phone_summary=s1,gaze_summary=s2)


def main():
    files=sorted((OUT/'samples').glob('*.json'),key=lambda f:int(f.stem))
    samples=[json.loads(f.read_bytes())for f in files]
    assert len(samples)==14 and len(set(r['uid'] for r in samples))==14
    results=report(samples)
    for name,tab in results.items():
        write(OUT/(name+'.csv'),tab)
        if name.endswith('_summary'):
            for r in tab:
                print(*r.values())


if __name__=='__main__':
    main()

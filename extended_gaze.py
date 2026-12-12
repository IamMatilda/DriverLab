"""Visible downward looks. Frame indices [first, stop), original video, starts from 0."""
from extended_study import OUT, SOURCE, IDS, source
from analysis_core import Engine, fit
from evaluation import score
import av, json, csv, hashlib

# (calibration, evaluation, prolonged downward looks). Visual screening only, no eye tracker.
WINDOWS = {
    '3137': ((470,560), (645,919), [(723,885)]),
    '1228': ((465,535), (962,1312), [(1008,1092),(1107,1176),(1188,1257)]),
    '2697': ((453,503), (1270,1434), [(1329,1410)]),
    '82': ((645,715), (986,1330), [(1020,1239)]),
    '3975a': ((120,210), (357,1698), [(482,807),(816,1212),(1218,1650)]),
    '617b': ((264,318), (382,643), [(516,604)]),
    '3180a': ((531,596), (0,492), [(84,448)]),
    '3180b': ((1080,1150), (600,886), [(680,869)]),
    '3379a': ((1510,1580), (503,1120), [(528,1095)]),
    '2763a': ((470,555), (1195,1625), [(1284,1476)]),
    '447': ((45,124), (170,630), []),
    '632': ((260,330), (380,905), []),
    '1267': ((90,164), (200,1270), []),
    '3830': ((407,478), (520,1260), []),
    '884': ((60,140), (165,1645), []),
    '797': ((89,164), (475,1675), []),
    '204': ((315,400), (441,1595), []),
    '335': ((420,481), (510,1120), []),
    '4126': ((61,141), (165,1615), []),
    '4159': ((45,125), (340,1602), []),
    '4235': ((35,109), (135,1560), []),
    '4307': ((130,211), (240,1600), []),
    '4412': ((300,395), (430,1550), []),
    '4035': ((125,218), (265,990), []),
    '4316': ((158,230), (258,1625), []),
    '4229': ((270,360), (380,1650), []),
    '4123': ((110,201), (254,1664), []),
    '4238': ((162,242), (270,1602), []),
    '1228a': ((250,333), (380,1624), []),
    '788b': ((100,173), (220,1615), []),
    '2763b': ((450,540), (570,1645), []),
}
EXTRA = {'3180a': ((531,596),(598,851),[(603,825)])}


def windows():
    yield from WINDOWS.items()
    yield from EXTRA.items()


def full():
    from vision import Vision
    from networks import load_models
    from unittest.mock import patch
    cache=OUT/'full'
    cache.mkdir(parents=True,exist_ok=True)
    if all((cache/(uid+'.jsonl')).exists() for uid in WINDOWS):
        return
    v=Vision(load_models())
    try:
        with patch("vision.phones", lambda *args: []):
            for uid,(_,_,events) in WINDOWS.items():
                dest=cache/(uid+'.jsonl')
                if dest.exists():
                    continue
                wanted=set()
                for key,(cal,(a,b),_) in windows():
                    if key==uid:
                        wanted.update(range(*cal))
                        wanted.update(range(a,b+1))
                with av.open(str(source(uid))) as video, dest.with_suffix('.tmp').open('w') as f:
                    for i,fr in enumerate(video.decode(video=0)):
                        if i in wanted:
                            roi=(.35,0,1,1) if '/Driver 4/' in SOURCE[uid] else (0,0,1,1)
                            data=v.measure(fr.to_ndarray(format='rgb24'),roi)
                            print(json.dumps(dict(**data,t=fr.time,i=i)),file=f)
                        if i>=max(wanted):
                            break
                dest.with_suffix('.tmp').replace(dest)
                print(uid,len(wanted),flush=True)
    finally:
        v.close()

def write(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(uid,hz='10'):
    file=(OUT/'full' if hz=='native' else OUT)/(uid+'.jsonl')
    return list(map(json.loads,file.read_text().splitlines()))


def evaluate(uid, timestamps, cal, span, truth, hz):
    rr=read(uid,hz)
    ref=fit([r for r in rr if cal[0]<=r['i']<cal[1]])
    x,y=span
    start=timestamps[x]
    duration=timestamps[y]-start
    known=[(timestamps[a]-start,timestamps[b]-start) for a,b in truth]
    assert all(b-a>=2 for a,b in known)
    assert cal[1]<=x or cal[0]>=y
    # Freeze all algorithm settings; first sample >= start, stop before right edge.
    data=[r for r in rr if x<=r['i']<y]
    engine=Engine({'forward':ref},guarded=False)
    seq=[engine.measure(r) for r in data]
    events=[e for r in seq for e in r['events']]+engine.finish()
    for key in ('A','B'):
        alarms=[(e['start']-start,e['end']-start,e['alert']-start)
                for e in events if e['kind']==key and e['alert'] is not None]
        s=score(known,alarms,duration)
        matches={p['ref']:p for p in s['pairs']}
        yield dict(uid=uid,driver=SOURCE[uid].split('/')[1],hz=hz,method=key,
                   first=x,stop=y,cal_start=cal[0],cal_stop=cal[1],
                   seconds=duration,pts_start=start,samples=len(data),
                   binary=sum(r[key.lower()] in ('down','forward') for r in seq),
                   tp=s['tp'],fp=s['fp'],fn=s['fn'],
                   tp03=score(known,alarms,duration,.3)['tp'],
                   tp07=score(known,alarms,duration,.7)['tp'],
                   frames=json.dumps(truth),reference=json.dumps(known),predicted=json.dumps(alarms),
                   matched=json.dumps(matches),delay=s['median_delay'])


def report(native=True):
    summary=[]
    results=[]
    for uid in IDS:
        with av.open(str(source(uid))) as v:
            v.streams.video[0].thread_type='AUTO'
            times=[fr.time for fr in v.decode(video=0)]
        assert all(t2>t1 for t1,t2 in zip(times,times[1:]))
        raw=read(uid)
        assert all(r['t']==times[r['i']] for r in raw)
        summary.append(dict(uid=uid,driver=SOURCE[uid].split('/')[1],archive=SOURCE[uid],
                            sha256=hashlib.sha256(source(uid).read_bytes()).hexdigest(),
                            seconds=round(times[-1]-times[0],5),frames=len(times),samples=len(raw),
                            head=sum(bool(r['head']) for r in raw),
                            both=sum(bool(r['head'] and r['gaze']) for r in raw),
                            annotated=int(uid in WINDOWS)))
        for key,(cal,span,truth) in windows():
            if key!=uid:
                continue
            results.extend(evaluate(uid,times,cal,span,truth,'10'))
            if native:
                results.extend(evaluate(uid,times,cal,span,truth,'native'))
    assert len(set(r['sha256'] for r in summary))==len(summary)
    write('videos.csv',summary)
    write('windows.csv',results)
    if native:
        pts={uid:{r['i']:r['t'] for r in read(uid,'native')} for uid in WINDOWS}
        (OUT/'timestamps.json').write_text(json.dumps(pts))


if __name__=='__main__':
    full()
    report()

"""DMD s2. Deterministic selection on the annotated mosaic time axis."""
from collections import defaultdict
from itertools import groupby
import json
from dmd_index import CACHE, DEV

FPS = 744/25
STRIDE = 3
TWO = 60
FIVE = 149


def spans(seq):
    start=0
    for state,run in groupby(seq):
        end=start+sum(1 for _ in run)
        if state:
            yield (start,end)
        start=end


def annotation(uid):
    j=json.loads((CACHE/f'{uid}-s2.json').read_bytes())['openlabel']
    streams={key:v['stream_properties'] for key,v in j['streams'].items()}
    shift={name:streams[name+'_camera']['sync']['frame_shift'] for name in ('body','face')}
    n=min(shift[k]+streams[k+'_camera']['total_frames'] for k in shift)
    start=max(shift.values())
    masks=defaultdict(lambda: bytearray(n))
    for category in ('actions','objects'):
        for key,v in j[category].items():
            label=v['type']
            if not label.startswith(('driver_actions/','gaze_on_road/')) and label!='cellphone':
                continue
            for w in v.get('frame_intervals',[]):
                a,b=max(0,w['frame_start']),min(n,w['frame_end']+1)
                if b>a:
                    masks[label][a:b]=b'\x01'*(b-a)
    road=masks['gaze_on_road/looking_road']
    away=masks['gaze_on_road/not_looking_road']
    phone=masks['cellphone']
    safe=masks['driver_actions/safe_drive']
    valid=[x+y==1 for x,y in zip(road,away)]
    safe_windows=list(spans([i>=start and safe[i] and road[i] and valid[i] and not phone[i]
                             for i in range(n)]))
    cal=next(((a,a+TWO) for a,b in safe_windows if b-a>=TWO), None)
    if cal is None:
        raise ValueError(f'{uid}: no neutral interval')
    clips=[]
    def append(kind,a,b):
        refs=[(x,y) for x,y in off if a<x and y<b and y-x>=TWO
              and road[x-1] and road[y]]
        clips.append(dict(kind=kind,a=a,b=b,ref=refs,unlabelled=valid[a:b].count(False),
                          cut=any((x<=a<y or x<b<=y) and y-x>=TWO for x,y in off),
                          points=[a+(2*i+1)*(b-a)//10 for i in range(5)]))
    off=list(spans(away))
    neutral=[(max(a,cal[1]),b) for a,b in safe_windows if b-max(a,cal[1])>=FIVE]
    for a,b in neutral[:4]:
        append('safe',a,a+FIVE)
    for mode in ('texting','phonecall'):
        for side in ('right','left'):
            name=mode+'_'+side
            intervals=[(a,b) for a,b in spans(masks['driver_actions/'+name]) if a>=cal[1] and b-a>=FIVE]
            for a,b in intervals[:2]:
                append(name,a,b)
    # Cross-check the selected frame labels against the redundant per-frame records.
    ids={k:v['type'] for k,v in j['actions'].items()}
    cid={k for k,v in j['objects'].items() if v['type']=='cellphone'}
    selected={i for r in clips for i in range(r['a'],r['b'])}
    mismatch=0
    for i in selected:
        frame=j['frames'].get(str(i),{})
        types={ids[k] for k in frame.get('actions',{})}
        mismatch+=int(any((label in types)!=bool(mask[i]) for label,mask in masks.items()
                           if label.startswith('gaze_on_road/')) or
                      bool(cid.intersection(frame.get('objects',{})))!=bool(phone[i]))
    if mismatch:
        raise ValueError(f'{uid}: annotation mismatch on {mismatch} frames')
    return dict(uid=uid,group='dev' if uid in DEV else 'check',shift=shift,cal=cal,clips=clips,
                checked=len(selected),n=n),masks


if __name__=='__main__':
    for f in sorted(CACHE.glob('*-s2.json')):
        uid=int(f.name.split('-')[0])
        try:
            q,m=annotation(uid)
            print(uid,q['shift'],q['cal'],len(q['clips']),sum(len(c['ref'])for c in q['clips']),
                  sum(c['unlabelled'] for c in q['clips']),sum(c['cut']for c in q['clips']))
        except Exception as e:
            print(uid,e)

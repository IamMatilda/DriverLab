"""Compare COCO phone detections, without changing the app's chosen model."""
import csv
import json
import time
from pathlib import Path

import av
import numpy as np

from analysis_core import PhoneFilter
from experiment import CONTROL, EXCLUDE, ABSENT, read
from networks import phone_network
from pilot import DATA, table
from vision import create_mesh, hand_context, phones

OUT=Path('runs-v3')
# Negative control, handset held low, handset next to ear, hand occluding face.
WINDOWS={'4132':[(1135,1278,0),(0,329,1)],'4129':[(565,716,1)],'513':[(860,966,0)]}


# New recordings. Skip indices where only a few edge pixels might be visible.
# Tuple = count, positive frame indices, ambiguous indices.
RESERVE={
    '617':(1787,{0,100,1500,1600},{1700}),
    '3180':(1719,set(range(100,1800,100))-{1000,1100},{1000,1100}),
    '3975':(1789,{0,100,200,300,400,500,1400},{600,700,800,1300,1500}),
    '3833':(1676,set(range(0,1700,100)),set()),
    '4262':(1733,set(),set()),
    '4379':(1759,set(),set()),
}


def reserve():
    from vision import create_mesh
    with create_mesh() as mesh:
        for uid,(n,positive,ambiguous) in RESERVE.items():
            path=DATA/'Контроль'/(uid+'.mp4')
            labels={i:int(i in positive) for i in range(0,n,100) if i not in ambiguous}
            wanted={i for j in labels for i in range(max(0,j-10),j+1)}
            rows=[]
            with av.open(str(path)) as video:
                for i,fr in enumerate(video.decode(video=0)):
                    if i not in wanted:continue
                    rgb=fr.to_ndarray(format='rgb24')
                    h,w=rgb.shape[:2]
                    faces=mesh.process(rgb).multi_face_landmarks or []
                    if uid=='4262':
                        faces=[face for face in faces if face.landmark[1].x>.35]
                    box=None
                    if len(faces)==1:
                        points=np.array([[p.x*w,p.y*h] for p in faces[0].landmark])
                        lo,hi=points.min(0),points.max(0)
                        margin=(hi-lo)*[.08,.1]
                        box=(np.clip(np.r_[lo-margin,hi+margin].astype(int)/[w,h,w,h],0,1)).tolist()
                    rows.append(dict(i=i,t=fr.time,scene=True,aspect=w/h,face=box))
            yield uid,path,rows,labels


def fragments():
    for uid,n in CONTROL.items():
        labels={i:int(i not in ABSENT.get(uid,())) for i in range(0,n,100)
                if i not in EXCLUDE.get(uid,())}
        # Preceding history is needed for face memory as well as box matches.
        history={i for j in labels for i in range(max(0,j-15),j+1)}
        yield uid, DATA/'Контроль'/(uid+'.mp4'), [r for r in read(uid) if r['i'] in history], labels
    for uid,_,name,*_ in table('catalog.csv'):
        if uid not in WINDOWS:
            continue
        labels={i:y for a,b,y in WINDOWS[uid] for i in range(a,b)}
        yield uid,next(DATA.rglob(name)),[r for r in read('pilot'+uid) if r['i'] in labels],labels


def compare(sizes='nsm',extra=False):
    models={k:phone_network(k) for k in sizes}
    for model in models.values():
        for _ in range(6):
            phones(model,np.zeros((510,640,3),dtype=np.uint8),(0,0,1,1))
    with create_mesh(hands=True) as hands, (OUT/('reserve.jsonl' if extra else 'phone.jsonl')).open('w') as f:
        for uid,path,measurements,labels in (reserve() if extra else fragments()):
            by_id={r['i']:r for r in measurements}
            filters={k:PhoneFilter() for k in models}
            with av.open(str(path)) as video:
                last=max(by_id)
                for i,frame in enumerate(video.decode(video=0)):
                    if i>last:break
                    if i not in by_id:continue
                    rgb=frame.to_ndarray(format='rgb24')
                    r=by_id[i]
                    assert abs(frame.time-r['t'])<.0001
                    order=sizes[i%len(sizes):]+sizes[:i%len(sizes)]
                    for key in order:
                        start=time.perf_counter()
                        boxes=phones(models[key],rgb,(.35 if uid=='4262' else 0,0,1,1)) if r['scene'] else []
                        ms=(time.perf_counter()-start)*1000
                        hand_context(hands,rgb,boxes)
                        accepted=filters[key].apply(dict(r,phones=boxes))
                        print(json.dumps(dict(uid=uid,i=i,model=key,ms=round(ms,3),
                                              label=labels.get(i),raw=boxes,filtered=accepted)),file=f)
            f.flush()
            print(uid,len(by_id),len(labels),flush=True)


def summarize():
    rows=[json.loads(line) for line in (OUT/'phone.jsonl').read_text().splitlines()]
    rows.extend(json.loads(line) for line in (OUT/'reserve.jsonl').read_text().splitlines())
    with (OUT/'phone.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['group','model','stage','positive','negative','TP','FP','FN','precision','recall','F1','median_ms','p90_ms'])
        for group,ids in [('sample',CONTROL),('pilot',WINDOWS),('reserve',RESERVE)]+[(s,[s]) for s in (*CONTROL,*WINDOWS,*RESERVE)]:
            for model in sorted({r['model'] for r in rows}):
                rr=[r for r in rows if r['model']==model and r['uid'] in ids]
                ms=[r['ms'] for r in rr]
                rr=[r for r in rr if r['label'] is not None]
                if not rr:continue
                for field in ('raw','filtered'):
                    n=sum(r['label'] for r in rr)
                    tp=sum(r['label'] for r in rr if r[field])
                    fp=sum(1-r['label'] for r in rr if r[field])
                    def frac(a,b):return round(a/b,4) if b else ''
                    w.writerow([group,model,field,n,len(rr)-n,tp,fp,n-tp,frac(tp,tp+fp),frac(tp,n),
                                frac(2*tp,n+tp+fp),*np.round(np.percentile(ms,[50,90]),2)])


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    compare()
    compare(extra=True)
    summarize()

"""Extract aligned validation measurements and the 448px L2CS-Net comparison."""
import av
import json
import numpy as np
from pathlib import Path
from time import perf_counter
from experiment import DATA, GAZE, read
from networks import gaze_network,load_models
from vision import Vision,gaze_angles

OUT=Path('runs-v3')
# (source, forward calibration, downward calibration, evaluation, positive intervals)
# Each half-open interval uses original zero-based MP4 frame indices.
CHECKS = [
    ('617', (1330,1400), None, (1420,1542), [(1444,1532)]),
    ('3180', (0,38), (200,266), (966,1095), [(988,1074)]),
    ('3180', (0,38), (200,266), (1330,1540), [(1354,1506)]),
    ('3975', (1140,1190), (200,300), (1380,1515), [(1390,1504)]),
    ('3833', (0,60), None, (100,920), []),
    ('4262', (465,525), None, (550,1150), []),
    ('4379', (290,350), None, (360,1040), []),
]


def extract_checks():
    detector=Vision(load_models())
    try:
        for uid in dict.fromkeys(win[0] for win in CHECKS):
            wanted=set()
            for u,forward,down,(a,b),_ in CHECKS:
                if uid==u:
                    wanted.update(range(*forward))
                    if down:wanted.update(range(*down))
                    wanted.update(range(a,b+1))
            roi=(.35,0,1,1) if uid=='4262' else (0,0,1,1)
            with av.open(str(DATA/'Контроль'/(uid+'.mp4'))) as src,(OUT/(uid+'.jsonl')).open('w') as f:
                for i,fr in enumerate(src.decode(video=0)):
                    if i not in wanted:continue
                    r=detector.measure(fr.to_ndarray(format='rgb24'),roi)
                    print(json.dumps(dict(**r,i=i,t=fr.time)),file=f)
                    if i==max(wanted):break
            print('extracted',uid,len(wanted),flush=True)
    finally:
        detector.close()


def sizes():
    nets={size:gaze_network(size) for size in (224,448)}
    for net in nets.values():
        for _ in range(5):gaze_angles(net,np.zeros((120,120,3),np.uint8))
    for uid,(forward,down,(a,b),_) in GAZE.items():
        wanted=set(range(*forward))|set(range(a,b+1))
        if down:wanted.update(range(*down))
        rows=read(uid)
        with av.open(str(DATA/'Контроль'/(uid+'.mp4'))) as src,(OUT/(uid+'-sizes.jsonl')).open('w') as f:
            for i,fr in enumerate(src.decode(video=0)):
                if i not in wanted:continue
                r=rows[i]
                sizes={}
                if r['face'] and r['gaze']:
                    x,y,u,v=np.rint(np.array(r['face'])*[fr.width,fr.height,fr.width,fr.height]).astype(int)
                    face=fr.to_ndarray(format='rgb24')[y:v,x:u]
                    for k in ((224,448) if i%2 else (448,224)):
                        t=perf_counter()
                        g=gaze_angles(nets[k],face)
                        sizes[k]=[g,round(1000*(perf_counter()-t),3)]
                print(json.dumps(dict(i=i,sizes=sizes)),file=f)
                if i==max(wanted):break
        print('sizes',uid,len(wanted),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    extract_checks()
    sizes()

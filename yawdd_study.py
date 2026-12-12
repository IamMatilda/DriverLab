"""Evaluate the mouth alarm at clip level on YawDD Mirror (Normal, Talking, Yawning)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import csv
import hashlib
import json
from unittest.mock import patch
import av
import cv2
import vision
from analysis_core import Engine
from fatigue_study import fixed_counts
from extended_study import OUT

ROOT = Path('../YawDD')
CACHE = OUT / 'mouth'
LABELS = {'Normal', 'Talking', 'Yawning'}


def groups():
    # One complete triplet per sex and numeric ID, first suffix lexicographically.
    raw = {}
    for p in ROOT.rglob('*.avi'):
        if p.stem.count('-') != 2:
            continue
        key,label = p.stem.rsplit('-',1)
        if label in LABELS:
            raw.setdefault(key,{})[label] = p
    matched = {}
    for key,files in sorted(raw.items()):
        n, suffix = key.split('-')
        if set(files) == LABELS:
            matched.setdefault(n+suffix[0],files)
    return matched


def process(files):
    # Face Mesh, visibility check and EAR/MAR from production. Skip neural nets unrelated to MAR.
    v = MouthView()
    try:
        for path in files:
            dest = CACHE/(path.stem+'.json')
            if dest.exists():
                continue
            rows = []
            target = 0
            with av.open(str(path)) as video:
                for i,fr in enumerate(video.decode(video=0)):
                    if i==0:
                        t0 = fr.time
                    tick = int((fr.time-t0)*10+1e-7)
                    if tick < target:
                        continue
                    target = tick+1
                    m = v.measure(fr.to_ndarray(format='rgb24'))
                    rows.append([i,fr.time,m['mar'],m['ear']])
            record = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          frames=i+1,seconds=fr.time-t0,rows=rows)
            dest.with_suffix('.tmp').write_text(json.dumps(record))
            dest.with_suffix('.tmp').replace(dest)
    finally:
        v.close()


def extract(workers=2):
    CACHE.mkdir(parents=True,exist_ok=True)
    files = sorted(p for group in groups().values() for p in group.values())
    print(len(files),'videos',flush=True)
    cv2.setNumThreads(1)
    # Construct and close each detector in its worker, avoid global path changes in create_mesh.
    with patch.object(vision,'phones',lambda *args: []), patch.object(vision,'gaze_angles',lambda *args: None), \
         ThreadPoolExecutor(workers) as pool:
        list(pool.map(process,[files[i::workers] for i in range(workers)]))


class MouthView(vision.Vision):
    guard=Lock()

    def __init__(self):
        with self.guard:
            self.mesh=vision.create_mesh()
        self.hands=self.gaze=None
        self.detectors={'n':None}

    def close(self):
        self.mesh.close()




def measure(rows, step):
    records=[dict(i=i,t=t,mar=mar,ear=ear,face=None,scene=True,phones=[],gaze=None,head=None)
             for i,t,mar,ear in rows[::step]]
    engine=Engine()
    events=[e for r in records for e in engine.measure(r)['events']]+engine.finish()
    signals=[e['alert'] for e in events if e['kind']=='mouth' and e['alert'] is not None]
    counts=fixed_counts(records)['mouth']
    return dict(samples=len(records),visible=sum(r['mar'] is not None for r in records),
                time_alarm=len(signals),counts_alarm=len(counts),
                first_time=signals[0] if signals else '', first_counts=counts[0] if counts else '')


def evaluate():
    results=[]
    for person,files in groups().items():
        for label,p in files.items():
            raw=json.loads((CACHE/(p.stem+'.json')).read_text())
            if raw['sha256']!=hashlib.sha256(p.read_bytes()).hexdigest():
                raise ValueError(p)
            rows=raw.pop('rows')
            for step in (1,2):
                results.append(dict(person=person,file=p.name,label=label,hz=10//step,
                                    **raw,**measure(rows,step)))
    with (OUT/'yaw.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(len(results)//2,'evaluated')


if __name__ == '__main__':
    extract()
    evaluate()

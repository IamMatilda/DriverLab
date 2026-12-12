"""Reproduce the 23 pilot windows from DriverMVT. Full frame rate, no interpolation."""
import csv, json, hashlib, time
from pathlib import Path
import av
from networks import ROOT,load_models
from vision import Vision

DATA = ROOT.parent/'DriverMVT'
OUT = ROOT/'pilot'
def table(name):
    with (DATA/name).open(encoding='utf-8-sig') as f:
        return list(csv.reader(f,delimiter=';'))[1:]


def extract():
    OUT.mkdir(exist_ok=True)
    windows = table('intervals.csv')
    detector = Vision(load_models())
    try:
        for uid,driver,name,count,*rest in table('catalog.csv'):
            src = next(DATA.rglob(name))
            assert hashlib.sha256(src.read_bytes()).hexdigest()==rest[-1]
            chunks = [(int(r[3]),int(r[4])) for r in windows if r[0]==uid]
            # Continuous context only for split/compound examples and their calibration.
            if uid=='4376': chunks.append((255,445))
            if uid=='492': chunks.append((920,1160))
            wanted = {i for a,b in chunks for i in range(a,b)}
            records = []
            with av.open(str(src)) as video:
                for i,frame in enumerate(video.decode(video=0)):
                    if i not in wanted: continue
                    rgb = frame.to_ndarray(format='rgb24')
                    start = time.perf_counter()
                    r = detector.measure(rgb)
                    ms = (time.perf_counter()-start)*1000
                    records.append(dict(i=i,t=frame.time,ms=round(ms,2),**r))
                    if len(records)==len(wanted): break
            assert len(records)==len(wanted)
            (OUT/(uid+'.json')).write_text(json.dumps(records,separators=(',',':')),encoding='utf8')
            print(uid,len(records),sum(bool(r['face']) for r in records),sum(bool(r['phones']) for r in records),flush=True)
    finally:
        detector.close()


if __name__=='__main__':
    extract()

"""Sample SDDD by original PTS. Use the same rotation convention as the file API."""
import json
import hashlib
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from networks import load_models
from vision import Vision

OUT = Path("runs-v5/sddd")


def videos():
    for group,folder in [('E','Electronic Media'),('N','Normal Driving')]:
        src=sorted((Path('../SDDD')/folder).glob('*.mp4'))
        if len(src)!=12:
            raise ValueError(f'В {folder} нужно 12 исходных видео SDDD.')
        for i,path in enumerate(src,1):
            yield f'{group}{i:02d}',path


def extract(uid,path,detector,review=False,*,native=False):
    target=OUT/'full' if native else OUT
    target.mkdir(exist_ok=True,parents=True)
    dst=target/(uid+'.jsonl')
    meta=dst.with_suffix('.json')
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    if meta.exists() and dst.exists() and json.loads(meta.read_text())['sha256']==sha:
        return
    if review:
        import cv2
        work=Path('.qa')/uid
        work.mkdir(parents=True,exist_ok=True)
    with av.open(str(path)) as v, dst.with_suffix('.tmp').open('w') as f:
        v.streams.video[0].thread_type='AUTO'
        last=-1
        for i,fr in enumerate(v.decode(video=0)):
            if not i:
                zero=fr.time
            t=fr.time-zero
            tick=int(t*10+1e-7)
            if not native and tick==last:
                continue
            assert tick>=last
            last=tick
            rgb=np.ascontiguousarray(np.rot90(fr.to_ndarray(format='rgb24'),fr.rotation//90))
            if review:
                cv2.imwrite(str(work/f'{tick}.jpg'),cv2.resize(rgb[:,:,::-1],(576,324),interpolation=cv2.INTER_AREA))
            r=detector.measure(rgb)
            f.write(json.dumps(dict(**r,i=i,t=t,tick=tick),separators=(',',':'))+'\n')
    dst.with_suffix('.tmp').replace(dst)
    meta.write_text(json.dumps(dict(name=path.name,sha256=sha,seconds=t,frames=i+1)))
    print(uid,path.name,i+1,round(t,1),flush=True)


def run(review=False):
    OUT.mkdir(exist_ok=True,parents=True)
    detector=Vision(load_models())
    try:
        with patch("vision.phones", lambda *args: []):
            for uid,path in videos():
                extract(uid,path,detector,review)
                if uid in json.loads(Path(__file__).with_name('sddd_review.json').read_text(encoding='utf-8-sig')):
                    extract(uid,path,detector,native=True)
    finally:
        detector.close()


if __name__ == '__main__':
    run()

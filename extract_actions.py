"""Extract sequences and five fixed evaluation frames from 3MDAD. RGB1 is reserved for visual review."""
from pathlib import Path
from hashlib import sha256
import json

import cv2
import numpy as np
from vision import Vision
from networks import load_models

OUT = Path('runs-v6/actions')


def sequences():
    for subject in range(1, 11):
        for action in (1, 3, 5, 6, 7):
            root = Path('../3MDAD') / f'S{subject:02}'
            def frames(view):
                return {int(p.stem.split('F')[-1]):p
                        for p in (root / view / f'AC{action}').glob('*.jpg')}
            front, side = frames('RGB2'), frames('RGB1')
            n = len(front)
            assert set(side) == set(front) == set(range(1,n+1))
            offset = 61 if action == 1 else 0
            samples = [1+offset+(2*j+1)*(n-offset)//10 for j in range(5)]
            yield f'S{subject:02}-AC{action}', front, side, samples


def read(path):
    data = path.read_bytes()
    return cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    view = Vision(load_models())
    try:
        for uid, front, side, samples in sequences():
            calibration = list(range(1,62)) if uid.endswith('AC1') else []
            results = []
            for i in sorted(front):
                r = view.measure(cv2.cvtColor(read(front[i]),cv2.COLOR_BGR2RGB),size='s')
                results.append(dict(i=i,setup=i in calibration,**r,
                                    sha256=[sha256(files[i].read_bytes()).hexdigest()
                                            for files in (front,side)]))
            item = dict(uid=uid,frames=len(front),samples=samples,results=results)
            (OUT / (uid+'.json')).write_text(json.dumps(item),encoding='utf-8')
            print(uid, len(front), samples, flush=True)
    finally:
        view.close()


if __name__ == '__main__':
    main()

"""Additional DriverMVT sample. Time is the original PTS, not frame number / FPS."""
import av
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from vision import Vision
from networks import load_models
from pilot import DATA

OUT = Path("runs-v4")
MANIFEST = json.loads(Path(__file__).with_name('study_videos.json').read_text(encoding="utf-8"))
SOURCE = {uid: record[0] for uid,record in MANIFEST.items()}
IDS = list(SOURCE)


def source(uid):
    path = DATA / 'Контроль' / (uid+".mp4")
    if not path.exists():
        path = DATA / SOURCE[uid]
    if hashlib.sha256(path.read_bytes()).hexdigest() != MANIFEST[uid][1]:
        raise ValueError(f'Не совпадает SHA-256 исходного ролика {uid}')
    return path


def extract(uid, src, detector, roi, hz=10):
    dest = OUT / (uid + ".jsonl")
    if dest.exists():
        return
    next_sample = 0
    with av.open(str(src)) as video, dest.with_suffix(".tmp").open("w") as f:
        for i,fr in enumerate(video.decode(video=0)):
            if not i:
                zero = fr.time
            if (fr.time - zero)*hz + 1e-7 < next_sample:
                continue
            next_sample = int((fr.time - zero)*hz + 1e-7) + 1
            r = detector.measure(fr.to_ndarray(format="rgb24"),roi)
            print(json.dumps(dict(**r,i=i,t=fr.time),separators=(',',':')),file=f)
    dest.with_suffix(".tmp").replace(dest)
    print(uid, i+1, round(fr.time-zero,3), flush=True)


def run():
    OUT.mkdir(exist_ok=True)
    view = Vision(load_models())
    print(view.provider,flush=True)
    try:
        # Restrict to A/B and eyes/mouth. No phone estimates in these experiments.
        with patch("vision.phones", lambda *args: []):
            for uid in IDS:
                src = source(uid)
                roi=(.35,0,1,1) if '/Driver 4/' in SOURCE[uid] else (0,0,1,1)
                extract(uid,src,view,roi)
    finally:
        view.close()


if __name__ == "__main__":
    run()

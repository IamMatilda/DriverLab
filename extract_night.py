"""Join the original NITYMED videos to the sparse FL3D frame labels by video stem and frame."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import av
from networks import load_models
from vision import Vision, gaze_angles

OUT = Path('runs-v6/night')
VIDEOS = Path('../nitymed.zip')
LABELS = Path('../frame-level-driver-drowsiness-detection-fl3d.zip')


def process_group(group):
    index, workers = group
    view = Vision(load_models())
    try:
        with ZipFile(VIDEOS) as video, ZipFile(LABELS) as labels:
            files = {Path(p).stem:p for p in video.namelist() if p.endswith('.mp4')}
            manifests = sorted(p for p in labels.namelist() if p.endswith('/annotations_final.json'))
            assert len(manifests) == 44
            for key in manifests[index::workers]:
                uid = Path(key).parent.name
                path = OUT / (uid+'.json')
                raw = video.read(files[uid])
                annotation = labels.read(key)
                digest = [sha256(data).hexdigest() for data in (raw, annotation)]
                if path.exists() and json.loads(path.read_bytes())['sha256'] == digest:
                    continue
                truth = {int(k[5:-4]):v['driver_state'] for k,v in json.loads(annotation).items()}
                frames = []
                with av.open(BytesIO(raw)) as media, patch('vision.phones', lambda *args: []):
                    track = media.streams.video[0]
                    track.thread_count = 2
                    assert track.average_rate == 25
                    # Gaze is needed for the initial calibration only. Eye and mouth
                    # thresholds depend on landmarks and do not use object detections.
                    with patch('vision.gaze_angles', lambda model, crop:
                               gaze_angles(model,crop) if len(frames)<=50 else None):
                        for i, frame in enumerate(media.decode(video=0)):
                            if not i:
                                origin = frame.time
                            t = frame.time-origin
                            assert abs(t-i/25)<.00001
                            r = view.measure(frame.to_ndarray(format='rgb24'))
                            frames.append([r['ear'],r['mar'],r['head'],r['gaze'],truth.get(i)])
                    assert len(frames)==track.frames and max(truth)<len(frames)
                record = dict(uid=uid,video=files[uid],annotation=key,sha256=digest,frames=frames)
                tmp = path.with_suffix('.tmp')
                tmp.write_text(json.dumps(record,separators=(',',':')),encoding='utf-8')
                tmp.replace(path)
                print(uid,len(frames),len(truth),flush=True)
    finally:
        view.close()


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(process_group,[(i,3) for i in range(3)]))

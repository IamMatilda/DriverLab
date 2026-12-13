"""Replay FL3D-aligned videos at 25 Hz, without storing images of drivers."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import av
from eye_vision import EyeVision

OUT = Path('runs-v7/measurements')


def extract(paths):
    vision = EyeVision()
    version = hashlib.sha256(Path('eye_vision.py').read_bytes()).hexdigest()
    try:
        with ZipFile('../nitymed.zip') as files:
            for path in paths:
                rec = json.loads(path.read_bytes())
                dst = OUT / path.name
                if dst.exists():
                    cache = json.loads(dst.read_bytes())
                    if cache['src'] == rec['sha256'] and cache['version'] == version:
                        continue
                data = files.read(rec['video'])
                assert hashlib.sha256(data).hexdigest() == rec['sha256'][0]
                rows = []
                with av.open(io.BytesIO(data)) as video:
                    video.streams.video[0].thread_count = 2
                    for i, frame in enumerate(video.decode(video=0)):
                        if i == 0:
                            start = frame.time
                        assert abs(frame.time-start-i/25) < .00001
                        item = vision.measure(frame.to_ndarray(format='rgb24'))
                        rows.append([item['lid_ear'],item['p_closed']])
                assert len(rows) == len(rec['frames'])
                tmp = dst.with_suffix('.tmp')
                tmp.write_text(json.dumps(dict(src=rec['sha256'], version=version, rows=rows),
                                          separators=(',',':'),allow_nan=False))
                tmp.replace(dst)
                print(path.stem,len(rows),flush=True)
    finally:
        vision.close()


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    paths = sorted(Path('runs-v6/night').glob('*.json'),key=lambda p:-p.stat().st_size)
    if len(paths) != 44:
        raise SystemExit('Сначала запустите extract_night.py для всех 44 пар.')
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(extract,[paths[k::4] for k in range(4)]))

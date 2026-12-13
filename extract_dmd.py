"""Run DriverLab on a fixed DMD Distraction sample. Never persist RGB frames."""
from hashlib import sha256
import json
import time
import av
from unittest.mock import patch

from dmd_index import DEV, OUT, CACHE, SOURCE, archive_id
from dmd_plan import annotation, STRIDE, FPS
from networks import gaze_network,phone_network
from vision import Vision,phones
from eye_vision import EyeVision


def frames(path,indices):
    with av.open(str(path)) as video:
        stream=video.streams.video[0]
        stream.thread_count=3
        assert abs(float(stream.average_rate)-FPS)<1.e-6
        assert (stream.width,stream.height)==(1280,720)
        assert min(indices)>=0 and max(indices)<stream.frames
        pending=set(indices)
        # Initialise the codec before seeking. Decode sequentially inside groups,
        # and seek only across gaps of more than 12 frames.
        next(video.decode(stream))
        ordered=sorted(indices)
        groups=[]
        for i in ordered:
            if not groups or i-groups[-1][-1]>12:
                groups.append([])
            groups[-1].append(i)
        for group in groups:
            start=group[0]
            video.seek(int(start/stream.average_rate/stream.time_base),stream=stream)
            for frame in video.decode(stream):
                offset=(frame.pts-(stream.start_time or 0))*stream.time_base
                i=round(offset*stream.average_rate)
                if i>group[-1]:
                    break
                if i in pending:
                    if frame.is_corrupt or abs(float(offset)-i/FPS)>.0001:
                        raise ValueError(f'corrupt or irregular frame {path.name}, {i}')
                    yield i,frame.to_ndarray(format='rgb24')
                    pending.remove(i)
                if i==group[-1]:
                    break
        if pending:
            raise ValueError(f'missing frames {len(pending)}')


def collect(uid,vision,eye,detector):
    q,masks=annotation(uid)
    points={i for c in q['clips'] for i in c['points']}
    gaze=set(range(*q['cal'],STRIDE))
    for c in q['clips']:
        if not c['kind'].startswith('phonecall'):
            gaze.update(range(c['a'],c['b'],STRIDE))
    q['phone']={i:dict(labeled=int(masks['cellphone'][i])) for i in points}
    q['observations']={}
    q['checksums']={}
    for kind in ('face','body'):
        shift=q['shift'][kind]
        wanted=(points|gaze) if kind=='face' else points
        video=CACHE/f'{uid}-s2-{kind}.mp4'
        digest=sha256()
        with video.open('rb') as f:
            for block in iter(lambda:f.read(1<<20),b''):
                digest.update(block)
        q['checksums'][kind]=digest.hexdigest()
        for i,rgb in frames(video,{t-shift for t in wanted}):
            t=i+shift
            if t in points:
                boxes=phones(detector,rgb,(0,0,1,1),None)
                q['phone'][t][kind]=max((p['score'] for p in boxes),default=0)
            if kind=='face' and t in gaze:
                raw=vision.measure(rgb)
                one={k:raw[k] for k in ('head','gaze','ear')}
                one.update(eye.measure(rgb))
                q['observations'][t]=one
    assert len(q['observations'])==len(gaze)
    return q


def main():
    base=OUT/'samples'
    base.mkdir(exist_ok=True,parents=True)
    detector=phone_network('s')
    vision=Vision((gaze_network(),detector))
    eye=EyeVision()
    print(vision.provider,flush=True)
    ids={archive_id(f) for f in SOURCE.glob('dmd-dataset-distraction-*.tar.gz')}
    started=time.monotonic()
    try:
        with patch('vision.phones',lambda *args: []):
            for uid in sorted(ids,key=lambda u:(u not in DEV,u)):
                dest=base/f'{uid}.json'
                if dest.exists():
                    continue
                for _ in range(120):
                    if all((CACHE/f'{uid}-s2{k}').exists() for k in ['.json','-face.mp4','-body.mp4']):
                        break
                    time.sleep(3)
                else:
                    raise ValueError(f'missing data {uid}')
                q=collect(uid,vision,eye,detector)
                tmp=dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(q,separators=(',',':'),allow_nan=False))
                tmp.replace(dest)
                print(uid,len(q['observations']),len(q['phone']),round(time.monotonic()-started,2),flush=True)
    finally:
        eye.close()
        vision.close()


if __name__=='__main__':
    main()

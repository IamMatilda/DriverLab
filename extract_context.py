"""Recover missing post-calibration gaze in every window that could change an EAR decision."""
from hashlib import sha256
import io
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from analysis_core import fit_reference
from eye_state import EyeDecision
from eye_study import recordings


def inputs(record):
    uid = record['uid']
    orig = json.loads(Path('runs-v6/night',uid+'.json').read_bytes())
    new = json.loads(Path('runs-v7/measurements',uid+'.json').read_bytes())
    assert new['src']==orig['sha256'] and len(new['rows'])==len(orig['frames'])==int(record['frames'])
    data = [dict(t=i/25,ear=x[0],head=x[2],gaze=x[3],lid_ear=v[0],p_closed=v[1])
            for i,(x,v) in enumerate(zip(orig['frames'],new['rows']))]
    try:
        ref = fit_reference(data[:51])
    except ValueError:
        ref = None
    return orig,data,ref


def useful(data, ref):
    # Context only vetoes raw EAR closures. At 25 Hz a .25 s vote spans
    # the current and at most six previous frames. No test labels needed.
    if not ref:
        return set()
    decision = EyeDecision()
    needed = set()
    for i,r in enumerate(data):
        v = decision.update(r,warming=i<51)
        if v and v['ear'] is True and r['head'] and None not in r['ear']:
            needed.update(range(max(51,i-6),i+1))
    return {i for i in needed if data[i]['head'] and None not in data[i]['ear']}


def cache_path(uid):
    return Path('runs-v9/angles',uid+'.json')


def load(record):
    orig,data,ref = inputs(record)
    angles = json.loads(cache_path(record['uid']).read_bytes())
    if angles['src'] != orig['sha256'] or set(map(int,angles['gaze'])) != useful(data,ref):
        raise ValueError('Rebuild night angles for '+record['uid'])
    for i,v in angles['gaze'].items():
        assert len(v)==2
        data[int(i)]['gaze'] = v
    return data,ref


def main():
    import av
    from networks import load_models
    from vision import Vision
    view = Vision(load_models())
    print(view.provider,flush=True)
    try:
        with ZipFile('../nitymed.zip') as z, patch('vision.phones',lambda *args: []):
            for record in recordings():
                uid = record['uid']
                orig,data,ref = inputs(record)
                dest = cache_path(uid)
                dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():
                    load(record)
                    continue
                wanted = useful(data,ref)
                gaze = {}
                if wanted:
                    raw = z.read(orig['video'])
                    assert sha256(raw).hexdigest()==orig['sha256'][0]
                    with av.open(io.BytesIO(raw)) as video:
                        video.streams.video[0].thread_count = 2
                        for i,frame in enumerate(video.decode(video=0)):
                            if i==0:
                                start = frame.time
                            if i not in wanted:
                                continue
                            assert abs(frame.time-start-i/25)<1e-5
                            row = view.measure(frame.to_ndarray(format='rgb24'))
                            assert row['ear']==data[i]['ear'] and row['head']==data[i]['head'], (uid,i)
                            assert row['gaze']
                            gaze[i] = row['gaze']
                assert set(gaze)==wanted
                dest.write_text(json.dumps(dict(src=orig['sha256'],gaze=gaze)),encoding='utf8')
                print(uid,len(gaze),flush=True)
    finally:
        view.close()


if __name__=='__main__':
    main()

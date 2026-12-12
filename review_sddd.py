"""Private, offline review of four SDDD segments with original frame numbers."""
import csv
import json
import random
import sys
from pathlib import Path

import av
import numpy as np
from evaluation import score
from extract_sddd import videos
from guard_study import OUT, PROTOCOL, write
from review_windows import TIMEBASE
from review_score import labels

ROOT = Path('../SDDD/Повторная разметка')


def windows():
    for uid,plan in json.loads(PROTOCOL.read_text(encoding="utf-8-sig")).items():
        rows = [json.loads(s) for s in (OUT/'sddd/full'/(uid+'.jsonl')).read_text().splitlines()]
        a,b = [next(r['i'] for r in rows if r['tick']==t) for t in plan['window']]
        yield uid, a, b, {r['i']:r['t'] for r in rows if a<=r['i']<=b}


def clip(src, path, a, b, pts):
    tmp = path.with_suffix('.tmp.mp4')
    with av.open(str(src)) as video, av.open(str(tmp),'w') as dest:
        video.streams.video[0].thread_type='AUTO'
        vid=dest.add_stream('libx264', rate=30)
        vid.width,vid.height=1280,720
        vid.pix_fmt='yuv420p'
        vid.options={'preset':'veryfast','crf':'16','threads':'4','g':'15'}
        vid.codec_context.time_base=TIMEBASE
        for i,fr in enumerate(video.decode(video=0)):
            if i>=b:
                break
            if i<a:
                continue
            rgb=np.rot90(fr.to_ndarray(format='rgb24'),fr.rotation//90)
            out=av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb),format='rgb24')
            out.pts=round(pts[i-a]/TIMEBASE)
            out.time_base=TIMEBASE
            for packet in vid.encode(out):
                dest.mux(packet)
        for packet in vid.encode():
            dest.mux(packet)
    with av.open(str(tmp)) as encoded:
        shown=[fr.time for fr in encoded.decode(video=0)]
    assert len(shown)==b-a and max(abs(x-y) for x,y in zip(shown,pts))<.001
    tmp.replace(path)


def prepare():
    ROOT.mkdir(exist_ok=True,parents=True)
    order=list(windows())
    random.Random(20261212).shuffle(order)
    sources=dict(videos())
    clips=[]
    for j,(uid,a,b,times) in enumerate(order,1):
        pts=[round(times[i]-times[a],6) for i in range(a,b+1)]
        path=ROOT/f'{j:02}.mp4'
        clip(sources[uid],path,a,b,pts)
        clips.append(dict(id=j,uid=uid,first=a,stop=b,file=path.name,pts=pts))
        print(j,b-a,flush=True)
    html=Path('review_template.html').read_text(encoding='utf-8-sig')
    html=html.replace('/*CLIPS*/[]',json.dumps(clips)).replace('driverlab-review','sddd-review')
    html=html.replace('Повторная разметка взгляда','Проверка направления взгляда · SDDD')
    (ROOT/'Разметка.html').write_text(html,encoding='utf-8')


def compare(path):
    entries=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    mapping={(v['uid'],v['first'],v['stop']):v for v in entries}
    spans={(uid,a,b):times for uid,a,b,times in windows()}
    if len(entries)!=len(spans) or mapping.keys()!=spans.keys():
        raise ValueError('Ожидается экспорт по четырём участкам SDDD без повторов.')
    with (OUT/'paired.csv').open(encoding='utf-8-sig') as f:
        predictions=[r for r in csv.DictReader(f) if r['group']=='SDDD-review']
    output=[]
    for key,entry in mapping.items():
        truth=labels(entry,spans[key])
        if truth is None:
            continue
        for row in predictions:
            if row['uid'] != key[0]:
                continue
            m=score(truth,json.loads(row['detections']),float(row['seconds']))
            output.append(dict(uid=key[0],hz=row['hz'],version=row['version'],
                               reference=json.dumps(truth),tp=m['tp'],fp=m['fp'],fn=m['fn']))
    if not output:
        raise ValueError('Нет завершённых участков. Прежние файлы сохранены.')
    write('reviewed_sddd.csv',output)
    print(len(output)//4,'из 4 проверенных участков')


if __name__=='__main__':
    compare(sys.argv[1]) if len(sys.argv)>1 else prepare()

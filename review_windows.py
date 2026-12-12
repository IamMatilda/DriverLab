"""Generate a private, offline review set, with no machine labels in the viewer."""
import av
import json
import random
from fractions import Fraction
from pathlib import Path
from extended_gaze import windows, source, read, OUT

ROOT = Path('../DriverMVT/Повторная разметка')
TIMEBASE = Fraction(1,90000)


def transcode(uid, a, b, path):
    with av.open(str(source(uid))) as video, av.open(str(path.with_suffix('.tmp.mp4')), 'w') as dest:
        inp=video.streams.video[0]
        inp.thread_type='AUTO'
        stream=dest.add_stream('libx264',rate=inp.average_rate)
        stream.width,stream.height=inp.width,inp.height
        stream.pix_fmt='yuv420p'
        stream.options={'preset':'veryfast','crf':'17','threads':'4','g':'25'}
        stream.codec_context.time_base=TIMEBASE
        for i,fr in enumerate(video.decode(video=0)):
            if i>=b:
                break
            if i<a:
                continue
            if i==a:
                start=fr.time
            pts=round((fr.time-start)/TIMEBASE)
            fr.pts=pts
            fr.time_base=TIMEBASE
            for packet in stream.encode(fr):
                dest.mux(packet)
        for packet in stream.encode():
            dest.mux(packet)
    path.with_suffix('.tmp.mp4').replace(path)


def prepare():
    ROOT.mkdir(exist_ok=True,parents=True)
    order=list(windows())
    random.Random(20261212).shuffle(order)
    clips=[]
    for number,(uid,(_, (a,b),_)) in enumerate(order,1):
        times=[r['t'] for r in read(uid,'native') if a<=r['i']<=b]
        assert len(times)==b-a+1
        pts=[round(t-times[0],6) for t in times]
        path=ROOT/f'{number:02d}.mp4'
        if not path.exists():
            transcode(uid,a,b,path)
        with av.open(str(path)) as clip:
            shown=[fr.time for fr in clip.decode(video=0)]
        assert len(shown)==len(pts)-1 and max(abs(x-y) for x,y in zip(shown,pts))<.001
        clips.append(dict(id=number,uid=uid,first=a,stop=b,file=path.name,pts=pts))
        print(number,len(shown),flush=True)
    template=Path('review_template.html').read_text(encoding='utf-8-sig')
    (ROOT/'Разметка.html').write_text(template.replace('/*CLIPS*/[]',json.dumps(clips)),encoding='utf-8')


if __name__=='__main__':
    prepare()

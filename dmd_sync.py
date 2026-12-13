"""Validate the sign and size of the frame offsets against two DMD mosaics."""
import json
import av
import cv2
from dmd_index import CACHE, OUT


def read(video, start, stop):
    track=video.streams.video[0]
    video.seek(int(start / track.average_rate / track.time_base),stream=track)
    frames={}
    for frame in video.decode(track):
        i=round((frame.pts-(track.start_time or 0))*track.time_base*track.average_rate)
        if i>=stop:
            break
        if i>=start:
            frames[i]=frame.to_ndarray(format='gray')
    return frames


def alignment(uid):
    data=json.loads((CACHE/f'{uid}-s2.json').read_bytes())['openlabel']
    rows=[]
    with av.open(str(CACHE/f'{uid}-s2-mosaic.avi')) as mosaic:
        next(mosaic.decode(video=0))
        for kind,x in [('face',0),('body',640)]:
            shift=data['streams'][kind+'_camera']['stream_properties']['sync']['frame_shift']
            with av.open(str(CACHE/f'{uid}-s2-{kind}.mp4')) as source:
                # Initialise the decoder before the first keyframe seek.
                next(source.decode(video=0))
                for t in [1700,3370,4140,6750,8200,9900]:
                    ref=read(mosaic,t,t+1)[t][360:720,x:x+640]
                    candidates=read(source,t-shift-4,t+shift+5)
                    errors={}
                    for i,f in candidates.items():
                        small=cv2.resize(f,(640,360),interpolation=cv2.INTER_AREA)
                        errors[i-t]=round(cv2.absdiff(ref,small).mean(),5)
                    rows.append(dict(uid=uid,stream=kind,t=t,shift=shift,
                                     best=min(errors,key=errors.get),d=errors))
    return rows


if __name__=='__main__':
    report=alignment(1)+alignment(6)
    OUT.mkdir(exist_ok=True)
    (OUT/'sync.json').write_text(json.dumps(report))
    for r in report:
        print(r['uid'],r['stream'],r['t'],r['shift'],r['best'],r['d'][-r['shift']],r['d'][r['shift']])

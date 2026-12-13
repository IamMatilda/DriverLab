"""One local inference worker. No camera access on startup. No persistent uploads."""
import asyncio
import base64
import json
import math
import tempfile
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
import av
import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from analysis_core import (Engine, fit, fit_reference, check_reference, distinct_pose, lower_aperture,
                           features, FewStableFrames, MIN_CALIBRATION_FRAMES)
from networks import ROOT,load_models,PHONE_MODELS
from vision import Vision
from pilot import OUT,DATA,table

lock=threading.Lock()
DEMOS={'4376':[(278,287),(287,339)],'492':[(920,980)],'4132':[]}


@asynccontextmanager
async def lifespan(app):
    app.state.detector=Vision(load_models())
    app.state.eye_vision=None
    yield
    if app.state.eye_vision is not None:
        app.state.eye_vision.close()
    app.state.detector.close()


app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1','localhost'])
app.mount('/ui',StaticFiles(directory=str(ROOT/'ui')),name='ui')


def allowed(req):
    origin=req.headers.get('origin')
    return not origin or origin=='http://'+req.headers.get('host','')


@app.middleware('http')
async def guard(req,call_next):
    if not allowed(req) or req.headers.get('sec-fetch-site')=='cross-site':
        return JSONResponse({'detail':'Только локальные запросы'},403)
    res=await call_next(req)
    res.headers['Cache-Control']='no-store'
    res.headers['X-Content-Type-Options']='nosniff'
    res.headers['Content-Security-Policy']="default-src 'self'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self' ws://127.0.0.1:8767 ws://localhost:8767; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    return res


@app.get('/')
def index():
    return FileResponse(ROOT/'ui/index.html')


def encode(r):
    return json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'


def crop_config(raw):
    if not raw: return (0.,0.,1.,1.)
    a,b,c,d=map(float,raw.split(','))
    if not (0<=a<c<=1 and 0<=b<d<=1 and c-a>=.03 and d-b>=.03):
        raise ValueError('Проверьте границы области в кадре.')
    return a,b,c,d


@app.get('/detectors')
def detectors():
    installed=[k for k,name in PHONE_MODELS.items() if (ROOT/'models'/name).is_file()]
    default='s' if 's' in installed and app.state.detector.provider=='DirectML' else 'n'
    return dict(models=installed,default=default,eyes=(ROOT/'models/open_closed_eye.onnx').is_file(),
                context=True)


def observe(rgb,i,t,roi,holder,model='n',eye_mode='legacy'):
    with lock:
        network=app.state.detector.detector(model)
        active=app.state.detector.provider
        if active=='DirectML' and 'DmlExecutionProvider' not in network.get_providers():
            active='DirectML + CPU'
        started=time.perf_counter()
        row=app.state.detector.measure(rgb,roi,holder,model)
        if eye_mode!='legacy':
            if app.state.eye_vision is None:
                from eye_vision import EyeVision
                try:
                    app.state.eye_vision=EyeVision()
                except (OSError,ValueError) as exc:
                    raise ValueError('Для оценки глаз запустите setup.cmd или выберите исходный EAR.') from exc
            row.update(app.state.eye_vision.measure(rgb,roi))
        return dict(i=i,t=t,provider=active,model=model,ms=round(1000*(time.perf_counter()-started),2),**row)


def preview(rgb):
    if rgb.shape[1]>800:
        rgb=cv2.resize(rgb,(800,round(rgb.shape[0]*800/rgb.shape[1])))
    data=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,86])[1]
    return base64.b64encode(data).decode()


def calibration(rows, intervals):
    return {k:fit([r for r in rows if a<=r['i']<b]) for k,(a,b) in zip(['forward','down'],intervals)}


def demo(uid,limit,bridge,confidence,enhanced=True):
    rows=json.loads((OUT/(uid+'.json')).read_text())
    if uid=='4132':rows=[r for r in rows if r['i']>=1135]
    refs=calibration(rows,DEMOS[uid])
    engine=Engine(refs,limit,bridge,enhanced)
    frames={r['i']:r for r in rows}
    name=next(r[2] for r in table('catalog.csv') if r[0]==uid)
    with av.open(str(next(DATA.rglob(name)))) as video:
        yield encode(dict(meta=dict(name=name,frames=len(rows),refs=refs)))
        for i,frame in enumerate(video.decode(video=0)):
            if i not in frames: continue
            r=frames[i]
            r['phones']=[p for p in r['phones'] if p['score']>=confidence]
            if abs(frame.time-r['t'])>.00001: raise ValueError('Время не совпало с журналом.')
            rgb=frame.to_ndarray(format='rgb24')
            # Exclude the telemetry strip from the demonstration only.
            rgb[478:]=[30,30,32]
            yield encode(dict(**r,**engine.measure(r),provider='Демо',model='n',jpg=preview(rgb)))
            if i==rows[-1]['i']:break
    yield encode(dict(done=True,events=engine.finish()))


def protect(iterator):
    try:
        yield from iterator
    except Exception as exc:
        yield encode(dict(error=str(exc) if isinstance(exc,ValueError) and not isinstance(exc,av.error.FFmpegError)
                          else 'Ошибка декодирования или обработки. Проверьте файл и журнал сервера.'))
        import traceback
        traceback.print_exc()


@app.get('/examples')
def available_examples():
    """Only advertise demos with both measured signals and a local recording."""
    if not (DATA/'catalog.csv').is_file():
        return []
    videos = {p.name for p in DATA.rglob('*.mp4')}
    return [uid for uid, _, name, *_ in table('catalog.csv')
            if uid in DEMOS and name in videos and (OUT/(uid+'.json')).is_file()]


@app.get('/demo/{uid}')
def example(uid:str,limit:float=Query(2,ge=.2,le=10),bridge:float=Query(0,ge=0,le=1),confidence:float=Query(.25,ge=.25,le=1),enhanced:bool=True):
    if uid not in available_examples(): raise HTTPException(404,'Запись для примера не найдена.')
    return StreamingResponse(protect(demo(uid,limit,bridge,confidence,enhanced)),media_type='application/x-ndjson')


POSES=('forward','down','left','right','panel','mirror')


def check_pose(name, ref, existing):
    if any(not distinct_pose(other, ref) for other in existing.values()):
        raise ValueError('Направления почти совпадают. Переведите взгляд по подсказке.')
    if name == 'down':
        forward = existing['forward']['m']
        lids = [a/b for a,b in zip(ref['m'][4:],forward[4:])]
        if min(lids)<.45 or max(lids)<.60:
            raise ValueError('Не закрывайте глаза при взгляде вниз.')
        # With an oblique camera the vertical component can be small.
        # Apply the same aperture and vertical cues as the two-pose classifier.
        angle = ref['m'][3]-forward[3]
        lower = lower_aperture(lids) and angle >= max(4, ref['s'][3], existing['forward']['s'][3])
        if ref['m'][1]-forward[1] < 4 and angle < 6 and not lower:
            raise ValueError('Не видно движения вниз. Опустите взгляд чуть ниже.')


def validated_profile(refs):
    error='Профиль повреждён. Пройдите калибровку заново.'
    if not isinstance(refs,dict) or len(refs) not in (1,2,6) or set(refs)!=set(POSES[:len(refs)]):
        raise ValueError(error)
    clean={}
    for name in POSES[:len(refs)]:
        rec=refs[name]
        if not isinstance(rec,dict):raise ValueError(error)
        m,s,n=rec.get('m'),rec.get('s'),rec.get('n')
        if (not isinstance(m,list) or len(m)!=6 or not isinstance(s,list) or len(s)!=4
                or type(n) is not int or not MIN_CALIBRATION_FRAMES<=n<=120
                or any(type(v) not in (float,int) or not -360<=v<=360 for v in m+s)
                or min(s)<1 or min(m[4:])<=0 or max(m[4:])>2):
            raise ValueError(error)
        ref=dict(m=m,s=s,n=n)
        check_reference(ref,forward=name=='forward')
        check_pose(name,ref,clean)
        clean[name]=ref
    return clean


class Stream:
    def __init__(self, limit, bridge, down=False, *, live=False, extended=False, enhanced=True, profile=None, eye_mode='legacy'):
        self.engine = Engine({}, limit, bridge, enhanced,eye_mode=eye_mode)
        self.sequence = list(POSES) if extended and live else (['forward','down'] if down else ['forward'])
        self.settle_until = 0.
        self.stage = 'forward'
        self.retry = ''
        self.note = ''
        if live and profile is not None:
            try:
                self.engine.ref=validated_profile(profile)
            except ValueError:
                self.retry='Профиль не подходит. Калибруем заново.'
            else:
                self.sequence=[]
                self.stage=None
        self.live = live
        self.started = None
        self.buffer = deque(maxlen=120 if live else None)


    def process(self, r):
        if not self.stage:
            result = dict(**r, **self.engine.measure(r))
            if self.note:
                result['calibration_note'] = self.note
            return result

        state = self.stage
        if self.engine.eye_decision and state=='forward':
            self.engine.eye_decision.update(r,warming=True)
        usable = features(r) is not None
        # A camera may produce fewer than five samples in two seconds.
        # Keep collecting valid observations without extending file windows.
        if self.live and self.buffer and r['t'] - self.buffer[-1]['t'] > 5:
            self.buffer.clear()
        if (usable and r['t']>=self.settle_until) or not self.live:
            if not self.buffer:
                self.started = r['t']
            self.buffer.append(r)
        duration = self.buffer[-1]['t'] - self.started if self.buffer else 0
        count = len(self.buffer)
        keep = False
        if duration >= 2 and (not self.live or (usable and count >= MIN_CALIBRATION_FRAMES)):
            try:
                ref = fit_reference(self.buffer, forward=state=='forward')
                check_pose(state,ref,self.engine.ref)
            except ValueError as exc:
                if self.live:
                    # Stay on this pose only. Never disconnect the camera on a bad attempt.
                    self.retry = str(exc)
                    keep = isinstance(exc, FewStableFrames) and count < 2 * MIN_CALIBRATION_FRAMES
                    if not keep:
                        count, duration = 0, 0.
                elif state=='down':
                    self.note = 'Вторую позу определить не удалось. Использована калибровка только вперёд. '+str(exc)
                    self.stage = None
                elif self.engine.eye_decision:
                    self.note = 'Взгляд не откалиброван. Анализ век продолжается отдельно. '+str(exc)
                    self.stage = None
                else:
                    raise ValueError('Проверьте первые две секунды записи. '+str(exc)) from exc
            else:
                self.engine.ref[state] = ref
                self.sequence.pop(0)
                self.stage = self.sequence[0] if self.sequence else None
                self.retry = ''
                count = ref['n']
            if not keep:
                self.buffer.clear()
                if self.live:
                    self.settle_until = r['t'] + .55

        result = dict(**r, confirmed=[], cal=state, refs=self.engine.ref.copy(), events=[], active={})
        if self.note:
            result['calibration_note'] = self.note
        if self.live:
            result['progress'] = dict(count=count, required=MIN_CALIBRATION_FRAMES,
                                      seconds=duration, usable=usable, stage=self.stage, retry=self.retry)
        return result


def analyze_file(tmp,limit,bridge,roi,holder,down,confidence=.25,enhanced=True,model='n',eye_mode='legacy'):
    with tmp, av.open(tmp,mode='r',options={'protocol_whitelist':'pipe','format_whitelist':'mov,matroska,webm,avi'}) as video:
        stream=Stream(limit,bridge,down,enhanced=enhanced,eye_mode=eye_mode)
        if not video.streams.video: raise ValueError('В файле нет видеодорожки.')
        track=video.streams.video[0]
        if max(track.width,track.height)>4096:raise ValueError('Разрешение выше 4096 пикселей.')
        yield encode(dict(meta=dict(frames=track.frames)))
        origin=None
        last=-1
        for i,frame in enumerate(video.decode(video=0)):
            if frame.pts is None: raise ValueError('Отсутствует временная метка.')
            if origin is None:origin=frame.time
            t=frame.time-origin
            if t<=last: raise ValueError('Время кадров должно возрастать.')
            last=t
            rgb=frame.to_ndarray(format='rgb24')
            rotation=frame.rotation%360
            if rotation:rgb=np.ascontiguousarray(np.rot90(rgb,rotation//90))
            obs=observe(rgb,i,t,roi,holder,model,eye_mode)
            obs['phones']=[p for p in obs['phones'] if p['score']>=confidence]
            r=stream.process(obs)
            if i%10==0:r['jpg']=preview(rgb)
            yield encode(r)
        if stream.stage:raise ValueError('Слишком короткий ролик для выбранной калибровки.')
        yield encode(dict(done=True,events=stream.engine.finish()))


@app.post('/file')
async def upload(request:Request,limit:float=Query(2,ge=.2,le=10),bridge:float=Query(0,ge=0,le=1),confidence:float=Query(.25,ge=.25,le=1),
                 roi:str='',holder:str='',down:bool=False,enhanced:bool=True,model:str='n',eye_mode:str='legacy'):
    if request.headers.get('content-type')!='application/octet-stream':raise HTTPException(415)
    tmp=tempfile.SpooledTemporaryFile(max_size=12*1024**2)
    try:
        async for part in request.stream():
            if tmp.tell()+len(part)>1024**3: raise HTTPException(413,'Выберите файл меньше 1 ГБ.')
            tmp.write(part)
        tmp.seek(0)
        iterator=analyze_file(tmp,limit,bridge,crop_config(roi),crop_config(holder) if holder else None,down,confidence,enhanced,model,eye_mode)
        return StreamingResponse(protect(iterator),media_type='application/x-ndjson')
    except BaseException:
        tmp.close()
        raise


@app.websocket('/camera')
async def camera(ws:WebSocket):
    if not allowed(ws) or not ws.headers.get('origin'):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        opts=await asyncio.wait_for(ws.receive_json(),30)
        limit,bridge=float(opts['limit']),float(opts['bridge'])
        if not .2<=limit<=10 or not 0<=bridge<=1:raise ValueError('Некорректный порог')
        confidence=float(opts['confidence'])
        if not .25<=confidence<=1:raise ValueError('Некорректная уверенность')
        roi=crop_config(opts['roi'])
        holder=crop_config(opts['holder']) if opts['holder'] else None
        eye_mode=opts.get('eye_mode','legacy')
        stream=Stream(limit,bridge,opts['down'],live=True,extended=bool(opts.get('extended')),enhanced=bool(opts.get('enhanced',True)),profile=opts.get('profile'),eye_mode=eye_mode)
        i=0
        ts=-1
        while True:
            buf=await asyncio.wait_for(ws.receive_bytes(),30)
            if not buf:
                await ws.send_json(dict(done=True,events=stream.engine.finish()))
                break
            t=float(np.frombuffer(buf[:8],dtype='<f8')[0])
            if not math.isfinite(t) or t<=ts:raise ValueError('Ошибка времени камеры')
            ts=t
            bgr=cv2.imdecode(np.frombuffer(buf[8:],np.uint8),cv2.IMREAD_COLOR)
            if bgr is None: raise ValueError('Нет кадра камеры')
            row=await asyncio.to_thread(observe,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),i,t,roi,holder,opts.get('model','n'),eye_mode)
            row['phones']=[p for p in row['phones'] if p['score']>=confidence]
            await ws.send_json(stream.process(row))
            i+=1
    except WebSocketDisconnect:
        return
    except (ValueError, KeyError, asyncio.TimeoutError) as exc:
        await ws.send_json({'error':str(exc) or 'Камера перестала отвечать.'})
    finally:
        if ws.client_state.name=='CONNECTED':await ws.close()


if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8767,ws_max_size=3000000,access_log=False)

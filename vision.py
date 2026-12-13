"""One observation per decoded frame. All coordinates in the output are relative."""
import math
import cv2
import mediapipe as mp
import numpy as np

cv2.setNumThreads(1)
EYES = [[33,160,158,133,153,144], [362,385,387,263,373,380]]
LIPS = [61,37,267,291,314,84]
ANCHORS = [1,152,33,263,61,291]
# Approximate frontal geometry, x right, y down, z away from camera.
MODEL = np.array([[0,0,0], [0,63,12], [-43,-32,26], [43,-32,26],
                  [-28,28,24], [28,28,24]], dtype=np.float64)


def ratio(p):
    d = lambda i,j: math.dist(p[i], p[j])
    return (d(1,5)+d(2,4))/(2*max(d(0,3),1))


def pose(points, w, h):
    camera = np.array([[w,0,w/2],[0,w,h/2],[0,0,1.]], dtype=float)
    p = points[ANCHORS].copy()
    ok, r, t = cv2.solvePnP(MODEL, p, camera, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or t[2,0] <= 0:
        return None
    r,t = cv2.solvePnPRefineLM(MODEL, p, camera, None, r,t)
    projected = cv2.projectPoints(MODEL,r,t,camera,None)[0][:,0,:]
    error = np.sqrt(np.mean(np.sum((p-projected)**2,axis=1))) / max(math.dist(p[2],p[3]),1)
    pitch, yaw, roll = cv2.RQDecomp3x3(cv2.Rodrigues(r)[0])[0]
    if error > .15 or max(abs(yaw),abs(pitch),abs(roll))>72:
        return None
    return [round(float(v),3) for v in (-yaw,pitch,roll,error)]


def gaze_angles(model, face):
    x = cv2.resize(face,(224,224),interpolation=cv2.INTER_LINEAR).astype('f') / 255.
    x = (x-np.array([.485,.456,.406],'f')) / np.array([.229,.224,.225],'f')
    if model.get_inputs()[0].shape[-1]==448:
        # Match the 224 -> 448 resize used by L2CS-Net before inference.
        x=cv2.resize(x,(448,448),interpolation=cv2.INTER_LINEAR)
    outputs = model.run(None, {'rgb':x.transpose(2,0,1)[None]})
    # For display, positive is image-right / down, following the original visualizer.
    return [round(-float(v[0] @ (np.arange(90)*4-180)),3) for v in outputs]


def inside(box, x, y):
    return box[0]<=x<=box[2] and box[1]<=y<=box[3]


def phones(model, rgb, roi, holder=None):
    h,w = rgb.shape[:2]
    size = 640
    scale = size/max(w,h)
    a,b = round(w*scale),round(h*scale)
    left,top = (size-a)//2,(size-b)//2
    square = np.full((size,size,3),114,np.uint8)
    square[top:top+b,left:left+a] = cv2.resize(rgb,(a,b))
    blob = square.transpose(2,0,1)[None].astype('f')/255.
    pred = model.run(None, {model.get_inputs()[0].name:blob})[0][0].T
    candidates = pred[(pred[:,71]>=.25) & (pred[:,4:].argmax(1)==67)]
    boxes, scores, results = [], [], []
    for row in candidates:
        x,y,bw,bh = row[:4]
        boxes.append([float(x-bw/2),float(y-bh/2),float(bw),float(bh)])
        scores.append(float(row[71]))
    for j in np.asarray(cv2.dnn.NMSBoxes(boxes, scores, .24999, .45)).flatten():
        x,y,bw,bh = boxes[j]
        box = np.clip([(x-left)/a,(y-top)/b,(x+bw-left)/a,(y+bh-top)/b],0,1).round(5).tolist()
        u,v = (box[0]+box[2])/2,(box[1]+box[3])/2
        owner = 'driver' if inside(roi,u,v) else 'outside'
        if holder and inside(holder,u,v):
            owner = 'ambiguous' if owner=='driver' else 'holder'
        results.append(dict(box=box,score=round(scores[j],4),area=owner))
    return results


def visible(img, p):
    x,y = np.floor(p.min(0)).astype(int)
    a,b = np.ceil(p.max(0)).astype(int)
    if x<0 or y<0 or a>=img.shape[1] or b>=img.shape[0] or a-x<12:
        return False
    patch = img[max(0,y-3):b+4,x:a+1]
    return bool(patch.std()>6 and (patch>246).mean()<.5 and (patch<6).mean()<.75)


def create_mesh(hands=False, *, refined=False):
    # The Windows native library cannot open non-ASCII resource filenames.
    import os
    from mediapipe.python import solution_base
    original = solution_base.__file__
    if os.name == 'nt' and not original.isascii():
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        if ctypes.windll.kernel32.GetShortPathNameW(original,buf,len(buf)):
            solution_base.__file__ = buf.value
    try:
        if hands:
            return mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=.45)
        return mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=3,
                                               min_detection_confidence=.5, refine_landmarks=refined)
    finally:
        solution_base.__file__ = original


def hand_context(hands_model,rgb,boxes):
    if boxes:
        # Hand context is optional: phone use may occlude fingertips or the palm.
        hands = hands_model.process(rgb).multi_hand_landmarks or []
        for box in boxes:
            x1,y1,x2,y2 = box['box']
            pad=max(x2-x1,y2-y1)*.18
            box['hand']=any(sum(x1-pad<=p.x<=x2+pad and y1-pad<=p.y<=y2+pad
                                 for p in hand.landmark)>=3 for hand in hands)


class Vision:
    def __init__(self, models):
        self.gaze,self.yolo = models
        self.detectors={'n':self.yolo}
        self.mesh = create_mesh()
        self.hands = create_mesh(hands=True)
        self.provider = "DirectML" if all("DmlExecutionProvider" in m.get_providers() for m in models) else "CPU"
    def close(self):
        self.mesh.close()
        self.hands.close()

    def detector(self,size):
        # The service serializes calls; never change another stream's model.
        from networks import PHONE_MODELS, phone_network
        if not isinstance(size,str) or size not in PHONE_MODELS:
            raise ValueError('Неизвестный детектор телефона.')
        if size not in self.detectors:
            try:
                self.detectors[size]=phone_network(size)
            except Exception as exc:
                raise ValueError(f'Не удалось загрузить YOLO11{size}. Проверьте веса или выберите YOLO11n.') from exc
        return self.detectors[size]

    def measure(self,rgb,roi=(0,0,1,1),holder=None,size='n'):
        detector=self.detector(size)
        h,w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        x,y,a,b = np.rint(np.array(roi)*[w,h,w,h]).astype(int)
        area = gray[y:b,x:a]
        usable = bool(area.size and area.std()>9 and (area>245).mean()<.75)
        boxes = phones(detector,rgb,roi,holder) if usable else []
        hand_context(self.hands,rgb,boxes)
        r = dict(aspect=w/h,face=None,ear=[None,None],mar=None,head=None,gaze=None,
                 phones=boxes,scene=usable,reason='scene')
        if not usable:
            return r
        detections = self.mesh.process(rgb).multi_face_landmarks or []
        faces = [f for f in detections if inside(roi,f.landmark[1].x,f.landmark[1].y)]
        if len(faces)!=1:
            r['reason']='multiple' if faces else 'face'
            return r
        p = np.array([[v.x*w,v.y*h] for v in faces[0].landmark])
        lo,hi = p.min(0),p.max(0)
        margin = (hi-lo)*[.08,.10]
        x,y = np.maximum(0,lo-margin).astype(int)
        a,b = np.minimum([w,h],hi+margin).astype(int)
        if min(a-x,b-y)<50:
            r['reason']='small'
            return r
        r.update(face=[x/w,y/h,a/w,b/h],head=pose(p,w,h),reason='')
        for i,ids in enumerate(EYES):
            if visible(gray,p[ids]):
                r['ear'][i]=round(ratio(p[ids]),5)
        if visible(gray,p[LIPS]):
            r['mar']=round(ratio(p[LIPS]),5)
        if None not in r['ear']:
            r['gaze']=gaze_angles(self.gaze,rgb[y:b,x:a])
        else:
            r['reason']='eyes'
        if not r['head']:
            r['reason']='pose'
        return r

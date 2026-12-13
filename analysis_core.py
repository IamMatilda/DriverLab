"""Causal event logic. Time is in seconds, events use half-open intervals."""
from collections import deque
from statistics import median
import math


MIN_CALIBRATION_FRAMES = 5


def features(r):
    if r['head'] and r['gaze'] and None not in r['ear']:
        return r['head'][:2]+r['gaze']+r['ear']


def fit(rows):
    x = [v for r in rows if (v:=features(r))]
    if len(x)<MIN_CALIBRATION_FRAMES:
        raise ValueError('Для калибровки нужно хотя бы пять кадров с различимыми глазами и головой.')
    m = [median(c) for c in zip(*x)]
    s = [max(floor,median(abs(v[j]-m[j]) for v in x))
         for j,floor in enumerate([2,2,3,3])]
    return dict(m=m,s=s,n=len(x))


class FewStableFrames(ValueError):
    """The live camera can still complete a small batch after a blink."""


def fit_reference(rows, *, forward=True):
    """Separate fitting for new sessions. Keep fit() for the archived experiments."""
    valid = [r for r in rows if features(r) is not None]
    ref = fit(valid)
    center, spread = ref['m'], ref['s']
    # Drop isolated blinks and movements, then recompute the neutral pose together
    # with its uncertainty from the same frames. Never use later analysis frames.
    inliers = []
    for r in valid:
        v = features(r)
        if forward and any(v[j] < max(.10, .70 * center[j]) for j in (4, 5)):
            continue
        if any(abs(v[j] - center[j]) > 4 * spread[j] for j in range(4)):
            continue
        inliers.append(r)
    if len(inliers) < MIN_CALIBRATION_FRAMES:
        raise FewStableFrames('Нужно ещё несколько кадров с открытыми глазами.')
    if len(inliers) < .5 * len(valid):
        raise ValueError('Мало устойчивых измерений. Смотрите в одну точку, не меняя позу.')
    ref = fit(inliers)
    check_reference(ref, forward=forward)
    return ref


def check_reference(ref, *, forward):
    if forward and min(ref['m'][4:]) < .12:
        raise ValueError('Плохо видны открытые глаза. Проверьте освещение и положение камеры.')
    if any(v > limit for v,limit in zip(ref['s'], (9, 6, 14, 9))):
        raise ValueError('Направление меняется слишком сильно. Смотрите в одну точку.')


def distinct_pose(first, second):
    """Separate reference poses by at least two robust deviations on one axis."""
    return any(abs(x-y) >= 2*max(s,t)
               for x,y,s,t in zip(first['m'],second['m'],first['s'],second['s']))


def zone(r, ref, dimensions, enhanced=True):
    if 'forward' not in ref or not r['head'] or (dimensions==4 and not r['gaze']):
        return None
    x = r['head'][:2]+(r['gaze'] or [])
    m = ref['forward']['m']
    lateral=None
    if enhanced and len(ref)<=2:
        yaw=x[0]-m[0]
        horizontal=yaw if dimensions==2 else .35*yaw+.65*(x[2]-m[2])
        if abs(horizontal)>=22:
            lateral='right' if horizontal>0 else 'left'
    if 'down' not in ref:
        if lateral:
            return lateral
        # Exploratory single-pose mode. No learned lower-zone centre.
        if abs(x[0]-m[0])>28 or (dimensions==4 and abs(x[2]-m[2])>32):
            return 'side'
        offset = x[1]-m[1] if dimensions==2 else .3*(x[1]-m[1])+.7*(x[3]-m[3])
        return 'down' if offset>=12 else ('forward' if -15<offset<=7 else None)
    distances = []
    for label,center in ref.items():
        d = sum(abs(x[j]-center['m'][j])/center['s'][j] for j in range(dimensions))/dimensions
        distances.append((d,label))
    (best,label),(second,_) = sorted(distances)[:2]
    return label if best<=3 and second-best>=.12 else (lateral if best>3 else None)


def lower_aperture(ratios):
    return min(ratios)>=.45 and max(ratios)<=.92 and sum(ratios)<=1.65


def refine_gaze(r,ref,label,previous,eyes):
    """Use a measured vertical gaze even if the driver barely nods.

    Returns the candidate and whether the eyelid measurement supports it.
    No gaze estimate is created from eyelid width alone.
    """
    if (eyes is True or 'forward' not in ref or not r['head'] or not r['gaze']
            or None in r['ear'] or len(ref)>2):
        return label,False
    base=ref['forward']['m']
    if min(base[4:])<.1:
        return label,False
    opening=[a/b for a,b in zip(r['ear'],base[4:])]
    dx,dy=(a-b for a,b in zip(r['gaze'],base[2:4]))
    yaw=r['head'][0]-base[0]
    if 'down' not in ref:
        # Hysteresis applies only to actual measurements, never to missing frames.
        if (abs(yaw)<=28 and abs(dx)<=32 and dy>=(6 if previous=='down' else 12)
                and min(opening)>=.55 and max(opening)>=.70):
            return 'down',True
        return label,False

    lower=ref['down']['m']
    low_open=[a/b for a,b in zip(lower[4:],base[4:])]
    # Only use aperture as additional evidence if it changes in calibration.
    if not lower_aperture(low_open):
        return label,False
    near_low=all(.76<=a/b<=1.19 for a,b in zip(opening,low_open))
    near_pose=(abs(r['head'][0]-lower[0])<15 and abs(r['head'][1]-lower[1])<12)
    if near_low and near_pose and abs(r['gaze'][0]-lower[2])<19:
        if label=='down' or dy>=4 or (previous=='down' and dy>=-5):
            return 'down',True
    if label=='down' and min(opening)>.91 and abs(yaw)<10 and abs(dx)<12 and dy<12:
        return 'forward',False
    return label,False


class ForwardGaze:
    """Single-reference mode. Require additional evidence for modest eye movements."""
    def __init__(self):
        self.recent = deque(maxlen=32)

    def update(self, r, ref, label, previous, eyes):
        base, scale = ref['m'], ref['s']
        t = r['t']
        if (eyes is True or not r['head'] or not r['gaze'] or None in r['ear']
                or min(base[4:]) < .1):
            self.recent.clear()
            return None, False
        yaw = abs(r['head'][0]-base[0])
        pitch = r['head'][1]-base[1]
        dx = abs(r['gaze'][0]-base[2])
        dy = r['gaze'][1]-base[3]
        lids = [a/b for a,b in zip(r['ear'],base[4:])]
        opening = sum(lids)/2
        # A small tolerance near the EAR boundary avoids breaking a measured look
        # on a single borderline EAR. Closure and missing eyes reset it above.
        if min(lids)<.53 or max(lids)<.68:
            self.recent.clear()
            return None, False
        if previous != 'down':
            self.recent.clear()
        while self.recent and t-self.recent[0][0]>.6:
            self.recent.popleft()
        # With the chin still lowered the eyes can return to the road. Look
        # for both an upward excursion and a simultaneous change of aperture.
        if (len(self.recent)>=3 and dx<20 and yaw<18 and dy<=22 and min(lids)>1.05
                and dy <= median(v[1] for v in self.recent)-14
                and opening >= median(v[2] for v in self.recent)+.12):
            return 'forward', False

        holding = previous == 'down'
        # Re-evaluate the independent cues over a short trailing interval.
        # A previous zone by itself cannot lower the threshold.
        recent = [v for v in self.recent if t-v[0] <= .30]
        nod = median([pitch]+[v[3] for v in recent]) >= max(8, 2*scale[1])
        narrowed = (median([opening]+[v[2] for v in recent]) <= .84 and max(lids)<=1.
                    and (pitch>=-2 or max(lids)<=.90))
        noise = max(0., scale[3]-5)
        threshold = (6 if holding else 12) if nod or narrowed else 16
        down = yaw<=22 and dx<=32 and dy>=threshold+noise
        if pitch>=14 and yaw<=16 and dx<=45 and dy>=20+noise:
            down = True
        if down:
            self.recent.append((t,dy,opening,pitch))
            return 'down', True
        if label == 'down':
            return None, False
        return label, False


class StableZone:
    """Causal short vote. Never carry a measurement across loss of eyes/pose."""
    def __init__(self):
        self.samples=deque(maxlen=5)
        self.value=None

    def update(self,t,label,available):
        if not available or (self.samples and t-self.samples[-1][0]>.25):
            self.samples.clear()
            self.value=None
        if not available:
            return None
        while self.samples and t-self.samples[0][0]>.14:
            self.samples.popleft()
        if not self.samples:
            self.value=label
        self.samples.append((t,label))
        votes=[v for _,v in self.samples]
        if len(votes)==1:
            return self.value
        if label!=self.value and votes.count(label)>len(votes)/2:
            self.value=label
        elif self.value not in votes:
            self.value=None
        return self.value


def overlap(box,other):
    a,b,c,d=box
    x,y,u,v=other
    intersection=max(0,min(c,u)-max(a,x))*max(0,min(d,v)-max(b,y))
    area=(c-a)*(d-b)
    return intersection/max(1e-8,area),intersection/max(1e-8,area+(u-x)*(v-y)-intersection)


class PhoneFilter:
    def __init__(self, strict=True):
        self.strict=strict
        self.recent=deque(maxlen=5)
        self.last_face=None

    def apply(self,r):
        t=r['t']
        if r['face']:
            self.last_face=(t,r['face'])
        face=self.last_face[1] if self.last_face and t-self.last_face[0]<.25 else None
        if not r['scene']:
            self.recent.clear()
        accepted=[]
        candidates=[]
        for obj in r['phones']:
            box=obj['box']
            x,y,a,b=box
            score=obj.get('score',1.)
            if not r['scene'] or obj['area']!='driver' or min(a-x,b-y)<.018:
                continue
            if face:
                l,u,h,d=face
                fraction,_=overlap(box,face)
                # Eye, glasses, cheek and nose detections contained within a face.
                # A vertical phone at the jaw can fit inside the padded face.
                edge=x<=l+.1*(h-l) or a>=h-.1*(h-l)
                ear_phone=(edge and b>=d-.1*(d-u) and b-y>=.32*(d-u)
                           and b-y>1.3*(a-x)*r.get('aspect',640/510))
                if not ear_phone and fraction>.8 and ((a-x)*(b-y)<.42*(h-l)*(d-u) or b-y<.43*(d-u)):
                    continue
                # Small, weak boxes straddling a cheek can be fingers or glasses.
                if (self.strict and fraction>.15 and score<.5 and not ear_phone
                        and b-y<.35*(d-u) and u<(y+b)/2<d):
                    continue
                # Weak horizontal reflections and bottle-like boxes near the face.
                if score<(.70 if self.strict else .4) and (a-x)*r.get('aspect',640/510)>1.65*(b-y) and (y+b)/2<d:
                    continue
            candidates.append(box)
            if any(overlap(box,p['box'])[1]>.6 for p in accepted):
                continue
            hits=sum(any(overlap(box,old)[1]>=.3 for old in boxes)
                     for when,boxes in self.recent if 0<t-when<=.32)
            needed=1 if obj.get('hand') or score>=.5 else 2
            if hits>=needed:
                accepted.append(dict(obj,matches=hits+1))
        self.recent.append((t,candidates))
        return accepted


class Track:
    """Integrate observed intervals, keep a short return separate from a gap."""
    def __init__(self, kind, threshold, bridge=0):
        self.kind,self.threshold,self.bridge = kind,threshold,bridge
        self.active = None
        self.held = False
        self.negative = None
        self.prev = None
        self.first = True

    def close(self,t,why):
        event,self.active = self.active,None
        if not event:
            return None
        event['end'] = t if self.negative is None else self.negative
        self.negative = None
        event['stop'] = why
        event['right_cut'] = why!='return'
        event['coverage'] = event['observed']/max(event['end']-event['start'],1e-8)
        return self.describe(event) if event['end']>event['start'] else None

    def describe(self,e):
        e=e.copy()
        e['q']=e['phone_time']/e['visible'] if e['visible'] else None
        e['view']=e['visible']/e['observed'] if e['observed'] else None
        if self.kind=='B':
            e['target']='unknown'
            if (e['view'] or 0)>=.6 and (e['q'] or 0)>.3 and e['lower']>0:
                e['target']='phone'
        return e

    def step(self,t,signal,view=False,phone=False,lower=False,mar=0,broken=False):
        result=None
        if broken:
            result=self.close(self.prev[0],'gap') if self.prev else None
            self.prev=None
            self.first=True
        e=self.active
        if e and self.prev:
            pt,positive,seen,found,below,opening=self.prev
            if positive:
                dt=t-pt
                e['observed']+=dt
                e['visible']+=dt*seen
                e['phone_time']+=dt*(seen and found)
                e['lower']+=dt*(seen and below)
                if self.kind=='mouth':
                    e['peak']=max(e['peak'],opening)
                    if opening>=.75:
                        e['wide']+=dt
                ready=self.kind!='mouth' or e['wide']>=.25
                if ready and e['observed']+1e-9>=self.threshold and not self.held and signal is not None:
                    e['alert']=t
                    self.held=True
        if signal is None:
            result=self.close(t,'gap') or result
            self.first=True
        else:
            if signal:
                if self.negative is not None and t-self.negative>self.bridge+1e-9:
                    result=self.close(t,'return')
                    self.held=False
                self.negative=None
                if not self.active:
                    self.active=dict(kind=self.kind,start=t,left_cut=self.first,alert=None,
                                     observed=0.,visible=0.,phone_time=0.,lower=0.,peak=0.,wide=0.)
            else:
                if self.active and self.negative is None:
                    self.negative=t
                if self.negative is None or t-self.negative>=self.bridge-1e-9:
                    result=self.close(t,'return') or result
                    self.held=False
            self.first=False
        self.prev=(t,signal,view,phone,lower,mar)
        return result


class Engine:
    def __init__(self,ref=None,limit=2.,bridge=0.,enhanced=True,*,adaptive=True,guarded=True,eye_mode='legacy'):
        from eye_state import EyeDecision, MODES
        if eye_mode not in MODES:
            raise ValueError('Неизвестный метод оценки состояния глаз.')
        self.eye_mode=eye_mode
        if eye_mode=='context':
            from context_eyes import ContextEyes
            self.eye_decision=ContextEyes(None)
        else:
            self.eye_decision=EyeDecision() if eye_mode!='legacy' else None
        self.gaze_guard=ForwardGaze() if guarded else None
        self.adaptive=enhanced and adaptive
        self.enhanced=enhanced
        self.filters=[StableZone(),StableZone()]
        self.detector=PhoneFilter(strict=self.adaptive)
        self.ref=ref or {}
        self.tracks={'A':Track('A',limit,bridge),'B':Track('B',limit,bridge),
                     'eyes':Track('eyes',.8),'mouth':Track('mouth',1.5)}
        self.eyes=self.mouth=None
        self.last=None
        self.window=deque()
        self.start=None

    def measure(self,r):
        t=r['t']
        if not math.isfinite(t) or (self.last is not None and t<=self.last):
            raise ValueError('Нарушена последовательность временных меток.')
        if self.start is None: self.start=t
        gap=self.last is not None and t-self.last>.5
        if self.last is not None and self.eyes is not None and not gap:
            self.window.append((self.last,t,self.eyes))
        if gap:
            self.eyes=self.mouth=None
        self.last=t
        while self.window and self.window[0][1]<=t-30:
            self.window.popleft()
        valid=closed=0.
        for start,end,value in self.window:
            duration=end-max(start,t-30)
            valid+=duration
            closed+=duration*value
        fraction=closed/valid if valid>=18 else None
        base=self.ref['forward']['m'][4:] if 'forward' in self.ref else [.30,.30]
        details={}
        if self.eye_decision:
            if self.eye_mode=='context':
                self.eye_decision.ref=self.ref.get('forward')
            choices=self.eye_decision.update(r)
            self.eyes=choices[self.eye_mode]
            details=dict(eye_states=choices,eye_mode=self.eye_mode,eye_base=self.eye_decision.base)
        elif None in r['ear'] or min(base)<.1:
            self.eyes=None
        else:
            norm=[a/b for a,b in zip(r['ear'],base)]
            if max(norm)<.60: self.eyes=True
            elif min(norm)>.76: self.eyes=False
            elif min(norm)<.60 or max(norm)>.76: self.eyes=None
        mar=r['mar']
        if mar is None: self.mouth=None
        elif mar>.65: self.mouth=True
        elif mar<.52: self.mouth=False
        raw_a=za=zone(r,self.ref,2,self.enhanced)
        candidate=zone(r,self.ref,4,self.enhanced)
        gaze_ok=self.eyes is False
        # The lower lid gap during a calibrated downward glance can be normal.
        # Keep the independent eyelid state unknown; never override closed eyes.
        lower_zone=candidate if candidate is not None else self.filters[1].value
        if (self.enhanced and self.eyes is None and lower_zone in ('down','panel')
                and None not in r['ear'] and min(base)>=.1):
            lower=self.ref[lower_zone]['m'][4:] if lower_zone in self.ref else []
            if lower and min(lower)>=.1:
                gaze_ok=(max(a/b for a,b in zip(r['ear'],base))>=.60 and
                         min(a/b for a,b in zip(r['ear'],lower))>.76)
        if self.adaptive:
            samples=self.filters[1].samples
            previous=self.filters[1].value if samples and t-samples[-1][0]<=.14 else None
            if self.gaze_guard is not None and set(self.ref)=={'forward'}:
                candidate,supported=self.gaze_guard.update(r,self.ref['forward'],candidate,previous,self.eyes)
            else:
                candidate,supported=refine_gaze(r,self.ref,candidate,previous,self.eyes)
            gaze_ok=gaze_ok or supported
        raw_b=zb=candidate if gaze_ok else None
        if self.enhanced:
            za=self.filters[0].update(t,za,bool(r['head']))
            zb=self.filters[1].update(t,zb,bool(r['head'] and r['gaze'] and gaze_ok))
            phone=self.detector.apply(r)
        else:
            phone=[p for p in r['phones'] if p['area']=='driver']
        view=r['scene'] and not any(p['area']=='ambiguous' for p in r['phones'])
        below=bool(r['face'] and any(sum(p['box'][1::2])/2>r['face'][3] for p in phone))
        flags={k:(z in ('down','panel') if z in ('down','panel','forward','mirror') else None) for k,z in [('A',za),('B',zb)]}
        flags.update(eyes=self.eyes,mouth=self.mouth)
        events=[]
        for k,track in self.tracks.items():
            measured=k=='B' and view and zb!='panel'
            e=track.step(t,flags[k],measured,bool(phone),below,mar or 0,gap)
            if e: events.append(e)
        active={k:tr.describe(tr.active) for k,tr in self.tracks.items() if tr.active}
        return dict(a=za,b=zb,raw_a=raw_a,raw_b=raw_b,confirmed=phone,eye=self.eyes,mouth=self.mouth,d=fraction,valid=valid,
                    phone=bool(phone),view=view,below=below,active=active,events=events,**details)

    def finish(self):
        if self.last is None: return []
        return [e for tr in self.tracks.values() if (e:=tr.close(self.last,'end'))]

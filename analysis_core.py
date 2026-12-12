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
    def __init__(self):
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
                # Weak horizontal reflections and bottle-like boxes near the face.
                if score<.4 and (a-x)*r.get('aspect',640/510)>1.65*(b-y) and (y+b)/2<d:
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
    def __init__(self,ref=None,limit=2.,bridge=0.,enhanced=True):
        self.enhanced=enhanced
        self.filters=[StableZone(),StableZone()]
        self.detector=PhoneFilter()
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
        if None in r['ear'] or min(base)<.1:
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
                    phone=bool(phone),view=view,below=below,active=active,events=events)

    def finish(self):
        if self.last is None: return []
        return [e for tr in self.tracks.values() if (e:=tr.close(self.last,'end'))]

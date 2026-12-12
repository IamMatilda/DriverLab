"""Study event thresholds at different frame rates and eye states on stills."""
import csv
from collections import deque
from statistics import mean

import cv2
import numpy as np

from analysis_core import Engine,fit
from experiment import DATA,read
from networks import load_models
from study_inputs import OUT
from vision import Vision


def fixed_counts(rr):
    """Bachelor's decision thresholds on the SAME EAR/MAR, not the old detector."""
    eye,mouth=deque(maxlen=60),deque(maxlen=20)
    n_eye=n_mouth=0
    alerts={'eyes':[],'mouth':[]}
    for r in rr:
        if None not in r['ear']:
            eye.append(mean(r['ear']))
            n_eye=n_eye+1 if len(eye)==60 and mean(eye)<.20 else 0
            if n_eye==30:alerts['eyes'].append(r['t'])
        if r['mar'] is not None:
            mouth.append(r['mar'])
            n_mouth=n_mouth+1 if len(mouth)==20 and mean(mouth)>.65 else 0
            if n_mouth==15:alerts['mouth'].append(r['t'])
    return alerts


def compare_events():
    with (OUT/'fatigue.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['uid','stride','fps','rule','eye_alerts','mouth_alerts','delay_from_990'])
        for uid,lo,hi in [('492',920,1160),('513',860,966),('4132',1135,1278)]:
            data=[r for r in read('pilot'+uid) if lo<=r['i']<hi]
            # Calibration only from the documented neutral interval.
            ref={'forward':fit(data[:60])} if uid=='492' else {}
            for stride in (1,2,3,5,6):
                rr=data[::stride]
                fps=(len(rr)-1)/(rr[-1]['t']-rr[0]['t'])
                e=Engine(ref)
                events=[event for r in rr for event in e.measure(r)['events']]+e.finish()
                duration={k:[a['alert'] for a in events if a['kind']==k and a['alert'] is not None]
                          for k in ('eyes','mouth')}
                for name,result in [('counts',fixed_counts(rr)),('time',duration)]:
                    delay=result['mouth'][0]-data[70]['t'] if uid=='492' and result['mouth'] else None
                    w.writerow([uid,stride,round(fps,2),name,len(result['eyes']),len(result['mouth']),
                                round(delay,3) if delay is not None else ''])


def compare_stills():
    # Zenodo 16143925 v1, test split, class 2 open / 6 closed.
    root=DATA/'Edge'
    images=sorted(root.rglob('*.jpg'))
    if len(images)!=18:
        raise ValueError('Ожидается 18 изображений из папки test набора Edge v1.')
    detector=Vision(load_models())
    try:
        with (OUT/'eye-state.csv').open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['image','reference','ear_1','ear_2','threshold','normalized','reason'])
            for path in images:
                label=path.with_suffix('.txt')
                if not label.is_file():label=path.parent.parent/'labels'/label.name
                classes=[int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()]
                ref='closed' if classes.count(6)==2 else 'open' if classes.count(2)==2 else 'exclude'
                img=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
                img=cv2.resize(img,(720,960),interpolation=cv2.INTER_AREA)
                r=detector.measure(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),roi=(.25,0,1,1))
                state=Engine().measure(dict(r,t=0))['eye']
                fixed=None if None in r['ear'] else mean(r['ear'])<.2
                names={True:'closed',False:'open',None:'unknown'}
                w.writerow([path.name.split('_JPG')[0],ref,*r['ear'],names[fixed],names[state],r['reason']])
    finally:
        detector.close()


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    compare_events()
    compare_stills()

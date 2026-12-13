"""Revisit the pilot before applying the common crop quality checks."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

from analysis_core import Track, fit_reference
from eye_study import OUT, recordings, intervals, replay


def pilot(eyes, base, close, start=51):
    opened=max(.76, close+.08)
    prev=None
    track=Track('eyes',.8)
    alarms=[]
    for i in range(start,len(eyes)):
        if None in eyes[i]:
            prev=None
        else:
            a,b=[x/y for x,y in zip(eyes[i],base)]
            if max(a,b)<close:
                prev=True
            elif min(a,b)>opened:
                prev=False
            elif min(a,b)<close or max(a,b)>opened:
                prev=None
        e=track.step(i/25,prev)
        if e and e['alert'] is not None:
            alarms.append(round(25*e['alert']))
    e=track.close((len(eyes)-1)/25,'end')
    if e and e['alert'] is not None:
        alarms.append(round(25*e['alert']))
    return alarms


def audit():
    counts=Counter()
    lost=[]
    for rec in recordings():
        if rec['method']!='time':
            continue
        uid=rec['uid']
        original=json.loads((Path('runs-v6/night')/(uid+'.json')).read_bytes())['frames']
        sample=json.loads((OUT/'pilot'/(uid+'.json')).read_bytes())
        current=json.loads((OUT/'measurements'/(uid+'.json')).read_bytes())['rows']
        assert len(sample)==len(current)==len(original)
        prev=fit_reference([dict(ear=a,head=h,gaze=g) for a,_,h,g,_ in original[:51]])['m'][4:]
        pos,control=intervals(rec['truth']),intervals(rec['controls'])
        raw,refined,low_contrast=zip(*sample)
        counts['low_contrast']+=sum(low_contrast[t] for a,b in pos for t in range(a,b))
        for t in range(0,min(len(refined)-50,500),51):
            good=[v for v in refined[t:t+51] if None not in v]
            if len(good)>=26 and min(base:=[median(c) for c in zip(*good)])>=.12:
                break
        else:
            raise ValueError(uid)
        new=replay(current)[1]['ear']
        for name,signals in [('no_gate',pilot(raw,prev,.60)),
                             ('pilot60',pilot(refined,base,.60,t+51)),
                             ('pilot80',pilot(refined,base,.80,t+51)),
                             ('common',new)]:
            counts[name]+=sum(any(i<=s<j for s in signals) for i,j in pos)
            counts[name+'_control']+=sum(any(i<=s<j for i,j in control) for s in signals)
            if name=='pilot80':
                for i,j in pos:
                    if any(i<=s<j for s in signals) and not any(i<=s<j for s in new):
                        lost.append(dict(uid=uid,start=i/25,end=j/25,
                                         invalid=sum(None in x[0] for x in current[i:j])))
    return dict(counts=dict(counts),losses=lost)


if __name__=='__main__':
    result=audit()
    (OUT/'audit.json').write_text(json.dumps(result,indent=2))
    print(result)

"""Compare frame decisions and alert times on identical FL3D intervals."""
import csv
import json
from collections import Counter
from pathlib import Path

from analysis_core import Track
from eye_state import EyeDecision

OUT = Path('runs-v7')
MODES = ('ear', 'cnn', 'hybrid')


def recordings():
    with open('runs-v6/night.csv', encoding='utf-8-sig') as src:
        for r in csv.DictReader(src):
            if r['hz']=='25' and r['kind']=='eyes' and r['method'] in ('time',''):
                yield r


def intervals(raw):
    return [(round(a*25),round(b*25)) for a,b in json.loads(raw)]


def replay(rows):
    decision = EyeDecision()
    tracks = {key:Track('eyes', .8) for key in MODES}
    states = {key:[] for key in MODES}
    alarms = {key:[] for key in MODES}
    def save(key,event):
        if event and event['alert'] is not None:
            alarms[key].append(round(event['alert']*25))
    for i,(lids,scores) in enumerate(rows):
        item = decision.update(dict(t=i/25,lid_ear=lids,p_closed=scores),warming=i<51)
        for key,track in tracks.items():
            state = item[key] if item else None
            states[key].append(state)
            if i>=51:
                save(key,track.step(i/25,state))
    for key,track in tracks.items():
        save(key, track.close((len(rows)-1)/25,'end'))
    return states, alarms


def score(record, data, measurement):
    assert data['sha256']==measurement['src']
    frames, rows = data['frames'], measurement['rows']
    assert len(rows)==len(frames)==int(record['frames'])
    states, alarms = replay(rows)
    positive = intervals(record['truth'])
    controls = intervals(record['controls'])
    membership = [None]*len(rows)
    for tag,spans in [('event',positive),('control',controls)]:
        for i,j in spans:
            assert 51<=i<j<=len(rows)
            membership[i:j] = [tag]*(j-i)
    for key,values in states.items():
        signals = alarms[key]
        hit = [any(i<=t<j for t in signals) for i,j in positive]
        other = [t for t in signals if membership[t] is None]
        control = [t for t in signals if membership[t]=='control']
        n_states = Counter(v for v,m in zip(values,membership) if m=='event')
        yield dict(uid=record['uid'],group='primary' if record['method']=='time' else 'additional',
                   method=key, n=len(positive),hit=sum(hit),miss=len(hit)-sum(hit),
                   long_n=sum(j-i>75 for i,j in positive),
                   long_hit=sum(h and j-i>75 for (i,j),h in zip(positive,hit)),
                   ctrl_frames=membership.count('control'), false=len(control), other=len(other),
                   other_yawn=sum(frames[i][-1]=='yawning' for i in other),
                   closed=n_states[True], opened=n_states[False], unknown=n_states[None],
                   labels=sum(n_states.values()), usable=sum(v is not None for v in values),
                   assessed=len(rows)-51, signal_frames=signals, matched=hit)


def save(filename, results):
    with (OUT/filename).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        for result in results:
            writer.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in result.items()})


def main():
    records = list(recordings())
    assert len({r['uid'] for r in records})==len(records)==44
    rows=[]
    versions=set()
    for r in records:
        name=r['uid']+'.json'
        old=json.loads((Path('runs-v6/night')/name).read_bytes())
        new=json.loads((OUT/'measurements'/name).read_bytes())
        versions.add(new['version'])
        rows.extend(score(r,old,new))
    if len(versions)!=1:
        raise ValueError('Разные версии извлечения. Повторите extract_eyes.py.')
    summary=[]
    for group,n in [('primary',69),('additional',50)]:
        for key in MODES:
            part=[r for r in rows if r['group']==group and r['method']==key]
            totals={k:sum(r[k] for r in part) for k,v in part[0].items() if isinstance(v,int)}
            assert totals['n']==n and totals['labels']==sum(totals[k] for k in ['closed','opened','unknown'])
            summary.append(dict(group=group,method=key,files=len(part),**totals))
            print(group,key,totals)
    save('by_video.csv',rows)
    save('summary.csv',summary)


if __name__=='__main__':
    main()

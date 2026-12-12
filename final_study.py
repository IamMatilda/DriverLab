"""Reproduce the final paired experiments from numeric observations, without videos."""
import csv
from itertools import groupby
import json
from pathlib import Path
from statistics import median

import numpy as np
from analysis_core import Engine, fit, fit_reference
from evaluation import score
from fatigue_study import fixed_counts
from guard_study import cases

OUT = Path('runs-v6')


def write(name, rows):
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v, ensure_ascii=False) if isinstance(v,(list,dict)) else v
                             for k,v in row.items()})


def median_or_none(values):
    return median(values) if values else None


def collect(engine, frames):
    seq = [engine.measure(r) for r in frames]
    events = [e for row in seq for e in row['events']] + engine.finish()
    return seq, [e for e in events if e['alert'] is not None]


def gaze():
    reviews = json.loads(Path('review_v6.json').read_text(encoding='utf-8-sig'))
    lookup = {(item['uid'],item['window'][0]):item for item in reviews}
    rows, diff = [], []
    for group, uid, hz, cal, frames, base, seconds, old, archive in cases():
        if old is None:
            continue
        first = int(archive['first']) if archive else frames[0]['i']
        item = lookup[uid,first]
        driver = archive['driver'] if archive else uid
        labels = [v for v in item['intervals'] if v[1]-v[0]>=2]
        initial = [v for v in old if v[1]-v[0]>=2]
        if hz=='native':
            for (i,j),(a,b) in zip(item['local'],item['intervals']):
                assert abs(frames[i]['t']-base-a)<.00001 and abs(frames[j]['t']-base-b)<.00001
            result = score(initial, [(a,b,a) for a,b in labels], seconds)
            gaps = [[labels[p['prediction']][i]-initial[p['ref']][i] for i in [0,1]]
                    for p in result['pairs']]
            diff.append(dict(uid=uid, id=item['id'], original=old, repeat=item['intervals'],
                             seconds=seconds, excluded=item['exclude'], matched=result['tp'],
                             original_long=len(initial), repeat_long=len(labels), shifts=gaps,
                             notes=item['notes']))
        if item['exclude']:
            continue
        for version, fitter in [('prior',fit),('current',fit_reference)]:
            rec = dict(group=group,driver=driver,uid=uid,id=item['id'],first=first,hz=hz,
                       version=version,seconds=seconds,cal_start=cal[0]['t'],cal_last=cal[-1]['t'],
                       start=base,marks=labels,control=not item['intervals'],frames=len(frames))
            try:
                ref = fitter(cal)
            except ValueError as exc:
                rows.append(dict(rec,method='-',error=str(exc)))
                continue
            seq, events = collect(Engine({'forward':ref},guarded=version=='current'),frames)
            for k in ('A','B') if version=='current' else ('B',):
                det = [[e[x]-base for x in ('start','end','alert')] for e in events if e['kind']==k]
                result = score(labels,det,seconds)
                valid = [s[k.lower()] in ('down','forward') for s in seq]
                times = [r['t']-base for r in frames] + [seconds]
                covered = sum(b-a for a,b,v in zip(times,times[1:],valid) if v and b-a<=.5)
                rows.append(dict(rec,method=k,accepted=ref['n'],binary=sum(valid),covered=covered,
                                 det=det,**result,tp03=score(labels,det,seconds,.3)['tp'],
                                 tp07=score(labels,det,seconds,.7)['tp']))
    assert len(diff)==36
    write('review.csv',diff)
    write('gaze.csv',rows)
    summary = []
    for hz in ('native','10'):
        for group in ('DriverMVT','SDDD-review'):
            sample = [r for r in rows if r['hz']==hz and r['group']==group]
            for key in ['all','without_3975a']+sorted({r['driver'] for r in sample}):
                if group!='DriverMVT' and key=='without_3975a':
                    continue
                for version,k in [('current','A'),('current','B'),('prior','B')]:
                    part = [r for r in sample if r['version']==version and r['method']==k and
                            (key=='all' or key==r['driver'] or key=='without_3975a' and r['uid']!='3975a')]
                    if not part:
                        continue
                    total = lambda x:sum(r[x] for r in part)
                    ctrl = [r for r in part if r['control']]
                    pairs = [p for r in part for p in r['pairs']]
                    summary.append(dict(group=group,hz=hz,key=key,version=version,method=k,
                                        windows=len(part),seconds=total('seconds'),tp=total('tp'),
                                        fp=total('fp'),fn=total('fn'),tp03=total('tp03'),tp07=total('tp07'),
                                        frames=total('frames'),binary=total('binary'),covered=total('covered'),
                                        control=sum(r['seconds'] for r in ctrl),false=sum(r['fp'] for r in ctrl),
                                        median_delay=median_or_none([p['delay'] for p in pairs]),
                                        median_error=median_or_none([p['duration_error'] for p in pairs])))
    write('gaze_summary.csv',summary)
    return rows


def segments(labels):
    start = 0
    for value, items in groupby(labels):
        end = start+sum(1 for _ in items)
        yield start, end, value
        start = end


def night():
    results = []
    paths = sorted((OUT/'night').glob('*.json'))
    assert len(paths)==44
    for path in paths:
        data = json.loads(path.read_bytes())
        frames = [dict(t=i/25,i=i,ear=a,mar=b,head=h,gaze=g,face=None,scene=True,phones=[],label=label)
                  for i,(a,b,h,g,label) in enumerate(data['frames'])]
        labels = [r['label'] for r in frames]
        runs = list(segments(labels))
        controls = [(max(a,51)/25,b/25) for a,b,v in runs if v=='alert' and b-max(a,51)>=50]
        try:
            ref = fit_reference(frames[:51])
            error = ''
        except ValueError as exc:
            ref, error = None, str(exc)
        for hz in (25,5):
            # Keep the same calibration and the same reference times at both rates.
            test = frames[51::25//hz]
            baseline = fixed_counts(test)
            seq, events = collect(Engine({'forward':ref}),test) if ref else ([],[])
            for k,mark,cut in [('eyes','microsleep',20),('mouth','yawning',38)]:
                # The neighbors must have a known non-target label. No gap filling.
                spans = [(a,b) for a,b,v in runs if v==mark and a>=51 and b-a>=cut]
                truth = [(a/25,b/25) for a,b in spans
                         if b<len(labels) and labels[a-1] and labels[b]]
                rec = dict(uid=path.stem,hz=hz,kind=k,error=error,frames=len(frames),
                           unknown=labels[51:].count(None),seconds=(len(frames)-51)/25,
                           n=len(truth),censored=len(spans)-len(truth),truth=truth,
                           control=sum(b-a for a,b in controls),controls=controls,
                           exposure=sum(b-a for a,b in truth))
                if not ref:
                    results.append(rec)
                    continue
                det = [e for e in events if e['kind']==k]
                state = 'eye' if k=='eyes' else k
                known = [r[state] is not None for r in seq]
                positives = [v for r,v in zip(test,known) if any(a<=r['t']<b for a,b in truth)]
                segments_states = [[(r,s[state]) for r,s in zip(test,seq) if a<=r['t']<b] for a,b in truth]
                missing = sum((None in r['ear'] if k=='eyes' else r['mar'] is None)
                              for span in segments_states for r,v in span)
                positive = sum(v is True for span in segments_states for r,v in span)
                empty = sum(all(v is None for r,v in span) for span in segments_states)
                rec.update(missing_input=missing,positive_inside=positive,no_state=empty,usable=sum(known),tested=len(known),usable_inside=sum(positives),
                           tested_inside=len(positives),cal=ref['n'])
                for method,signals in [('counter',baseline[k]),('time',[e['alert'] for e in det])]:
                    hits, delays, extras = 0, [], 0
                    for a,b in truth:
                        in_span = [t for t in signals if a<=t<b]
                        if in_span:
                            hits += 1
                            delays.append(in_span[0]-a)
                            extras += len(in_span)-1
                    false = sum(any(a<=t<b for a,b in controls) for t in signals)
                    row = dict(rec,method=method,signals=signals,hits=hits,misses=len(truth)-hits,
                               delays=delays,extra=extras,false=false,other=len(signals)-hits-extras-false)
                    if method=='time':
                        # Supplemental duration check, no false-positive inference outside known spans.
                        intervals = [[e[x] for x in ('start','end','alert')] for e in det]
                        pairs = score(truth,intervals,len(frames)/25)['pairs']
                        row.update(intervals=intervals,pairs=pairs)
                    results.append(row)
    write('night.csv',results)
    summary = []
    for hz in (25,5):
        for kind in ('eyes','mouth'):
            for method in ('counter','time','unavailable'):
                part = [r for r in results if r['hz']==hz and r['kind']==kind
                        and r.get('method','unavailable')==method]
                total = lambda key:sum(r.get(key,0) for r in part)
                delays = [t for r in part for t in r.get('delays',[])]
                errors = [p['duration_error'] for r in part for p in r.get('pairs',[])]
                keys = ('frames','seconds','unknown','n','censored','exposure','hits','misses','extra',
                        'false','control','other','tested','usable','tested_inside','usable_inside',
                        'missing_input','positive_inside','no_state')
                summary.append(dict(hz=hz,kind=kind,method=method,files=len(part),**{k:total(k) for k in keys},
                                    median=median_or_none(delays),
                                    p90=float(np.percentile(delays,90)) if delays else None,
                                    matched=len(errors),error=median_or_none(errors)))
    write('night_summary.csv',summary)
    return results


# Only mark a probable target if both views support the interpretation.
# F: face oriented forward with phone in hand, D: oriented to screen,
# E: telephone by ear, R: reaching to centre console with downward look.
# ?: ambiguous target, including dark glasses, glare and steering wheel occlusion.
# Five ordered samples per action. No inference about exact visual fixation.
REVIEW = {
    3: ['?????', 'RR???', 'RR???', 'R????', 'RR???', '?????', 'R????', 'RR?R?', '????R', '?????'],
    5: ['?????', 'DD???', '?DFDD', 'FDD?D', 'FDDDF', 'F?DDD', 'DDFDD', 'FDDDD', 'FDDDD', 'FDD?D'],
    6: ['?????', '?????', '?????', '?????', '?????', '?????', '?????', '?????', '?????', '?????'],
    7: ['EEE?E', '?EEEE', 'EEEEE', 'EEEEE', 'EEEEE', 'FEE??', '?EEEE', 'EEEEE', '?EEEE', '?EEEE'],
}


def actions():
    paths = sorted((OUT/'actions').glob('*.json'))
    assert len(paths)==50
    frames, clips = [], []
    for path in paths:
        data = json.loads(path.read_bytes())
        uid = data['uid']
        who, act = int(uid[1:3]), int(uid[-1])
        rr = data['results']
        assert len(rr)==data['frames']
        if act==1:
            try:
                ref = fit_reference(rr[:61])
                error = ''
            except ValueError as exc:
                error, ref = str(exc), None
        # The nominal 30 Hz clock is only used to replay the filters on JPEG files.
        # Do not pool these sequences with PTS-based event counts or latency estimates.
        test = [dict(r,t=(r['i']-1)/30) for r in rr if not r['setup']]
        seq, events = collect(Engine({'forward':ref} if ref else {}),test)
        chars = REVIEW[act][who-1] if act!=1 else 'NNNNN'
        labels = dict(zip(data['samples'],chars))
        for r,q in zip(test,seq):
            if r['i'] in labels:
                frames.append(dict(uid=uid,subject=who,action=act,i=r['i'],review=labels[r['i']],
                                   raw=int(bool(r['phones'])),phone=int(q['phone']),below=int(q['below']),
                                   a=q['a'],b=q['b'],cal=bool(ref),error=error))
        clips.append(dict(uid=uid,frames=len(rr),tested=len(test),cal=ref['n'] if ref else None,
                          error=error,phone=sum(r['phone'] for r in seq),
                          a=sum(e['kind']=='A' for e in events),b=sum(e['kind']=='B' for e in events),
                          linked=sum(e.get('target')=='phone' for e in events)))
    assert len(frames)==250
    write('action_samples.csv',frames)
    write('action_clips.csv',clips)
    summary = []
    for key in [1,3,5,6,7,'D','F','E','R','?']:
        part = [r for r in frames if r['action']==key or r['review']==key]
        summary.append(dict(group=key,n=len(part),subjects=len({r['subject'] for r in part}),
                            calibrated=sum(r['cal'] for r in part),raw=sum(r['raw'] for r in part),
                            phone=sum(r['phone'] for r in part),below=sum(r['below'] for r in part),
                            a=sum(r['a']=='down' for r in part),b=sum(r['b']=='down' for r in part),
                            b_phone=sum(r['b']=='down' and r['phone'] for r in part),
                            b_below=sum(r['b']=='down' and r['below'] for r in part)))
    write('action_summary.csv',summary)
    return frames


def check_panel():
    """Integrate left-hand states from the CSV separately from the service code."""
    with (OUT/'panel.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f,delimiter=';'))
    info = json.loads((OUT/'panel.json').read_bytes())
    point = json.loads((OUT/'panel_point.json').read_bytes())
    times = [float(r['время_с'].replace(',','.')) for r in rows]
    eyes = [r['глаза_закрыты'] for r in rows]
    assert len(rows)==len(info['rows']) and len(rows)==1787
    alerts = sorted(e['alert'] for e in info['events'] if e['kind']!='A' and e['alert'] is not None)
    assert alerts==sorted(m[1] for m in point[5])
    details = []
    for i,(r,t) in enumerate(zip(rows,times)):
        valid = closed = 0.
        for j in range(i-1,-1,-1):
            if times[j+1]<=t-30:
                break
            if times[j+1]-times[j]>.5 or eyes[j] not in ('true','false'):
                continue
            delta = times[j+1]-max(t-30,times[j])
            valid += delta
            if eyes[j]=='true':
                closed += delta
        expected = closed/valid if valid>=18 else None
        value = float(r['D30'].replace(',','.')) if r['D30'] else None
        assert value==info['rows'][i].get('d')
        assert expected==value or (value is not None and expected is not None and abs(value-expected)<1e-10)
        details.append(dict(i=i,t=t,valid=valid,closed=closed,expected=expected,export=value))
    selected = details[point[0]]
    assert selected['t']==point[1] and abs(selected['valid']-point[2])<1e-8 and selected['export']==point[3]
    assert point[4]==f"{100*point[3]:.1f} %".replace('.',',')
    write('integral.csv',details)
    sound = json.loads((OUT/'sound.json').read_bytes())
    assert len(sound['events'])==len(sound['tones'])==2 and all(r['peak']>0 for r in sound['tones'])
    return details


if __name__ == '__main__':
    print('Gaze comparisons:',len(gaze()))
    print('Night comparisons:',len(night()))
    print('3MDAD observations:',len(actions()))
    print('D30 values checked:',len(check_panel()))

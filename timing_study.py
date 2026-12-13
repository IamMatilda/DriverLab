"""Paired timing audit of the dissertation tables from runs-v6 to runs-v9."""
from pathlib import Path
import csv
import json
from statistics import median


def entries(name):
    with Path(name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def delays():
    truth = {r['uid']: json.loads(r['truth']) for r in entries('runs-v6/night.csv')
             if r['hz']=='25' and r['kind']=='eyes' and r['method'] in ('time','')}
    assert len(truth)==44
    for m in ['ear','cnn','hybrid']:
        data = [r for r in entries('runs-v7/by_video.csv') if r['method']==m]
        assert len(data)==44 and {r['uid'] for r in data}==set(truth)
        dt=[]
        for r in data:
            ts=json.loads(r['signal_frames'])
            matches=[]
            for a,b in truth[r['uid']]:
                valid=[k for k in ts if round(a*25)<=k<round(b*25)]
                matches.append(bool(valid))
                if valid:
                    dt.append((min(valid)-round(a*25))/25)
            assert matches==json.loads(r['matched'])
        yield ('NITYMED',m,len(data),sum(map(len,truth.values())),len(dt),round(median(dt),4),
               sum(int(r['false']) for r in data),sum(int(r['other']) for r in data))
    for group in ('DriverMVT','SDDD-review'):
        for method in ('A','B'):
            data=[r for r in entries('runs-v6/gaze.csv') if r['group']==group and r['method']==method
                  and r['version']=='current' and r['hz']=='native']
            if len(data) != (31 if group=='DriverMVT' else 4):
                raise ValueError(group)
            dt=[]
            n=control=outside=0
            for r in data:
                marks=json.loads(r['marks'])
                ts=[event[2] for event in json.loads(r['det'])]
                n+=len(marks)
                for a,b in marks:
                    hits=[t for t in ts if a<=t<b]
                    if hits:
                        dt.append(min(hits)-a)
                if r['control']=='True':
                    control+=len(ts)
                else:
                    outside+=sum(not any(a<=t<b for a,b in marks) for t in ts)
            yield (group,method,len(data),n,len(dt),round(median(dt),4) if dt else '',control,outside)


if __name__=='__main__':
    data=list(delays())
    target=Path('timing_summary.csv')
    with target.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['dataset','method','files_or_windows','reference_intervals','intervals_with_alert',
                         'median_first_alert_delay_s','control_alerts','other_alerts'])
        writer.writerows(data)
    for s in data:
        print(*s)

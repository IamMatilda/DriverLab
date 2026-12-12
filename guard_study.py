"""Replay paired single-reference gaze warnings. Never score unlabelled activity classes."""
import csv
import json
from pathlib import Path
from statistics import median

from analysis_core import Engine, fit, fit_reference
from evaluation import score
from extended_gaze import read
from study_replay import data

OUT = Path('runs-v5')
PROTOCOL = Path(__file__).with_name('sddd_review.json')


def cases():
    for row in data('windows.csv'):
        if row['method'] != 'B':
            continue
        uid, hz = row['uid'], row['hz']
        first, stop = int(row['first']), int(row['stop'])
        a, b = int(row['cal_start']), int(row['cal_stop'])
        rr = read(uid, hz)
        cal = [r for r in rr if a <= r['i'] < b]
        frames = [r for r in rr if first <= r['i'] < stop]
        yield ('DriverMVT', uid, hz, cal, frames, float(row['pts_start']), float(row['seconds']),
               json.loads(row['reference']), row)

    protocol = json.loads(PROTOCOL.read_text(encoding='utf-8-sig'))
    for folder, count in [('normal', 85), ('sddd', 24)]:
        paths = sorted((OUT / folder).glob('*.jsonl'))
        if len(paths) != count:
            raise ValueError(f'Incomplete data in {folder}: {len(paths)} of {count}')
        for path in paths:
            uid = path.stem
            rr = [json.loads(s) for s in path.read_text().splitlines()]
            # Match Stream.process: include the first sample at or beyond 2 seconds.
            end = next(i for i, r in enumerate(rr) if r['t'] - rr[0]['t'] >= 2.) + 1
            base = rr[end]['t']
            group = 'YawDD' if folder == 'normal' else 'SDDD-' + uid[0]
            yield group, uid, '10', rr[:end], rr[end:], base, rr[-1]['t']-base, None, None
            if folder == 'sddd' and uid in protocol:
                plan = protocol[uid]
                a, b = plan['cal']
                first, stop = plan['window']
                assert b <= first or a >= stop
                times = {r['tick']: r['t'] for r in rr}
                base = times[first]
                refs = [[times[x]-base, times[y]-base] for x, y in plan['down']]
                native = [json.loads(s) for s in (path.parent/'full'/path.name).read_text().splitlines()]
                for hz, source in [('10',rr), ('native',native)]:
                    cal = [r for r in source if a <= r['tick'] < b]
                    frames = [r for r in source if first <= r['tick'] < stop]
                    assert frames[0]['t'] == base and all(base <= r['t'] < times[stop] for r in frames)
                    yield 'SDDD-review', uid, hz, cal, frames, base, times[stop]-base, refs, None


def run_case(name, uid, hz, cal, frames, base, seconds, marks, archive):
    rows, labels = [], []
    known = ('down', 'forward')
    ref = None if marks is None else [v for v in marks if v[1]-v[0] >= 2.]
    for version, fitter in [('old', fit), ('new', fit_reference)]:
        row = dict(group=name, uid=uid, hz=hz, version=version,
                   cal_first=cal[0]['i'], cal_last=cal[-1]['i'], cal_frames=len(cal),
                   first=frames[0]['i'], last=frames[-1]['i'], start_pts=base,
                   seconds=seconds, samples=len(frames), marks=json.dumps(marks),
                   reference=json.dumps(ref), error='', accepted=None, binary=None,
                   down=None, switches=None, count=None, detections=None,
                   tp=None, fp=None, fn=None, pairs=None, median_delay=None)
        rows.append(row)
        try:
            neutral = fitter(cal)
        except ValueError as exc:
            row['error'] = str(exc)
            continue
        engine = Engine({'forward': neutral}, guarded=(version == 'new'))
        seq = [engine.measure(r) for r in frames]
        z = [r['b'] for r in seq]
        labels.append(z)
        events = [e for r in seq for e in r['events']] + engine.finish()
        det = [[e[k]-base for k in ('start','end','alert')] for e in events
               if e['kind'] == 'B' and e['alert'] is not None]
        row.update(accepted=neutral['n'], binary=sum(v in known for v in z),
                   down=z.count('down'), count=len(det), detections=json.dumps(det),
                   switches=sum(a != b and a in known and b in known for a,b in zip(z,z[1:])))
        if ref is not None:
            result = score(ref, det, seconds)
            row.update({k:result[k] for k in ('tp','fp','fn','median_delay')})
            row['pairs'] = json.dumps(result['pairs'])
            if archive and version == 'old':
                for key in ('binary','samples','tp','fp','fn'):
                    assert int(archive[key]) == row[key], (uid, hz, key, archive[key], row[key])
    paired = len(labels) == 2
    joint = [a in known and b in known for a,b in zip(*labels)] if paired else []
    for i, row in enumerate(rows):
        row['paired'] = int(paired)
        row['common_frames'] = sum(joint) if paired else None
        row['common_switches'] = sum(
            joint[k-1] and joint[k] and labels[i][k] != labels[i][k-1]
            for k in range(1,len(joint))
        ) if paired else None
    return rows


def summary(data):
    for g, hz in sorted({(r['group'], r['hz']) for r in data}):
        for version in ('old', 'new'):
            all_rows = [r for r in data if (r['group'],r['hz'],r['version']) == (g,hz,version)]
            paired = [r for r in all_rows if r['paired']]
            labelled = all_rows[0]['reference'] != 'null'
            seconds = sum(r['seconds'] for r in paired)
            total = lambda k: sum(r[k] for r in paired)
            controls = [r for r in paired if r['reference']=='[]']
            delays = [p['delay'] for r in paired if labelled for p in json.loads(r['pairs'])]
            yield dict(group=g,hz=hz,version=version,attempts=len(all_rows),
                       rejected=sum(bool(r['error']) for r in all_rows),paired=len(paired),
                       seconds=round(seconds,3),samples=total('samples'),binary=total('binary'),
                       coverage=round(100*total('binary')/total('samples'),2) if paired else None,
                       switches=total('switches'),common_frames=total('common_frames'),
                       common_switches=total('common_switches'),alerts=total('count'),
                       per_hour=round(3600*total('count')/seconds,2) if seconds else None,
                       tp=total('tp') if labelled else None,fp=total('fp') if labelled else None,
                       fn=total('fn') if labelled else None,controls=len(controls) if labelled else None,
                       control_alerts=sum(r['count'] for r in controls) if controls else None,
                       median_delay=round(median(delays),3) if delays else None)


def write(filename, rows):
    with (OUT / filename).open('w', newline='', encoding='utf-8-sig') as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def sources():
    """Link the public reference clips to IDs even if the recordings are stored elsewhere."""
    with Path('runs-v4/yaw.csv').open(encoding='utf-8-sig') as f:
        yaw = {r['person']:r for r in csv.DictReader(f) if r['hz']=='10' and r['label']=='Normal'}
    for p in sorted((OUT/'normal').glob('*.jsonl')):
        meta = yaw[p.stem]
        yield dict(dataset='YawDD', uid=p.stem, file=meta['file'], sha256=meta['sha256'])
    for p in sorted((OUT/'sddd').glob('*.jsonl')):
        meta = json.loads(p.with_suffix('.json').read_text())
        yield dict(dataset='SDDD', uid=p.stem, file=meta['name'], sha256=meta['sha256'])


def run():
    rows = [r for item in cases() for r in run_case(*item)]
    write('sources.csv',list(sources()))
    write('paired.csv', rows)
    stats = list(summary(rows))
    write('summary.csv', stats)
    print(*stats[0].keys())
    for line in stats:
        print(*line.values())


if __name__ == '__main__':
    run()

"""Evaluate the frozen predictions against an independently exported review."""
import csv
import json
from pathlib import Path
from evaluation import score
from extended_gaze import OUT, read, windows, write


def labels(entry,times):
    if entry['state'] not in ('done','open','unsure'):
        raise ValueError('Неизвестный статус проверки')
    if entry['state']!='done':
        return None
    start,stop=entry['first'],entry['stop']
    end=start
    truth=[]
    for a,b in entry['ranges']:
        if type(a) is not int or type(b) is not int or not end<=a<b<stop:
            raise ValueError('Некорректные границы или пересечение интервалов')
        if times[b]-times[a]>=2.0:
            truth.append((times[a]-times[start],times[b]-times[start]))
        end=b
    return truth


def compare(path):
    entries=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    mapping={(r['uid'],r['first'],r['stop']):r for r in entries}
    valid={(uid,a,b) for uid,(_, (a,b),_) in windows()}
    if len(entries)!=len(valid) or set(mapping)!=valid:
        raise ValueError('Проверка должна относиться к тем же 32 участкам без повторов.')
    rows=[]
    pts_path=OUT/'timestamps.json'
    pts=json.loads(pts_path.read_text()) if pts_path.exists() else {}
    with (OUT/'windows.csv').open(encoding='utf-8-sig') as f:
        for record in csv.DictReader(f):
            uid=record['uid']
            a,b=int(record['first']),int(record['stop'])
            entry=mapping[(uid,a,b)]
            times=({int(k):v for k,v in pts[uid].items()} if uid in pts else
                   {r['i']:r['t'] for r in read(uid,'native')})
            truth=labels(entry,times)
            if truth is None:
                continue
            seconds=float(record['seconds'])
            matched=score(truth,json.loads(record['predicted']),seconds)
            first=[(u,v,u) for u,v in json.loads(record['reference'])]
            agree=score(truth,first,seconds)
            rows.append(dict(uid=uid,first=a,stop=b,hz=record['hz'],method=record['method'],
                             seconds=seconds,preliminary=len(first),reviewed=len(truth),
                             agreed=agree['tp'],tp=matched['tp'],fp=matched['fp'],fn=matched['fn'],
                             reference=json.dumps(truth),matches=json.dumps(matched['pairs'])))
    if not rows:
        raise ValueError('Нет участков с отметкой «Готово».')
    write('reviewed.csv',rows)
    for hz in ('native','10'):
        for method in ('A','B'):
            items=[r for r in rows if r['hz']==hz and r['method']==method]
            print(hz,method,'участков',len(items),'секунд',round(sum(r['seconds'] for r in items),3),
                  {k:sum(r[k] for r in items) for k in ('preliminary','reviewed','agreed','tp','fp','fn')})
    return rows


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('file',type=Path)
    compare(parser.parse_args().file)

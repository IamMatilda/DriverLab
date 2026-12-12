"""Derived pilot tables. No models or video needed for this step."""
import csv,json,statistics
from pathlib import Path
from analysis_core import Engine,fit

ROOT=Path(__file__).resolve().parent
P=ROOT/'pilot'


def records(uid):
    return json.loads((P/(uid+'.json')).read_text(encoding='utf8'))


def export():
    with (ROOT.parent/'DriverMVT/intervals.csv').open(encoding='utf-8-sig') as src, (P/'windows.csv').open('w',encoding='utf-8-sig',newline='') as dst:
        table=csv.reader(src,delimiter=';');next(table)
        out=csv.writer(dst,delimiter=';')
        out.writerow(['id','начало','конец исключён','наблюдение','кадры','лицо','поза','взгляд','телефон 0.25','телефон 0.40','телефон 0.50'])
        for row in table:
            uid,a,b,tag=row[0],int(row[3]),int(row[4]),row[8]
            rr=[r for r in records(uid) if a<=r['i']<b]
            assert len(rr)==b-a and abs(rr[0]['t']-float(row[5]))<.0001
            out.writerow([uid,a,b,tag,len(rr),*[sum(bool(r[k]) for r in rr) for k in ['face','head','gaze']],
                          *[sum(any(p['score']>=threshold for p in r['phones']) for r in rr) for threshold in [.25,.4,.5]]])
    rr=[r for p in P.glob('*.json') if p.stem.isdigit() for r in records(p.stem)]
    print('Pilot:',len(rr),{k:sum(bool(r[k]) for r in rr) for k in ('face','head','gaze','mar','phones')},
          statistics.median(r['ms'] for r in rr))
    for f in (ROOT/'runs').glob('*.jsonl'):
        allrows=[json.loads(line) for line in f.read_text().splitlines()]
        rr=[r for r in allrows if 'i' in r]
        print(f.name,len(rr),statistics.median(r['ms'] for r in rr),sum(bool(r['phones']) for r in rr))
        for r in allrows:
            for e in r.get('events',[]):
                if e['alert'] is not None:print(e)


def comparison():
    rr=records('4376')
    sub=lambda a,b:[r for r in rr if a<=r['i']<b]
    engine=Engine({'forward':fit(sub(278,287)),'down':fit(sub(287,339))},enhanced=False)
    for r in rr:r.update(engine.measure(r))
    with (P/'gaze.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f,delimiter=';')
        out.writerow(['кадр','время','A','Б','телефон','доля q','связь'])
        for r in rr:
            b=r['active'].get('B',{})
            out.writerow([r['i'],r['t'],r['a'],r['b'],r['phone'],b.get('q'),b.get('target')])
    for a,b in [(278,287),(287,339),(339,344),(344,399),(399,421)]:
        print(a,b,[[sum(r[k]==z for r in sub(a,b)) for z in ('down','forward',None)] for k in ('a','b')])
    for event in [e for r in rr for e in r['events'] if e['kind']=='B' and e['observed']>.4]:print(event)
    return sub(278,421)


def figure(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig,ax=plt.subplots(figsize=(9,3.15))
    colors=['#e9edf0','#146353','#d89951']
    for i,r in enumerate(rows):
        frame=r['i']
        vals=[int(287<=frame<339 or 344<=frame<399)]
        vals+=[2 if r[key] is None else int(r[key]=='down') for key in ['a','b']]
        vals+=[int(r['phone'])]
        for j,v in enumerate(vals):
            ax.barh(3-j,1,left=frame,height=.69,color=colors[v],linewidth=0,antialiased=False)
    ax.set_yticks(range(4),['Телефон','Б. Голова и взгляд','А. Голова','Ручная оценка'],fontsize=11)
    for x in [287,339,344,399]:ax.axvline(x,color='#263a42',lw=.8,ls='--')
    ax.set_xticks([278,300,320,341,360,380,400,420])
    ax.set_xlabel('Номер кадра',fontsize=11)
    ax.spines[['top','left','right']].set_visible(False)
    ax.set_xlim(278,421)
    ax.tick_params(axis='y',length=0,pad=8)
    ax.legend(handles=[Patch(color=c,label=t) for c,t in zip(colors,['Признак отсутствует','Взгляд вниз или виден телефон','Нет оценки'])],
              loc='lower center',bbox_to_anchor=(.43,1.0),ncol=3,frameon=False,fontsize=10)
    fig.tight_layout()
    fig.savefig(P/'gaze.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    export()
    figure(comparison())

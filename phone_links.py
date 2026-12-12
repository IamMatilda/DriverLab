"""Pair each gaze window with the output of the two phone models."""
import csv
import json
import av
from analysis_core import Engine,fit
from gaze_study import data
from networks import phone_network
from pilot import DATA
from study_inputs import OUT
from vision import create_mesh,hand_context,phones


def run():
    model=phone_network('s')
    with create_mesh(hands=True) as hands,(OUT/'link.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['group','uid','start','model','frames_with_phone','candidates','linked',
                         'alert_count','linked_alerts','q_at_end','duration'])
        for group,uid,size,rr,forward,down,(a,b),positive in data():
            if size!='224':continue
            ref={'forward':fit([rr[i] for i in range(*forward)])}
            if down:ref['down']=fit([rr[i] for i in range(*down)])
            roi=(.35,0,1,1) if uid=='4262' else (0,0,1,1)
            preds={}
            with av.open(str(DATA/'Контроль'/(uid+'.mp4'))) as src:
                for i,fr in enumerate(src.decode(video=0)):
                    if i<a:continue
                    if i>b:break
                    rgb=fr.to_ndarray(format='rgb24')
                    preds[i]=phones(model,rgb,roi) if rr[i]['scene'] else []
                    hand_context(hands,rgb,preds[i])
            for name in ['n','s']:
                engine=Engine(ref,guarded=False)
                obs=[engine.measure(rr[i] if name=='n' else dict(rr[i],phones=preds[i])) for i in range(a,b+1)]
                events=[e for r in obs for e in r['events']]+engine.finish()
                events=[e for e in events if e['kind']=='B' and e['observed']>=.15]
                alarms=[e for e in events if e['alert'] is not None]
                writer.writerow([group,uid,a,name,sum(r['phone'] for r in obs[:-1]),len(events),
                                 sum(e['target']=='phone' for e in events),len(alarms),
                                 sum(e['target']=='phone' for e in alarms),
                                 [round(e['q'],3) if e['q'] is not None else None for e in alarms],
                                 [round(e['observed'],3) for e in alarms]])
            f.flush()
            print(group,uid,a,flush=True)


if __name__=='__main__':run()

"""Evaluate observable eye state on the six synthetic Simuletic DMS tracks."""
import csv
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
import cv2
import numpy as np
from analysis_core import Engine
from yawdd_study import MouthView
from extended_study import OUT


def run():
    OUT.mkdir(exist_ok=True)
    records = []
    view = MouthView()
    try:
        with ZipFile('../Simuletic.zip') as archive, patch('vision.phones',lambda *args: []), \
             patch('vision.gaze_angles',lambda *args: None):
            for name in sorted(archive.namelist()):
                if not name.endswith('.json'):
                    continue
                seq = json.loads(archive.read(name))['samples']
                engine = Engine()
                events = []
                frames = []
                for item in seq:
                    image = item['image']
                    path = 'Simuletic_DMS_Dataset/images/'+image
                    rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer(archive.read(path),np.uint8),1),cv2.COLOR_BGR2RGB)
                    m=view.measure(rgb)
                    t=item['timestamp']
                    result=engine.measure(dict(m,t=t))
                    events.extend(result['events'])
                    eye={True:'Closed',False:'Open',None:'Unknown'}[result['eye']]
                    frames.append(dict(track=Path(name).stem,image=image,t=t,
                                       truth=item['attributes']['eye_state'],predicted=eye,
                                       ear1=m['ear'][0],ear2=m['ear'][1],reason=m['reason']))
                events.extend(engine.finish())
                alarms=[e['alert'] for e in events if e['kind']=='eyes' and e['alert'] is not None]
                print(Path(name).stem,alarms,''.join(r['predicted'][0] for r in frames))
                for r in frames:
                    r['alarm']=int(r['t'] in alarms)
                records.extend(frames)
    finally:
        view.close()
    with (OUT/'simuletic.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    run()

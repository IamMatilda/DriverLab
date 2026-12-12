"""Run after setup. Decode once, then time exactly the same RGB frames."""
from pathlib import Path
import os, time, av, csv
import numpy as np
from networks import load_models
from vision import Vision
from pilot import DATA

def benchmark():
    frames=[]
    with av.open(str(DATA/'Контроль'/'602.mp4')) as video:
        for i,fr in enumerate(video.decode(video=0)):
            if i<100 or 450<=i<550:
                frames.append((i,fr.to_ndarray(format='rgb24')))
            if i>=549:break
    with Path('runs-v2/speed.csv').open('w',newline='') as out:
        wr=csv.writer(out)
        wr.writerow(['provider','frame','ms'])
        for device in ('auto','cpu'):
            os.environ['DRIVERLAB_DEVICE']=device
            v=Vision(load_models())
            times=[]
            try:
                for i,rgb in frames[:10]+frames[-10:]:
                    v.measure(rgb)
                for i,rgb in frames:
                    t=time.perf_counter()
                    v.measure(rgb)
                    times.append((time.perf_counter()-t)*1000)
                    wr.writerow([v.provider,i,round(times[-1],4)])
                print(v.provider,len(times),np.percentile(times,[50,90]),1000/np.mean(times),flush=True)
            finally:
                v.close()
                del v

if __name__=='__main__':
    Path('runs-v2').mkdir(exist_ok=True)
    benchmark()

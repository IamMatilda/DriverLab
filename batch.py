"""Local command line replay. Same code and default calibration as the file panel."""
import argparse,json,time
from pathlib import Path
from service import analyze_file,app,Vision,load_models,ROOT,DATA,table


def run(src,dest):
    dest.mkdir(exist_ok=True,parents=True)
    total=0
    start=time.perf_counter()
    outfile=dest/(src.stem+'.jsonl')
    with outfile.open('x',encoding='utf8') as out,src.open('rb') as f:
        for encoded in analyze_file(f,2.,0.,(0,0,1,1),None,False):
            r=json.loads(encoded)
            r.pop('jpg',None)
            total+=int('i' in r)
            print(json.dumps(r,separators=(',',':')),file=out)
    print(src.name,total,round(time.perf_counter()-start,2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'runs')
    parser.add_argument('inputs',nargs='*')
    args=parser.parse_args()
    app.state.detector=Vision(load_models())
    try:
        for arg in args.inputs or ['4376','492']:
            src=next(DATA.rglob(next(r[2] for r in table('catalog.csv') if r[0]==arg))) if arg.isdecimal() else Path(arg)
            run(src,args.out)
    finally:
        app.state.detector.close()

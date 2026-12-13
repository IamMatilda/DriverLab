"""Check streamed gzip/tar files and keep selected RGB streams in a local cache."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import threading
import time

SOURCE = Path('../dataset')
CACHE = Path(tempfile.gettempdir())/'DriverLab-DMD-20261213'
OUT = Path('runs-v8')
DEV = {1, 6, 13, 23}
LOCK = threading.Lock()
CHUNK = 1024*1024


def archive_id(p):
    return int(p.name.split('-')[-1].split('.')[0])


def copy_member(f, dest, length):
    tmp = dest.with_suffix('.partial')
    with tmp.open('wb') as out:
        shutil.copyfileobj(f, out, CHUNK)
    if tmp.stat().st_size != length:
        raise ValueError('truncated '+dest.name)
    tmp.replace(dest)


def read_archive(path):
    uid = archive_id(path)
    manifest = CACHE/f'{uid}.index.json'
    if manifest.exists():
        old = json.loads(manifest.read_bytes())
        if old['bytes']==path.stat().st_size and old['mtime']==path.stat().st_mtime_ns:
            needed={f'{uid}-s2-{kind}.mp4' for kind in ('face','body')} | {f'{uid}-s2.json'}
            if uid in (1,6):
                needed.add(f'{uid}-s2-mosaic.avi')
            if needed.issubset(old['saved']) and all((CACHE/name).exists() for name in old['saved']):
                return old
    seen = []
    saved = []
    takes = {}
    start = time.time()
    with gzip.open(path,'rb') as gz:
        with tarfile.open(fileobj=gz, mode='r|', bufsize=CHUNK) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name.split('/')[-1]
                seen.append([member.name,member.size])
                m = re.fullmatch(r'g[A-Z]_(\d+)_(s\d+)_.*_rgb_(face\.mp4|body\.mp4|ann_distraction\.json|mosaic\.avi)',name)
                if not m or int(m[1])!=uid:
                    continue
                session,kind = m[2],m[3]
                prefix = name.rsplit('_rgb_',1)[0]
                take = takes.setdefault(session, [])
                if prefix not in take:
                    take.append(prefix)
                if take[0]!=prefix:
                    if kind!='ann_distraction.json':
                        continue
                    session = session+'-repeat'+str(take.index(prefix))
                if kind == 'ann_distraction.json':
                    dest = CACHE/f'{uid}-{session}.json'
                elif session=='s2' and kind in ('face.mp4','body.mp4'):
                    dest = CACHE/f'{uid}-{session}-{kind}'
                elif session=='s2' and uid in (1,6) and kind=='mosaic.avi':
                    dest = CACHE/f'{uid}-{session}-{kind}'
                else:
                    continue
                if dest.name in saved:
                    raise ValueError('duplicate '+dest.name)
                with LOCK:
                    if shutil.disk_usage(CACHE).free < member.size+10*1024**3:
                        raise OSError('Мало места для временных файлов DMD. Требуется около 26 ГБ и резерв 10 ГБ.')
                copy_member(tar.extractfile(member),dest,member.size)
                saved.append(dest.name)
                print(uid,dest.name,member.size,round(time.time()-start,1),flush=True)
        # Consume padding and the gzip trailer, including the CRC-32.
        while gz.read(CHUNK):
            pass
    meta=dict(uid=uid,archive=path.name,bytes=path.stat().st_size,mtime=path.stat().st_mtime_ns,takes=takes,
              members=seen,saved=saved)
    manifest.write_text(json.dumps(meta))
    print('CRC OK',uid,len(seen),round(time.time()-start,1),flush=True)
    return meta


def main():
    CACHE.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    paths=sorted(SOURCE.glob('dmd-dataset-distraction-*.tar.gz'),
                 key=lambda p:(archive_id(p) not in DEV,archive_id(p)))
    if not paths:
        raise FileNotFoundError(SOURCE)
    with ThreadPoolExecutor(3) as pool:
        results=list(pool.map(read_archive,paths))
    (OUT/'archives.json').write_text(json.dumps([
        dict(file=r['archive'],bytes=r['bytes'],entries=len(r['members']),uid=r['uid'],
             group='dev' if r['uid'] in DEV else 'check',gzip_crc=True) for r in results],indent=2))


if __name__=='__main__':
    main()

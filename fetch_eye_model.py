"""Fetch the public Open Model Zoo ONNX weights and verify before replacement."""
from hashlib import sha256
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

from networks import ROOT, WEIGHTS

URL = ('https://storage.openvinotoolkit.org/repositories/open_model_zoo/'
       'public/2022.1/open-closed-eye-0001/open_closed_eye.onnx')
SIZE = 46164


def fetch():
    path = ROOT/'models/open_closed_eye.onnx'
    expected = WEIGHTS[path.name]
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == expected:
        return path
    data = bytearray()
    for start in range(0, SIZE, 14000):
        end = min(start + 14000, SIZE) - 1
        request = Request(f'{URL}?part={start}',headers={'Range':f'bytes={start}-{end}'})
        with urlopen(request, timeout=25) as response:
            if response.status == 200:
                data = response.read(SIZE+1)
                break
            if response.headers.get('Content-Range') != f'bytes {start}-{end}/{SIZE}':
                raise ValueError('Unexpected model range')
            data.extend(response.read(end-start+1))
    if len(data)!=SIZE or sha256(data).hexdigest()!=expected:
        raise ValueError('Unexpected model length or SHA-256')
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)
    return path


if __name__ == '__main__':
    print(fetch().name)

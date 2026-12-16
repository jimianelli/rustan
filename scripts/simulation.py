"""Paired repeated sampling. Run after simulate.R, from the repository root."""
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import tempfile
import sys
import sample

ROOT = Path.cwd()
BASE = ROOT/'build/sim'
sample.RUST = str(ROOT/sample.RUST)

def one(job):
    model,i = job
    folder = BASE/model
    final = folder/f'{i}.done'
    if final.exists():
        return
    data = json.loads((ROOT/f'data/{model}.json').read_text())
    sim = json.loads((folder/f'{i}.json').read_text())
    key = 'y' if model=='car' else 'growth'
    data[key] = sim[key]
    with tempfile.TemporaryDirectory(dir=BASE) as tmp:
        os.chdir(tmp)
        try:
            Path('build').mkdir()
            Path('data').mkdir()
            Path('build',model).symlink_to(ROOT/'build'/model)
            Path('data',model+'.json').write_text(json.dumps(data))
            runs = []
            methods = list(sample.METHODS)
            with open(folder/f'{i}.csv','wb') as compact:
                for c,start in enumerate(sim['starts'],1):
                    Path(f'build/{model}-init-{c}.json').write_text(json.dumps(dict(q=start)))
                    hashes = {}
                    offset = (i+c-2)%len(methods)
                    for method in methods[offset:]+methods[:offset]:
                        seed = 500000+10000*(model=='neighbor')+4*i+c
                        timing = sample.sample(model,method,c,seed)
                        file = Path(f'build/{model}-{method}-{c}.csv')
                        raw = file.read_bytes()
                        hashes[method] = hashlib.sha256(raw).hexdigest()
                        runs.append(timing+[hashes[method]])
                        if method=='dense':
                            continue
                        # Keep global effects and diagnostics. Drop latent cell columns.
                        n = 11 if model=='car' else 13
                        prefix = f'{method},{c},'.encode()
                        for line in raw.splitlines():
                            if not line or line.startswith((b'#',b'lp__')):
                                continue
                            compact.write(prefix+b','.join(line.split(b',',n)[:n])+b'\n')
                    assert hashes['dense']==hashes['sparse']
            final.write_text(json.dumps(runs))
        finally:
            os.chdir(ROOT)
    return f'{model} {i}'

if __name__=='__main__':
    with futures.ProcessPoolExecutor(int(sys.argv[1])) as pool:
        jobs = [(m,i) for i in range(1,int(sys.argv[2])+1) for m in ('car','neighbor')]
        for result in pool.map(one,jobs):
            if result:
                print('DONE',result,flush=True)

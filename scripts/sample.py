"""Serial, paired NUTS runs. Invoke from the repository root after check.R."""
import csv
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import time

RUST = 'target/release/rustan'
WARM, KEEP, DELTA = 1000, 1500, 0.9
LOCAL = os.environ.get('FISHERIES_NUTS')
METHODS = {'dense': 'nuts', 'sparse': 'nuts', 'stan': 'stan'}
if LOCAL:
    METHODS['fisheries'] = 'local'


def sample(model, method, chain, seed):
    suffix = f'{model}-{method}-{chain}'
    initial = f'build/{model}-init-{chain}.json'
    log = Path(f'build/{suffix}.log')
    draws = Path(f'build/{suffix}.csv')
    if method == 'stan':
        argv = [f'build/{model}', 'sample', f'num_samples={KEEP}', f'num_warmup={WARM}',
                'adapt', f'delta={DELTA}', 'algorithm=hmc', 'engine=nuts', 'max_depth=10',
                'metric=diag_e', 'data', f'file=data/{model}.json', f'init={initial}',
                'random', f'seed={seed}', 'output', f'file={draws}', 'sig_figs=17', 'refresh=0']
    else:
        layout = 'dense' if method == 'dense' else 'sparse'
        argv = [RUST, METHODS[method], model, layout, initial, str(seed),
                str(WARM), str(KEEP), str(DELTA)]
    start = time.perf_counter()
    with log.open('w') as errors:
        if method == 'stan':
            subprocess.run(argv, check=True, stdout=errors, stderr=subprocess.STDOUT)
        else:
            with draws.open('w') as output:
                subprocess.run(argv, check=True, stdout=output, stderr=errors)
    elapsed = time.perf_counter() - start
    if method == 'stan' and 'seconds (Total)' not in log.read_text():
        raise RuntimeError(f'Incomplete Stan output for {suffix}')
    with draws.open() as fd:
        if sum(1 for line in fd if line.strip() and not line.startswith('#')) != KEEP + 1:
            raise RuntimeError(f'Wrong number of draws for {suffix}')
    print(f'{suffix:25s} {elapsed:.4f} seconds', flush=True)
    return [model, method, chain, seed, WARM, KEEP, DELTA, elapsed]


def benchmark(model):
    for block in range(1, 10):
        for layout in (['dense', 'sparse'] if block % 2 else ['sparse', 'dense']):
            argv = [RUST, 'bench', model, layout, f'build/{model}-check.json']
            yield [model, block, layout, float(subprocess.check_output(argv))]


def save(name, columns, rows):
    with Path(f'results/{name}.csv').open('w', newline='') as fd:
        writer = csv.writer(fd, lineterminator='\n')
        writer.writerow(columns.split())
        writer.writerows(rows)


def main():
    times, micro = [], []
    for model in ('car', 'neighbor'):
        micro.extend(benchmark(model))
        methods = list(METHODS)
        for chain, seed in enumerate((55891, 32567, 90071, 19001), 1):
            for method in methods:
                times.append(sample(model, method, chain, seed))
            methods = methods[1:] + methods[:1]
            # Within Rust both layouts add terms in exactly the same order.
            paths = [Path(f'build/{model}-{m}-{chain}.csv') for m in ('dense', 'sparse')]
            if paths[0].read_bytes() != paths[1].read_bytes():
                raise RuntimeError(f'Dense/sparse trajectories differ in {model} chain {chain}')
    save('runs', 'model method chain seed warmup draws delta seconds', times)
    save('gradient-times', 'model block layout microseconds', micro)
    cpu = platform.machine()
    if platform.system() == 'Darwin':
        name = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True, capture_output=True)
        cpu = name.stdout.strip() or cpu
    version = subprocess.check_output(['rustc', '--version'], text=True).strip()
    stan = subprocess.check_output([Path(os.environ['CMDSTAN']) / 'bin/stanc', '--version'], text=True).strip()
    sha = hashlib.sha256(Path(LOCAL).read_bytes()).hexdigest() if LOCAL else 'omitted'
    save('environment', 'cpu system rust stanc local_kernel_sha256',
         [[cpu, platform.system() + ' ' + platform.release(), version, stan, sha]])


if __name__ == '__main__':
    main()

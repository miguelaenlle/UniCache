#!/usr/bin/env python3
"""Resume collection checkpoints; bound retries to known GPU startup failures."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo', type=Path, required=True)
p.add_argument('--workdir', type=Path, required=True)
p.add_argument('--gpu', type=int, required=True)
p.add_argument('--min-free-mib', type=int, default=24576)
p.add_argument('--roles', nargs='+', default=['fit', 'ipc', 'heldout-grid', 'heldout-load', 'fit-admission', 'reference'])
a = p.parse_args()
a.repo = a.repo.resolve(); a.workdir = a.workdir.resolve()
status = a.workdir / 'resume-status.txt'

def report(text):
    with status.open('a') as f:
        f.write(time.strftime('%Y-%m-%dT%H:%M:%S') + ' ' + text + '\n')


def archive_startup_failure():
    gpu_root = a.workdir/'gpu'
    gpu_root.mkdir(exist_ok=True)
    for d in sorted(gpu_root.iterdir()):
        if not d.is_dir() or (d/'validated.json').exists():
            continue
        log = (d/'run.log').read_text() if (d/'run.log').exists() else ''
        startup_error = ('Error in memory profiling' in log or 'CUDA out of memory' in log)
        if not startup_error or 'Initialized Engine successfully' in log:
            raise RuntimeError(f'Requires inspection; not a known startup-only failure: {d}')
        archived = a.workdir/'startup-failures'/f'{d.name}-{time.time_ns()}'
        archived.parent.mkdir(exist_ok=True)
        shutil.move(str(d), str(archived))
        report('preserved failed startup ' + str(archived))


env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
monitor_log = (a.workdir/'gpu-monitor-resume.csv').open('a')
monitor = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,index,uuid,memory.used,memory.free,utilization.gpu',
                            '--format=csv', '-l', '10'], stdout=monitor_log, stderr=subprocess.STDOUT)
try:
    for attempt in range(3):
        archive_startup_failure()
        deadline = time.monotonic() + 3600
        while True:
            free = int(subprocess.check_output(['nvidia-smi', '-i', str(a.gpu),
                       '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
            if free >= a.min_free_mib:
                break
            report(f'waiting for GPU {a.gpu}: {free} MiB free, need {a.min_free_mib}')
            if time.monotonic() >= deadline:
                raise RuntimeError('GPU memory wait exceeded one hour; no replay started')
            time.sleep(30)
        report(f'running attempt {attempt+1}, GPU {a.gpu}, {free} MiB free')
        with (a.workdir/'resume.log').open('a') as log:
            rc = subprocess.call([sys.executable, str(a.repo/'scripts/aic_timing/a100_calibration.py'),
                  'run', '--repo', str(a.repo), '--workdir', str(a.workdir), '--mode', 'gpu',
                  '--roles', *a.roles], cwd=a.repo, env=env,
                  stdout=log, stderr=subprocess.STDOUT)
        if rc == 0:
            report('collection completed successfully')
            break
        report(f'runner exit {rc}; inspect startup classification before retry')
    else:
        raise RuntimeError('Three startup attempts failed; collection incomplete')
except BaseException as e:
    report('stopped: ' + str(e))
    raise
finally:
    monitor.terminate()
    monitor.wait()
    monitor_log.close()

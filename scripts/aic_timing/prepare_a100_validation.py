#!/usr/bin/env python3
"""Freeze a fresh shared-GPU validation sweep with independent seeds and rates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.aic_timing.a100_calibration import prepare, digest

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--repo', type=Path, required=True)
p.add_argument('--workdir', type=Path, required=True)
p.add_argument('--calibration', type=Path, required=True)
a = p.parse_args()
a.repo = a.repo.resolve(); a.workdir = a.workdir.resolve()
prepare(SimpleNamespace(repo=a.repo, workdir=a.workdir, seed=9500, rates=[4, 16]))
plan = json.loads((a.workdir/'plan.json').read_text())
byname = {j['name']: j for j in plan['jobs']}
grid = a.workdir/'inputs/grid-r0.jsonl'
records = [json.loads(l) for l in grid.read_text().splitlines()]

def subset(name, selected, multiply_response=1):
    frozen = {}
    for record in selected:
        for sid, session in record.items():
            frozen[sid] = float(len(frozen)*2) if name == 'admission-fit' else 0.0
            turn = session['turn_1']
            turn['response_ids'] *= multiply_response
            turn['response_text'] *= multiply_response
    path = a.workdir/'inputs'/f'{name}.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in selected))
    template = yaml.safe_load((a.workdir/'inputs/grid-r0.yaml').read_text())
    task = template['tasks'][0]
    task.update(name=name, data_path=path.name, frozen_arrivals=frozen, max_record=len(selected))
    (a.workdir/'inputs'/f'{name}.yaml').write_text(yaml.safe_dump(template))
    return f'inputs/{name}.yaml'

# Separate cost-fitting requests; their step times do not validate the model.
admission = subset('admission-fit', json.loads(json.dumps(records[:24])))
probe = subset('reference-probe', json.loads(json.dumps(records[-16:])), 4)
probe_job = lambda name: dict(name=name, config=probe, blocks=4096, policy='LRU', role='reference')
byname['grid-r0']['role'] = 'heldout-grid'
plan['jobs'] = [probe_job('probe-before'),
    dict(name='admission-fit', config=admission, blocks=4096, policy='LRU', role='fit-admission'),
    byname['grid-r0'], byname['ipc-r0-lru'], byname['ipc-r0-worker-lru'], byname['load-rps4'],
    byname['ipc-r1-worker-lru'], byname['ipc-r1-lru'], byname['load-rps16'],
    byname['ipc-r2-lru'], byname['ipc-r2-worker-lru'], probe_job('probe-after')]
plan.update(instrument=True, validation_status='not yet measured',
            frozen_calibration_sha256=digest(a.calibration),
            fitting_rule='Shape coefficients frozen before collection. Fit admission on fit-admission only; estimate RPC on IPC jobs only. Fresh grid/load remain held out.',
            conditions='shared A100; repeated reference probes; alternating paired policy controls; no exclusivity assumption')
plan['input_sha256'] = {f.name: digest(f) for f in sorted((a.workdir/'inputs').iterdir())}
(a.workdir/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps({'fresh_jobs':len(plan['jobs']), 'seed':9500, 'rps':[4,16],
                  'frozen_calibration_sha256':plan['frozen_calibration_sha256']}))

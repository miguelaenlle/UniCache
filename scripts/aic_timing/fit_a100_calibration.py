#!/usr/bin/env python3
"""Fit synthetic-only A100 calibration; report independent held-out grid/load error.

No T1/T2/T3 replay can be used for fitting. The plan explicitly assigns roles.
IPC correction requires matched phase/batch/eviction shapes in paired native and
worker LRU runs. Training and held-out repeated grids have different token seeds.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vllm.simulator.step_timing import AicStepTiming, fpm_from_counts

COUNTS = ['num_prefill', 'prefill_new_tokens', 'prefill_cached_tokens',
          'num_decode', 'decode_kv_tokens']


def read_steps(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'No steps: {path}')
    return rows


def error_metrics(pred, true):
    true, pred = np.asarray(true), np.asarray(pred)
    ape = np.abs(pred - true) / np.maximum(true, 1e-9)
    return dict(rows=len(true), median_ape=float(np.median(ape)),
                p90_ape=float(np.percentile(ape, 90)), mean_bias_ms=float((pred-true).mean()),
                true_total_ms=float(true.sum()), predicted_total_ms=float(pred.sum()))


def fit_phase(x, y):
    # Nonnegative slope and intercept prevent negative step times or a backwards slope.
    return nnls(np.column_stack([x, np.ones(len(x))]), y)[0]


def matched_pair(native, worker):
    keys = ['phase', *COUNTS, 'evictions', 'num_waiting']
    return len(native) == len(worker) and all(
        all(a.get(k) == b.get(k) for k in keys) for a, b in zip(native, worker))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workdir', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads((a.workdir/'plan.json').read_text())
    timing = AicStepTiming(a.model, 'a100_sxm')
    cache = {}

    def raw(row):
        shape = tuple(int(float(row[k])) for k in COUNTS)
        if shape not in cache:
            cache[shape] = timing.raw_ms_fpm(fpm_from_counts(**dict(zip(COUNTS, shape))))
        return cache[shape]

    jobs = {}
    for job in plan['jobs']:
        if job['role'] == 'heldout-trace':
            continue
        d = a.workdir/'gpu'/job['name']
        if not (d/'validated.json').exists():
            raise ValueError(f'Missing validated synthetic run: {d}')
        jobs[job['name']] = (job, read_steps(d/'steps.csv'))
    cal = dict(scale={}, overhead_ms={}, cpu_scale={'prefill': 0.0, 'decode': 0.0},
               policy_call_ms=0.0, policy_cpu_scale=0.0,
               fit=dict(source='synthetic-only; traces excluded', conditions=plan['conditions'],
                        plan_sha256=hashlib.sha256((a.workdir/'plan.json').read_bytes()).hexdigest(),
                        system='a100_sxm', model=a.model, phases={}, heldout={}, ipc={}))
    cal['fit']['measurement_context'] = {
        name: json.loads((a.workdir/'gpu'/name/'measurement-context.json').read_text())
        if (a.workdir/'gpu'/name/'measurement-context.json').exists() else {'device': 'not recorded'}
        for name in jobs}
    cal['fit']['continuation'] = plan.get('continuation')
    for phase in ['prefill', 'decode']:
        train = [r for job, rows in jobs.values() if job['role'] == 'fit'
                 for r in rows if r['phase'] == phase]
        if len(train) < 2:
            raise ValueError('Too few training rows: ' + phase)
        x = np.array([raw(r) for r in train])
        y = np.array([float(r['measured_ms']) for r in train])
        scale, overhead = fit_phase(x, y)
        cal['scale'][phase], cal['overhead_ms'][phase] = float(scale), float(overhead)
        cal['fit']['phases'][phase] = dict(training_error=error_metrics(scale*x+overhead, y),
                                         raw_training_error=error_metrics(x, y),
                                         raw_ms_range=[float(x.min()), float(x.max())])
    ipc = []
    for rep in range(3):
        _, n = jobs[f'ipc-r{rep}-lru']
        _, w = jobs[f'ipc-r{rep}-worker-lru']
        calls = sum(float(r.get('policy_calls') or 0) for r in w)
        delta = sum(float(r['measured_ms']) for r in w)-sum(float(r['measured_ms']) for r in n)
        # End-to-end hit accounting also must agree. No fitted trace policy is involved.
        def hit(name):
            paths = list((a.workdir/'gpu'/name).glob('*/summary.json'))
            if len(paths) != 1:
                raise ValueError('Expected one summary')
            return json.loads(paths[0].read_text())['hit_rate_summary']['global_hit_tokens_num']
        ok = matched_pair(n, w) and hit(f'ipc-r{rep}-lru') == hit(f'ipc-r{rep}-worker-lru') and calls > 0
        ipc.append(dict(rep=rep, matched=ok, calls=calls, delta_ms=delta,
                        per_call_ms=delta/calls if ok else None))
    estimates = [r['per_call_ms'] for r in ipc if r['matched']]
    cal['fit']['ipc'] = dict(pairs=ipc, identifiable=len(estimates) == 3 and min(estimates) > 0,
                            note='Includes worker computation and communication; do not also charge worker CPU.')
    if cal['fit']['ipc']['identifiable']:
        cal['policy_call_ms'] = float(statistics.median(estimates))
    else:
        cal['fit']['ipc']['warning'] = 'Policy cost unresolved; do not treat zero placeholder as calibrated.'
    for name, (job, rows) in jobs.items():
        if job['role'] not in ['heldout-grid', 'heldout-load']:
            continue
        report = {}
        for phase in ['prefill', 'decode']:
            rs = [r for r in rows if r['phase'] == phase]
            if not rs:
                continue
            x = np.array([raw(r) for r in rs]); y = [float(r['measured_ms']) for r in rs]
            pred = cal['scale'][phase]*x+cal['overhead_ms'][phase]
            report[phase] = dict(raw=error_metrics(x, y), calibrated=error_metrics(pred, y))
        cal['fit']['heldout'][name] = report
    cal['fit']['limitations'] = [
        'Shared GPU: contention is not separated from execution costs.',
        'Charges whole engine.step wall time, including native engine CPU, once; no extra cpu_scale.',
        'Does not measure request admission outside engine.step; trace validation required.',
        'IPC correction estimates reference LRU worker cost, not arbitrary policy computation.',
        'Held-out repeated grid tests token/repetition generalization; load cases test changed batch mixtures.']
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cal, indent=2)+'\n')
    print(json.dumps(cal, indent=2))


if __name__ == '__main__':
    main()

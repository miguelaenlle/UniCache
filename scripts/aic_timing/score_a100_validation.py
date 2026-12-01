#!/usr/bin/env python3
"""Score frozen shape coefficients; fit ONLY separately labeled admission costs.

Fresh grid/load outcomes never enter coefficient fitting. Reference RPC costs
are measured directly, with their across-run spread reported separately.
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
from scripts.aic_timing.refine_a100_calibration import read, predict, FEATURES
from scripts.aic_timing.fit_a100_calibration import error_metrics


def fit_admission(rows):
    groups = {}
    for r in rows:
        if not r['prompt_tokens']:
            raise ValueError('Missing admission token count')
        groups.setdefault(int(r['prompt_tokens']), []).append(float(r['measured_ms']))
    if len(groups) < 3:
        raise ValueError('Too few admission shapes')
    lengths = sorted(groups)
    y = np.asarray([statistics.median(groups[n]) for n in lengths])
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('Invalid admission timing')
    X = np.asarray([[1, n/1000] for n in lengths]); w = 1/y
    coef = nnls(X*w[:, None], y*w)[0]
    return dict(const=float(coef[0]), per_1k=float(coef[1])), {
        str(n): dict(samples=len(groups[n]), median_ms=float(statistics.median(groups[n]))) for n in lengths}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workdir', type=Path, required=True)
    p.add_argument('--frozen', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads((a.workdir/'plan.json').read_text())
    frozen_sha = hashlib.sha256(a.frozen.read_bytes()).hexdigest()
    if frozen_sha != plan['frozen_calibration_sha256']:
        raise ValueError('Frozen calibration hash changed')
    cal = json.loads(a.frozen.read_text())
    report = dict(frozen_sha256=frozen_sha, source_workdir=str(a.workdir),
                  step_checks={}, admission_checks={}, direct_rpc={}, probes={})
    costs = []
    for job in plan['jobs']:
        d = a.workdir/'gpu'/job['name']
        if not (d/'validated.json').exists():
            raise ValueError('Fresh job incomplete: '+job['name'])
        if job['role'] == 'fit-admission':
            cal['request_ms'], report['admission_fit'] = fit_admission(read(d/'admission.csv'))
            continue
        if job['role'] in ['heldout-grid', 'heldout-load', 'reference']:
            phases = {}
            for ph in FEATURES:
                rows = [r for r in read(d/'steps.csv') if r['phase']==ph]
                if rows:
                    phases[ph] = error_metrics(predict(cal['linear'][ph], rows),
                                               [float(r['measured_ms']) for r in rows])
            report['step_checks'][job['name']] = phases
            if job['role'] == 'reference':
                report['probes'][job['name']] = phases
        if job['policy'] == 'worker-LRU':
            rpc = json.loads((d/'rpc-timing.json').read_text())['runtime']
            if rpc['calls'] <= 0:
                raise ValueError('Missing runtime RPC measurements')
            ms = rpc['wall_ms']/rpc['calls']
            costs.append(ms)
            report['direct_rpc'][job['name']] = dict(rpc, mean_ms=ms)
    if not cal.get('request_ms'):
        raise ValueError('Missing separate admission fit')
    for job in plan['jobs']:
        if job['role'] not in ['heldout-grid','heldout-load']:
            continue
        rows = read(a.workdir/'gpu'/job['name']/'admission.csv')
        if any(not r['prompt_tokens'] for r in rows):
            raise ValueError('Missing held-out admission lengths')
        pred = [cal['request_ms']['const']+cal['request_ms']['per_1k']*int(r['prompt_tokens'])/1000 for r in rows]
        report['admission_checks'][job['name']] = error_metrics(pred, [float(r['measured_ms']) for r in rows])
    if len(costs) != 3:
        raise ValueError('Expected three direct RPC controls')
    cal['policy_call_ms'] = float(statistics.median(costs))
    cal['policy_cpu_scale'] = 0.0
    report['rpc_ms_range'] = [min(costs), max(costs)]
    cal['fit']['fresh_validation'] = report
    cal['fit']['status'] = 'fresh synthetic scored; end-to-end trace validation pending'
    cal['fit']['policy_cost'] = 'direct reference-LRU runtime RPC mean; median across three runs; arbitrary policy compute uncalibrated'
    cal['fit']['policy_call_ms_range'] = report['rpc_ms_range']
    cal['fit']['admission_rule'] = 'fit-admission only; no held-out grid/load costs fitted'
    for path, obj in [(a.out, cal), (a.report, report)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2)+'\n')
    print(json.dumps(dict(request_ms=cal['request_ms'], policy_call_ms=cal['policy_call_ms'],
                          rpc_ms_range=report['rpc_ms_range'],
                          step_checks=report['step_checks']), indent=2))


if __name__ == '__main__':
    main()

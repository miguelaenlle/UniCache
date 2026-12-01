#!/usr/bin/env python3
"""Fit a nonnegative shape model on existing synthetic DEVELOPMENT measurements.

The previous load checks are now development data. No trace or fresh sweep is
used for fitting. Output uses the simulator's existing Calibration.linear API.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.aic_timing.fit_a100_calibration import error_metrics
from vllm.simulator.step_timing import Calibration, StepBatch

FEATURES = {'prefill': ['const', 'per_prompt', 'per_1k_new', 'per_1k_cached'],
            'decode': ['const', 'per_seq', 'per_1k_kv']}
DEVELOPMENT = ['grid-r0', 'grid-r1', 'load-rps2', 'load-rps8', 'load-rps32']


def features(row):
    if row['phase'] == 'prefill':
        return [1., float(row['num_prefill']), float(row['prefill_new_tokens'])/1000,
                float(row['prefill_cached_tokens'])/1000]
    return [1., float(row['num_decode']), float(row['decode_kv_tokens'])/1000]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def predict(linear, rows):
    coefs = [linear[k] for k in FEATURES[rows[0]['phase']]]
    # einsum also avoids unnecessarily dispatching tiny matrices to BLAS.
    return np.einsum('ij,j->i', np.asarray([features(r) for r in rows]), coefs)


def shape_fit(groups, phase):
    xs, ys, weights = [], [], []
    for group in groups:
        rows = [r for r in group if r['phase'] == phase]
        for r in rows:
            y = float(r['measured_ms'])
            if not np.isfinite(y) or y <= 0:
                raise ValueError('Invalid measured time')
            xs.append(features(r)); ys.append(y)
            # Equal total influence per run, relative rather than absolute error.
            weights.append(1/y/len(rows)**0.5)
    X, y, w = np.asarray(xs), np.asarray(ys), np.asarray(weights)
    coef = nnls(X*w[:, None], y*w)[0]
    if not np.isfinite(coef).all() or (coef < 0).any():
        raise ValueError('Nonphysical fit')
    return dict(zip(FEATURES[phase], map(float, coef)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workdir', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads((a.workdir/'plan.json').read_text())
    jobs = {j['name']: j for j in plan['jobs']}
    data = {}
    for name in DEVELOPMENT + ['grid-r2', 'bridge-grid-r0-gpu6']:
        if jobs[name]['role'] == 'heldout-trace':
            raise ValueError('Trace leakage')
        d = a.workdir/'gpu'/name
        if not (d/'validated.json').exists():
            raise ValueError('Incomplete development run')
        data[name] = read(d/'steps.csv')
    baseline = json.loads(a.baseline.read_text())
    cal = json.loads(a.baseline.read_text())
    cal['linear'] = {ph: shape_fit([data[n] for n in DEVELOPMENT], ph) for ph in FEATURES}
    cal['request_ms'] = {}
    cal['fit'] = dict(status='development model; fresh validation pending',
                      source='synthetic-only; previous load checks repurposed as development',
                      development_runs=DEVELOPMENT, trace_data_used=False,
                      baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),
                      weighting='nonnegative relative least squares, equal run influence',
                      policy_cost='Inherited v1 provisional median; not yet validated',
                      policy_call_ms_range=[0.056926894505857126, 0.3587439524746395],
                      notes=['No GPU exclusivity assumed.',
                             'Admission cost remains unmeasured until instrumented sweep completes.',
                             'Per-run residual ranges below describe observed spread, not confidence bounds.'],
                      checks={}, observed_spread={})
    # Report each already-observed case as development evidence, never a fresh holdout.
    for name, allrows in data.items():
        report = {}
        for ph in FEATURES:
            rows = [r for r in allrows if r['phase'] == ph]
            y = [float(r['measured_ms']) for r in rows]
            pred = predict(cal['linear'][ph], rows)
            report[ph] = error_metrics(pred, y)
        cal['fit']['checks'][name] = report
    for ph in FEATURES:
        ratios = []
        for name, rows in data.items():
            rs = [r for r in rows if r['phase'] == ph]
            pred = predict(cal['linear'][ph], rs)
            ratios.append(float(np.median(np.asarray([float(r['measured_ms']) for r in rs])/pred)))
        cal['fit']['observed_spread'][ph] = dict(per_run_median_ratios=ratios,
                                               min=min(ratios), max=max(ratios))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(cal, indent=2)+'\n')
    lines = ['case,phase,median_ape_pct,p90_ape_pct,bias_ms']
    for name, report in cal['fit']['checks'].items():
        for ph, m in report.items():
            lines.append(f"{name},{ph},{m['median_ape']*100:.4f},{m['p90_ape']*100:.4f},{m['mean_bias_ms']:.4f}")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text('\n'.join(lines)+'\n')
    print(json.dumps({'linear': cal['linear'], 'spread': cal['fit']['observed_spread'],
                      'out': str(a.out), 'sha256': hashlib.sha256(a.out.read_bytes()).hexdigest()}, indent=2))


if __name__ == '__main__':
    main()

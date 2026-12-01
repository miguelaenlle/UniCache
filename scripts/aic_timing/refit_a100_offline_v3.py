#!/usr/bin/env python3
"""Offline-only refit: synthetic GPU6 reference data, no trace fitting/GPU runs.

Cached prefill cost depends on new-query x cached-key tokens, not cached tokens
alone. Adds a fixed cached-path cost. Synthetic multi-prompt rows are used only
when uncached and homogeneous by construction; mixed cached rows lack moments.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.aic_timing.fit_a100_calibration import error_metrics

KEYS={'prefill':['const','per_prompt','per_1k_new','per_1m_new_sq','per_1m_new_cached','per_cached_prompt'],
      'decode':['const','per_seq','per_1k_kv']}


def features(r, synthetic_homogeneous=False):
    if r['phase']=='decode':
        return [1.,int(r['num_decode']),int(r['decode_kv_tokens'])/1000]
    b=int(r['num_prefill']);n=int(r['prefill_new_tokens']);c=int(r['prefill_cached_tokens'])
    if b<1 or (b>1 and (c or not synthetic_homogeneous)):
        return None
    return [1.,b,n/1000,n*n/b/1e6,n*c/b/1e6,1. if c else 0.]


def predict(m,r,synthetic=False):
    f=features(r,synthetic)
    return None if f is None else sum(m[k]*x for k,x in zip(KEYS[r['phase']],f))


def predict_candidate(cal,r,synthetic=False):
    if r['phase']=='decode':return predict(cal['linear']['decode'],r)
    b=int(r['num_prefill']);n=int(r['prefill_new_tokens']);c=int(r['prefill_cached_tokens'])
    if c/max(n+c,1)>=.9:
        if b>1:return None  # Per-sequence hit fractions unavailable in old CSVs.
        return predict(cal['linear']['prefill_high_cache'],r)
    m=cal['linear']['prefill']
    return m.get('const',0)+m.get('per_prompt',0)*b+m.get('per_1k_new',0)*n/1000+m.get('per_1k_cached',0)*c/1000


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    trainpath=a.source/'gpu/bridge-grid-r0-gpu6/steps.csv'
    rows=read(trainpath);cal=json.loads(a.baseline.read_text());cal['linear']={}
    for phase in KEYS:
        pairs=[(features(r,True),float(r['measured_ms'])) for r in rows if r['phase']==phase]
        pairs=[(f,y) for f,y in pairs if f is not None]
        X=np.array([f for f,y in pairs]);y=np.array([y for f,y in pairs])
        coef=nnls(X/y[:,None],np.ones(len(y)))[0]
        if not np.isfinite(coef).all() or (coef<0).any():raise ValueError('Invalid coefficients')
        cal['linear'][phase]=dict(zip(KEYS[phase],map(float,coef)))
    # Preserve the already accurate ordinary-prefill model. The interaction
    # branch applies only to near-full hits; selection is development, not a
    # blind validation result. No trace time is used for coefficient fitting.
    cal['linear']['prefill_high_cache']=dict(cal['linear']['prefill'],min_cache_fraction=.9)
    cal['linear']['prefill']=json.loads(a.baseline.read_text())['linear']['prefill']
    cal['fit']=dict(status='offline candidate; no new GPU validation',
                    source='synthetic bridge-grid-r0-gpu6 only; trace scores not fitted',
                    training_sha256=hashlib.sha256(trainpath.read_bytes()).hexdigest(),
                    weighting='relative least squares; no mixed GPU1/GPU6 coefficient pooling',
                    prefill_selection='v2 ordinary prefill; interaction branch when every prompt is >=90% cached; branch choice informed by diagnostic errors',
                    output_processing='Existing GPU data async; CPU sim sync. Control implemented but not GPU-tested.',
                    request_and_rpc_cost='Inherited from separately instrumented v2; not re-fitted on trace data',
                    limitations=['High-hit small-suffix extrapolation not validated by synthetic training.',
                                 'Shared GPU timing variations retained as diagnostics, not solved causally.',
                                 'Aggregate logs cannot recover moments of heterogeneous multi-prompt batches.'])
    report=dict(coefficients=cal['linear'],checks={})
    cases=[(a.source/'gpu/bridge-grid-r0-gpu6','training',True),
           (Path('result/a100-shared-validation-v2/gpu/grid-r0'),'synthetic-diagnostic',True),
           (Path('result/a100-trace-validation-v2/gpu/t3-rate0.25'),'trace-diagnostic-not-fit',False),
           (Path('result/a100-trace-validation-v2/gpu/t3-rate0.5'),'trace-diagnostic-not-fit',False),
           (Path('result/a100-trace-validation-v2/gpu/t3-rate1'),'trace-diagnostic-not-fit',False)]
    baseline=json.loads(a.baseline.read_text())
    for d,role,synthetic in cases:
        rs=read(d/'steps.csv');checks={}
        for ph in KEYS:
            covered=[r for r in rs if r['phase']==ph and predict_candidate(cal,r,synthetic) is not None]
            y=[float(r['measured_ms']) for r in covered]
            pred=[predict_candidate(cal,r,synthetic) for r in covered]
            checks[ph]=dict(error=error_metrics(pred,y),covered=len(covered),
                            total=sum(r['phase']==ph for r in rs))
        high=[r for r in rs if r['phase']=='prefill' and int(r['num_prefill'])==1
              and int(r['prefill_cached_tokens'])/max(1,int(r['prefill_cached_tokens'])+int(r['prefill_new_tokens']))>=.9]
        if high:
            checks['near_full_cache']=dict(error=error_metrics([predict_candidate(cal,r) for r in high],
                        [float(r['measured_ms']) for r in high]),
                        actual_mean_ms=float(np.mean([float(r['measured_ms']) for r in high])),
                        predicted_mean_ms=float(np.mean([predict_candidate(cal,r) for r in high])))
        report['checks'][d.name]=dict(role=role,phases=checks)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(cal,indent=2)+'\n')
    a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

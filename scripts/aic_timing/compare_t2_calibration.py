#!/usr/bin/env python3
"""Matched, post-selection T2 eval diagnostics: raw AIC versus frozen v3."""
from concurrent.futures import ProcessPoolExecutor
import csv,json,os,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from policy_agent.runner import Evaluator,digest,write
from scripts.run_offline_kv_agent import expectations
OUT=ROOT/'result/a100-t2-rate025-validation/untuned-comparison'
BATCH=ROOT/'result/policy-agent-offline-v3/2026-11-30-t2-rate025'
CFG=BATCH/'hybrid-t2/internal-inputs/eval.local.yaml'

def replay(policy):
    target=OUT/policy
    if (target/'score.json').exists():return policy,json.loads((target/'score.json').read_text())
    target.mkdir(exist_ok=True)
    args=SimpleNamespace(serving_model='llama-3.2-3b-instruct',gpu_blocks=4096,cpu_blocks=0,
        block_size=16,max_num_seqs=32,objective='ttft',timing='aic',aic_system='a100_sxm',
        timing_calibration=None,policy_interface='v2',policy_target='eviction',start_policy=policy,
        engine_repo=str(ROOT/'result/a100-offline-v3-engine'),native_fcfs_engine=True,require_prefix_cache=True)
    os.environ.update(UNICACHE_ALLOW_SMALL_KV_CACHE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    evaluator=Evaluator(args,OUT,{'eval':CFG},{'eval':expectations(CFG)})
    score,_=evaluator.replay(policy,'eval',target/'replay')
    write(target/'score.json',score)
    return policy,score

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/'plan.json',dict(trace='hybrid-t2',split='eval',relative_arrival_rate=.25,policies=['LRU','LFU'],
       config_sha256=digest(CFG),gpu_blocks=4096,block_size=16,max_num_seqs=32,
       untuned='aic a100_sxm, no calibration file; default AIC timings, not legacy formula',
       current_calibration_sha256=digest(BATCH/'calibration.json'),
       purpose='Retrospective calibration diagnostic only; no selection or feedback to coding agents',jobs=2))
    write(OUT/'status.json',dict(stage='running'))
    try:
        with ProcessPoolExecutor(max_workers=2) as pool:
            raw=dict(pool.map(replay,['LRU','LFU']))
        gpu=json.loads((OUT.parent/'partial-results.json').read_text())['policies']
        rows=list(csv.DictReader((BATCH/'hybrid-t2/latency-comparison.csv').open()))
        result=[]
        for policy in ['LRU','LFU']:
            tuned=next(x for x in rows if x['policy']==policy and x['split']=='eval')
            for metric in ['ttft','itl']:
                actual=gpu[policy]['latency'][metric+'_s']['mean']
                before=raw[policy][metric+'_mean_s'];after=float(tuned[metric+'_mean_s'])
                e0=abs(before-actual)/actual*100;e1=abs(after-actual)/actual*100
                result.append(dict(policy=policy,metric=metric,gpu_s=actual,untuned_s=before,current_v3_s=after,
                    untuned_abs_percentage_error=e0,current_abs_percentage_error=e1,
                    error_reduction_pct=(1-e1/e0)*100 if e0 else None))
        write(OUT/'comparison.json',dict(results=result,
            interpretation='Positive reduction means calibration improved absolute percentage error; negative means it worsened.',
            caveat='Shared GPU baseline runs experienced different contention. Same GPU reference reused for both simulator versions; not fresh independent validation.'))
        print(json.dumps(result,indent=2),flush=True)
        write(OUT/'status.json',dict(stage='complete'))
    except BaseException as error:
        write(OUT/'status.json',dict(stage='failed',error=str(error)));raise
if __name__=='__main__':main()

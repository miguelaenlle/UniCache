#!/usr/bin/env python3
"""Run missing T2 tune worker controls independently of the agent loop."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from policy_agent.runner import Evaluator, digest, write
from policy_agent.v2_policies import source_for_policy
from scripts.run_offline_kv_agent import expectations

def run_case(spec):
    policy, sweep, out = spec
    out=Path(out);sweep=Path(sweep)
    folder=out/policy
    folder.mkdir(exist_ok=True)
    if (folder/'score.json').exists():return policy,json.loads((folder/'score.json').read_text())
    cfg=sweep/'inputs/hybrid-t2/rate-0.25/tune.local.yaml'
    plan=json.loads((sweep/'plan.json').read_text())
    assert digest(cfg)==plan['configs']['hybrid-t2']['0.25']['sha256']
    assert digest(sweep/'calibration.json')==plan['calibration_sha256']
    source=folder/'policy.py';source.write_text(source_for_policy(policy))
    args=SimpleNamespace(serving_model='llama-3.2-3b-instruct',gpu_blocks=4096,cpu_blocks=0,
        block_size=16,max_num_seqs=32,objective='ttft',timing='aic',aic_system='a100_sxm',
        timing_calibration=str(sweep/'calibration.json'),policy_interface='v2',policy_target='eviction',
        start_policy=policy,engine_repo=str(ROOT/'result/a100-offline-v3-engine'),
        native_fcfs_engine=True,require_prefix_cache=True)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',
                      UNICACHE_ALLOW_SMALL_KV_CACHE='1')
    e=Evaluator(args,out,{'tune':cfg},{'tune':expectations(cfg)})
    score,_=e.replay(policy,'tune',folder/'replay',source)
    write(folder/'score.json',score)
    return policy,score

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sweep',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.sweep=a.sweep.resolve();a.out=a.out.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/'plan.json',dict(trace='hybrid-t2',relative_arrival_rate=.25,split='tune',
        policies=['FIFO','LeCaR','UniCache'],jobs=3,purpose='Complete matched worker heuristic comparisons; no agent feedback or eval',
        calibration_sha256=digest(a.sweep/'calibration.json')))
    write(a.out/'status.json',dict(stage='running',jobs=3))
    try:
        with ProcessPoolExecutor(max_workers=3) as pool:
            results=dict(pool.map(run_case,[(x,str(a.sweep),str(a.out)) for x in ['FIFO','LeCaR','UniCache']]))
        write(a.out/'results.json',results)
        write(a.out/'status.json',dict(stage='complete'))
    except Exception as error:
        write(a.out/'status.json',dict(stage='failed',error=str(error)))
        raise
if __name__=='__main__':main()

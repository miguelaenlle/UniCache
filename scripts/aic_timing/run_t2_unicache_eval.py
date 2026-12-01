#!/usr/bin/env python3
"""Native UniCache T2 0.25x eval, frozen v3; no policy selection."""
import json,os,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from policy_agent.runner import Evaluator,digest,write
from scripts.run_offline_kv_agent import expectations
OUT=ROOT/'result/a100-t2-rate025-validation/unicache-sim-v3'
BATCH=ROOT/'result/policy-agent-offline-v3/2026-11-30-t2-rate025'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'score.json').exists():
        print((OUT/'score.json').read_text());return
    cfg=BATCH/'hybrid-t2/internal-inputs/eval.local.yaml'
    calibration=BATCH/'calibration.json'
    assert digest(calibration)=='e9a5835be76bccc36014ef9df049674ecb25db792862d43b2809f7ef64c5cd85'
    provenance=json.loads((BATCH/'hybrid-t2/input-provenance.json').read_text())
    assert digest(cfg)==provenance['configs']['eval']['sha256']
    write(OUT/'plan.json',dict(policy='UniCache',split='eval',relative_first_turn_arrival_rate=.25,
        config_sha256=digest(cfg),calibration_sha256=digest(calibration),
        gpu_blocks=4096,block_size=16,max_num_seqs=32,device='cpu',scheduler='native FCFS'))
    args=SimpleNamespace(serving_model='llama-3.2-3b-instruct',gpu_blocks=4096,cpu_blocks=0,
        block_size=16,max_num_seqs=32,objective='ttft',timing='aic',aic_system='a100_sxm',
        timing_calibration=str(calibration),policy_interface='v2',policy_target='eviction',start_policy='UniCache',
        engine_repo=str(ROOT/'result/a100-offline-v3-engine'),native_fcfs_engine=True,require_prefix_cache=True)
    os.environ.update(UNICACHE_ALLOW_SMALL_KV_CACHE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
    write(OUT/'status.json',dict(stage='running'))
    try:
        expected=expectations(cfg)
        assert len(expected)==5593
        evaluator=Evaluator(args,OUT,{'eval':cfg},{'eval':expected})
        score,parent=evaluator.replay('UniCache','eval',OUT/'replay')
        write(OUT/'score.json',score)
        write(OUT/'status.json',dict(stage='complete',requests=score['requests'],latency_summary=str(parent/'latency_summary.json')))
        print(json.dumps(score,indent=2),flush=True)
    except BaseException as error:
        write(OUT/'status.json',dict(stage='failed',error=str(error)));raise
if __name__=='__main__':main()

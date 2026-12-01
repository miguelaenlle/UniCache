#!/usr/bin/env python3
"""Tune-only arrival-rate diagnostics; no model calls, eval, or GPU work.

First run LRU at all rates, then all five native heuristics and worker controls
at a queue-transition point selected ONLY from LRU tune measurements.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from policy_agent.runner import Evaluator, write, digest
from policy_agent.v2_policies import source_for_policy
from scripts.run_offline_kv_agent import expectations

POLICIES=['LRU','LFU','FIFO','LeCaR','UniCache']
RATES=[.125,.25,.5,1.]


def scale_config(original,rate):
    if rate<=0:raise ValueError('Positive arrival multiplier required')
    copied=json.loads(json.dumps(original))
    for task in copied['tasks']:
        task['frozen_arrivals']={k:float(v)/rate for k,v in task['frozen_arrivals'].items()}
    return copied


def select_transition(scores):
    rates=sorted(scores)
    floor=scores[rates[0]]['ttft_mean_s']
    choices=[r for r in rates[1:] if scores[r]['ttft_mean_s']>=2*floor]
    return (choices[0],True) if choices else (rates[-1],False)


def arrival_metrics(parent):
    with (parent/'latency_requests.csv').open() as f:rows=list(csv.DictReader(f))
    arrivals=[float(r['arrival_s']) for r in rows];lat=json.loads((parent/'latency_summary.json').read_text())
    return dict(actual_offered_request_rps=len(rows)/max(max(arrivals)-min(arrivals),1e-9),
                completed_request_rps=len(rows)/lat['makespan_s'],last_request_arrival_s=max(arrivals),
                replay_makespan_s=lat['makespan_s'],output_tokens_per_s=lat['output_tokens_per_s'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--engine',type=Path,required=True)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    for k in ['batch','engine','bundle','out']:setattr(a,k,getattr(a,k).resolve())
    a.out.mkdir(parents=True,exist_ok=True)
    frozen=a.out/'calibration.json'
    if frozen.exists():
        if digest(frozen)!=digest(a.batch/'calibration.json'):raise ValueError('Calibration drift')
    else:frozen.write_bytes((a.batch/'calibration.json').read_bytes())
    plan={'split':'tune','rates':RATES,'model':'Llama-3.2-3B-Instruct','gpu_blocks':4096,'block_size':16,
          'cpu_blocks':0,'scheduler':'native FCFS','calibration_sha256':digest(frozen),
          'rate_rule':'Divide frozen first-turn timestamps by relative multiplier; preserve mu, sigma, seed and sessions',
          'transition_rule':'First tested rate above minimum whose LRU mean TTFT >=2x minimum-rate mean; otherwise highest rate, flag no transition',
          'baseline_comparisons':POLICIES,'eval_used':False,'coding_model_calls':False,'configs':{}}
    for trace in ['hybrid-t1','hybrid-t2','hybrid-t3']:
        original_path=a.bundle/'traces'/trace/'tune.local.yaml'
        original=yaml.safe_load(original_path.read_text())
        plan['configs'][trace]={}
        for rate in RATES:
            cfg=a.out/'inputs'/trace/f'rate-{rate:g}'/'tune.local.yaml'
            cfg.parent.mkdir(parents=True,exist_ok=True)
            text=yaml.safe_dump(scale_config(original,rate))
            if cfg.exists() and cfg.read_text()!=text:raise ValueError('Frozen rate input changed')
            cfg.write_text(text)
            plan['configs'][trace][str(rate)]={'path':str(cfg),'sha256':digest(cfg),'original_sha256':digest(original_path)}
    planfile=a.out/'plan.json'
    if planfile.exists() and json.loads(planfile.read_text())!=plan:raise ValueError('Sweep plan changed')
    write(planfile,plan)
    if a.prepare_only:print('Prepared tune-only sweep',a.out);return
    # One low-priority native replay at a time, using otherwise idle CPU capacity.
    os.nice(10)
    os.environ.update(UNICACHE_ALLOW_SMALL_KV_CACHE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    all_records=[json.loads(p.read_text()) for p in sorted((a.out/'runs').rglob('score.json'))] if (a.out/'runs').exists() else []
    for trace in ['hybrid-t3','hybrid-t2','hybrid-t1']:
        expected=expectations(a.bundle/'traces'/trace/'tune.local.yaml')
        scores={};args=SimpleNamespace(serving_model='llama-3.2-3b-instruct',gpu_blocks=4096,cpu_blocks=0,
             block_size=16,max_num_seqs=32,objective='ttft',timing='aic',aic_system='a100_sxm',
             timing_calibration=str(frozen),policy_interface='v2',policy_target='eviction',
             start_policy='LRU',engine_repo=str(a.engine),native_fcfs_engine=True,require_prefix_cache=True,step_log=True)
        def measure(rate,policy,worker=False):
            label=('worker-' if worker else 'native-')+policy
            run=a.out/'runs'/trace/f'rate-{rate:g}'/label
            checkpoint=run/'score.json'
            if checkpoint.exists():return json.loads(checkpoint.read_text())
            cfg=Path(plan['configs'][trace][str(rate)]['path'])
            if digest(cfg)!=plan['configs'][trace][str(rate)]['sha256']:raise ValueError('Input changed')
            candidate=None
            if worker:
                path=a.out/'policies'/f'{policy}.py';path.parent.mkdir(exist_ok=True)
                source=source_for_policy(policy)
                if path.exists() and path.read_text()!=source:raise ValueError('Control source changed')
                path.write_text(source);candidate=path
            write(a.out/'status.json',{'stage':'replay','trace':trace,'rate':rate,'policy':label})
            if rate==1. and not worker:
                original=a.batch/trace/'internal/baselines'/policy/'tune'
                parent=next(original.glob('*/latency_summary.json')).parent
                record=dict(json.loads((a.batch/trace/'baseline-results.json').read_text())[policy]['tune'],
                            **arrival_metrics(parent),reused_baseline=True)
                run.mkdir(parents=True,exist_ok=True)
            else:
                e=Evaluator(args,a.out,{'tune':cfg},{'tune':expected})
                run.mkdir(parents=True,exist_ok=True)
                score,parent=e.replay(policy,'tune',run/'replay',candidate)
                record=dict(score,**arrival_metrics(parent),reused_baseline=False)
                with (run/'replay/steps.csv').open() as f:
                    record['max_waiting']=max(int(r['num_waiting']) for r in csv.DictReader(f))
            record.update(trace=trace,relative_load=rate,policy=policy,interface='worker' if worker else 'native',split='tune')
            write(checkpoint,record)
            all_records.append(record);write(a.out/'results.json',all_records)
            print(json.dumps(record),flush=True)
            return record
        for rate in RATES:scores[rate]=measure(rate,'LRU')
        selected,found=select_transition(scores)
        selection={'relative_load':selected,'transition_detected_by_rule':found,'selected_on':'LRU tune data only',
                   'minimum_rate_ttft_s':scores[min(RATES)]['ttft_mean_s']}
        d=a.out/'selections'/trace;d.mkdir(parents=True,exist_ok=True);write(d/'selection.json',selection)
        native={p:measure(selected,p) for p in POLICIES}
        best=min(native,key=lambda p:native[p]['ttft_mean_s'])
        worker_lru=measure(selected,'LRU',True)
        worker_best=worker_lru if best=='LRU' else measure(selected,best,True)
        summary=dict(selection=selection,best_native_heuristic=best,
              native_heuristic_gain_vs_lru_pct=100*(1-native[best]['ttft_mean_s']/native['LRU']['ttft_mean_s']),
              worker_selected_heuristic_gain_vs_worker_lru_pct=100*(1-worker_best['ttft_mean_s']/worker_lru['ttft_mean_s']),
              note='Selected native heuristic port is not a best-of-all-worker selector; no eval or agent optimization performed')
        write(d/'headroom.json',summary)
    # Rebuild from checkpoints so a resumed sweep retains its previous records.
    all_records=[json.loads(p.read_text()) for p in sorted((a.out/'runs').rglob('score.json'))]
    write(a.out/'results.json',all_records)
    fields=sorted({k for r in all_records for k in r})
    with (a.out/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(all_records)
    write(a.out/'status.json',{'stage':'complete','cases':len(all_records)})


if __name__=='__main__':
    try:main()
    except BaseException as error:
        if '--out' in sys.argv:
            out=Path(sys.argv[sys.argv.index('--out')+1])
            if out.exists():write(out/'status.json',{'stage':'failed','error':str(error),'completed_scores_preserved':True})
        raise

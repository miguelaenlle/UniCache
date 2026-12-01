#!/usr/bin/env python3
"""Tune-only KV eviction optimization with a tool-disabled Codex proposal agent.

Trusted Evaluator scores candidates; eval is called once only after policy freeze.
The model receives aggregate tune feedback, never trace files or eval scores.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import hashlib
import fcntl
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import yaml
from policy_agent.runner import Evaluator, digest, objective_value, write
from policy_agent.v2_policies import source_for_policy
from policy_agent.local_runner import run_test
from policy_agent.codex_proposals import propose

SCHEMA={'type':'object','properties':{'source':{'type':'string'},'rationale':{'type':'string'}},
        'required':['source','rationale'],'additionalProperties':False}
BASELINES=['LRU','LFU','FIFO','LeCaR','UniCache']


def public_tune_history(rows):
    allowed={'submission','policy_sha256','rationale','attempts_used','attempts_remaining','status','tune','error'}
    return [{k:v for k,v in r.items() if k in allowed} for r in rows]


def expectations(path):
    expected={}
    for task in yaml.safe_load(path.read_text())['tasks']:
        with open(task['data_path']) as f:
            for line in f:
                for sid,s in json.loads(line).items():
                    for i in range(1,s['num_turns']+1):
                        turn=s[f'turn_{i}'];expected[f'id_{sid}_turn_{i}']=(len(turn['input_ids']),len(turn['response_ids']))
    return expected


def context_prompt(context, source, history, last):
    return '''You are the single coding agent in a KV-cache eviction optimization loop.
Return only JSON matching the schema: source (complete standalone policy.py), rationale.
DO NOT use any tools, shell, filesystem, web, subagents or external sources.
The trusted host runs smoke tests and full tune replays and returns feedback.
Optimize mean TTFT, lower is better, within the supplied simulated serving system.
Implement Policy(config), on_event(event), evict(context). CACHE_MODE must stay prefix.
Only past/current online observations are permitted. Never hardcode request identities,
session order, trace position, future information, wall-clock time or evaluation behavior.
Use engine/event/context timestamps. Evict only currently eligible block generations.
Use Python stdlib, numpy/scipy if useful. Keep callbacks efficient for later GPU transfer.
This is eviction only: scheduling is fixed native FCFS. The timing model is provisional;
policy worker communication is charged, arbitrary compute may be imperfectly modeled.
Start from the best tune policy supplied below; do not assume unprovided baselines/eval.
Use the history to make one substantive hypothesis-driven improvement per submission.
Failed attempts consume budget. Return full source every time. No tool use is necessary.

CONTEXT\n'''+json.dumps(context)+'\nAPI\n'+(ROOT/'policy_agent/v2_api.md').read_text()+\
        '\nBEST POLICY SO FAR\n'+source+'\nTUNE HISTORY\n'+json.dumps(history)+\
        ('\nLAST PROPOSAL (if distinct)\n'+last if last and last!=source else '')


def evaluate_trace(a, trace):
    out=a.out/trace
    out.mkdir(exist_ok=True)
    sandbox=out/'sandbox'
    for name in ['feedback','local-output']:(sandbox/name).mkdir(parents=True,exist_ok=True)
    configs={s:a.bundle/'traces'/trace/f'{s}.local.yaml' for s in ['tune','eval']}
    if a.arrival_rate != 1.:
        from scripts.aic_timing.sweep_tune_arrival_rates import scale_config
        for split, original in list(configs.items()):
            scaled=out/'internal-inputs'/f'{split}.local.yaml'
            scaled.parent.mkdir(exist_ok=True)
            text=yaml.safe_dump(scale_config(yaml.safe_load(original.read_text()),a.arrival_rate))
            if scaled.exists() and scaled.read_text()!=text:
                raise RuntimeError('Frozen arrival input changed')
            scaled.write_text(text)
            configs[split]=scaled
    write(out/'input-provenance.json',{
        'relative_first_turn_arrival_rate':a.arrival_rate,
        'rate_rule':'Divide frozen first-turn timestamps; preserve think times and sessions',
        'configs':{s:{'path':str(p),'sha256':digest(p)} for s,p in configs.items()}})
    expected={s:expectations(p) for s,p in configs.items()}
    args=SimpleNamespace(serving_model='llama-3.2-3b-instruct',gpu_blocks=4096,cpu_blocks=0,
          block_size=16,max_num_seqs=32,objective='ttft',timing='aic',aic_system='a100_sxm',
          timing_calibration=str(a.out/'calibration.json'),policy_interface='v2',policy_target='eviction',
          start_policy='LRU',max_submissions=a.submissions,feedback='aggregate',tune_only=True,
          engine_repo=str(a.engine),native_fcfs_engine=True,require_prefix_cache=True)
    e=Evaluator(args,out,configs,expected)
    (out/'internal').mkdir(exist_ok=True)
    os.environ['UNICACHE_ALLOW_SMALL_KV_CACHE']='1'
    write(sandbox/'run_context.json',{'policy_interface':'v2','policy_target':'eviction',
                                    'gpu_blocks':args.gpu_blocks,'block_size':args.block_size,
                                    'max_num_seqs':args.max_num_seqs,'objective':args.objective})
    progress=out/'status.json'
    write(progress,{'stage':'tune-baselines','trace':trace})
    # Baselines stay private; only the chosen starting source/score enters prompts.
    for policy in BASELINES:
        d=out/'internal'/'baselines'/policy/'tune'
        cached=out/'internal'/'baselines'/policy/'score.json'
        if cached.exists():score=json.loads(cached.read_text())
        else:
            score,_=e.replay(policy,'tune',d)
            write(cached,score)
        e.comparisons.append((policy,{'tune':score}))
        write(out/'baseline-results.json',dict(e.comparisons))
    selector=min(e.comparisons,key=lambda pair:pair[1]['tune']['ttft_mean_s'])[0]
    args.start_policy=selector
    historyfile=out/'submissions.jsonl'
    if historyfile.exists():e.rows=[json.loads(l) for l in historyfile.read_text().splitlines()]
    if not e.rows:
        source=source_for_policy(selector)
        (sandbox/'policy.py').write_text(source)
        smoke=run_test(sandbox,{'action':'smoke_test'})
        if not smoke['ok']:raise RuntimeError(smoke['output'])
        # Worker traffic legitimately changes timings and closed-loop arrivals.
        # Check algorithm parity with that extra charge disabled, then restore v3.
        parity_file=out/'internal'/'parity.json'
        if not parity_file.exists():
            calibration=json.loads((a.out/'calibration.json').read_text())
            calibration.update(policy_call_ms=0.,policy_cpu_scale=0.)
            zero=out/'internal'/'zero-policy-cost.json';write(zero,calibration)
            original=args.timing_calibration
            args.timing_calibration=str(zero)
            try:
                native,_=e.replay(selector,'tune',out/'internal'/'parity-native')
                worker,_=e.replay(selector,'tune',out/'internal'/'parity-worker',sandbox/'policy.py')
                for key in ['hit_tokens','prompt_tokens','requests']:
                    if native[key]!=worker[key]:raise RuntimeError('Starting policy parity failed: '+key)
                if abs(native['ttft_mean_s']-worker['ttft_mean_s'])>1e-7:
                    raise RuntimeError('Starting policy timing parity failed')
                write(parity_file,dict(ok=True,policy=selector,source_sha256=digest(sandbox/'policy.py'),
                                       policy_cost_disabled_only_for_parity=True))
            finally:
                args.timing_calibration=original
        public=e.submit(source,'Unchanged starting heuristic; worker interface control',0)
        if public['status']!='ok':raise RuntimeError('Starting worker replay failed: '+public.get('error',''))
    api_context=dict(trace=trace,objective='mean tune TTFT',max_submissions=a.submissions,
                     requests=len(expected['tune']),cache_blocks=4096,block_size=16,
                     serving_model='Llama-3.2-3B-Instruct',max_num_seqs=32,scheduler='native FCFS',
                     coding_client='Codex authenticated default model',start_policy=selector,
                     timing_revision='offline-v3',policy_interface='v2')
    api_context['relative_first_turn_arrival_rate']=a.arrival_rate
    transport=out/'coding-client-usage.jsonl'
    for number in range(max(r['submission'] for r in e.rows)+1,a.submissions+1):
        valid=[r for r in e.rows if r['status']=='ok']
        best=min(valid,key=lambda r:(r['tune']['ttft_mean_s'],r['submission']))
        source=(out/'internal'/f"submission-{best['submission']:04d}"/'policy.py').read_text()
        last=(out/'internal'/f"submission-{e.rows[-1]['submission']:04d}"/'policy.py').read_text()
        public_history=public_tune_history(e.rows)
        write(progress,{'stage':'agent-proposal','submission':number,'budget':a.submissions})
        prompt=context_prompt(dict(api_context,best_submission=best['submission']),source,public_history,last)
        answer=None
        for attempt in range(2):
            try:
                answer,meta=propose(prompt,SCHEMA)
                with transport.open('a') as f:f.write(json.dumps(dict(submission=number,**meta))+'\n')
                break
            except Exception as error:
                with transport.open('a') as f:f.write(json.dumps(dict(submission=number,error=str(error)))+'\n')
                if attempt:raise
        if not isinstance(answer.get('source'),str) or len(answer['source'])>200000 or not answer.get('rationale','').strip():
            raise RuntimeError('Malformed coding-agent proposal')
        # The proposal is never executed by this host; smoke/replay workers are isolated.
        (sandbox/'policy.py').write_text(answer['source'])
        smoke=run_test(sandbox,{'action':'smoke_test'})
        write(progress,{'stage':'tune-replay','submission':number,'budget':a.submissions})
        # Replay remains authoritative, including on smoke failure, so failures consume budget.
        e.submit(answer['source'],answer['rationale']+(' [Smoke failure: '+smoke['output'][-1000:]+']' if not smoke['ok'] else ''),number)
        print(trace,'submission',number,e.rows[-1]['status'],flush=True)
    best=min([r for r in e.rows if r['status']=='ok'],key=lambda r:(r['tune']['ttft_mean_s'],r['submission']))
    policy=out/'internal'/f"submission-{best['submission']:04d}"/'policy.py'
    freeze=dict(submission=best['submission'],policy_sha256=digest(policy),
                calibration_sha256=digest(a.out/'calibration.json'),selected_by='tune mean TTFT only',
                frozen_before_eval=True,best_heuristic_selected_on_tune=selector)
    freeze_path=out/'frozen-selection.json'
    if freeze_path.exists() and json.loads(freeze_path.read_text())!=freeze:raise RuntimeError('Frozen selection changed')
    write(freeze_path,freeze)
    write(progress,{'stage':'selected-eval','submission':best['submission']})
    # Only after proposals stop and selection is frozen. No eval returned to the model.
    for name in dict.fromkeys(['LRU',selector]):
        folder=out/'internal'/'final-baselines'/name/'eval'
        scorefile=folder.parent/'score.json'
        score=json.loads(scorefile.read_text()) if scorefile.exists() else e.replay(name,'eval',folder)[0]
        write(scorefile,score)
        for ref,scores in e.comparisons:
            if ref==name:scores['eval']=score
    scorefile=out/'internal'/'selected-eval-score.json'
    best['eval']=json.loads(scorefile.read_text()) if scorefile.exists() else e.replay(selector,'eval',out/'internal'/'selected-eval',policy)[0]
    write(scorefile,best['eval'])
    e.artifacts()
    write(progress,{'stage':'complete','selected_submission':best['submission']})
    print('COMPLETE',trace,'selected',best['submission'],flush=True)


def run_locked_trace(a,trace):
    # Separate processes keep plotting, policy state and model contexts isolated.
    # Locks allow a supervisor to join an already-running trace without duplicating it.
    with (a.out/f'.{trace}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        d=a.out/trace
        if (d/'status.json').exists() and json.loads((d/'status.json').read_text()).get('stage')=='complete':
            return trace
        d.mkdir(exist_ok=True)
        write(d/'owner.json',{'pid':os.getpid(),'trace':trace})
        try:
            evaluate_trace(a,trace)
        except Exception as error:
            write(d/'status.json',{'stage':'failed','error':str(error),
                                  'trace':trace,'completed_scores_preserved':True})
            raise
    return trace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--engine',type=Path,default=ROOT/'result/a100-offline-v3-engine')
    p.add_argument('--bundle',type=Path,default=ROOT/'result/a100-hybrid-pilot/sim2real-bundle')
    p.add_argument('--calibration',type=Path,default=ROOT/'calibrations/a100-shared-3b-offline-v3.json')
    p.add_argument('--traces',nargs='+',default=['hybrid-t1','hybrid-t2','hybrid-t3'])
    p.add_argument('--submissions',type=int,default=30)
    p.add_argument('--arrival-rate',type=float,default=1.,
                   help='Relative first-turn arrival multiplier; preserve follow-up think times')
    p.add_argument('--jobs',type=int,choices=[1,2,3],default=1,
                   help='Independent trace processes; candidates within each trace remain sequential')
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    import math
    if not math.isfinite(a.arrival_rate) or a.arrival_rate<=0:
        p.error('--arrival-rate must be finite and positive')
    for name in ['out','engine','bundle','calibration']:setattr(a,name,getattr(a,name).resolve())
    a.out.mkdir(parents=True,exist_ok=True)
    frozen=a.out/'calibration.json'
    if frozen.exists():
        if digest(frozen)!=digest(a.calibration):raise RuntimeError('Frozen calibration differs')
    else:frozen.write_bytes(a.calibration.read_bytes())
    plan=dict(traces=a.traces,submissions_each=a.submissions,
        objective='mean tune TTFT',policy_target='eviction',scheduler='native FCFS',
        block_size=16,gpu_blocks=4096,cpu_blocks=0,max_num_seqs=32,
        calibration_sha256=digest(frozen),engine_timing_sha256=digest(a.engine/'vllm/simulator/step_timing.py'),
        coding_agent='Codex CLI, normal authenticated default model, tools disabled and Seatbelt isolated',
        eval_protocol='No per-submission eval; freeze by tune, then selected policy eval once',
        limitations=['v3 is a development timing model; GPU performance not established',
                     'GPU async output differs from CPU sync; later GPU validation required',
                     'Reference-worker cost does not fully price arbitrary policy compute'])
    plan['relative_first_turn_arrival_rate']=a.arrival_rate
    plan_path=a.out/'run-plan.json'
    if plan_path.exists():
        original=json.loads(plan_path.read_text())
        if original.get('relative_first_turn_arrival_rate',1.)!=a.arrival_rate:
            raise RuntimeError('Frozen arrival rate changed')
        for k in ['submissions_each','calibration_sha256','engine_timing_sha256']:
            if original[k]!=plan[k]:raise RuntimeError('Frozen batch plan changed: '+k)
        if not set(a.traces)<=set(original['traces']):raise RuntimeError('Trace not in frozen batch plan')
        plan=original
    else:write(plan_path,plan)
    if a.prepare_only:
        print('Prepared',a.out,flush=True);return
    if a.jobs==1:
        for trace in a.traces:run_locked_trace(a,trace)
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            futures=[pool.submit(run_locked_trace,a,trace) for trace in a.traces]
            for future in futures:future.result()
    # A companion process handling a subset must not mark the full batch complete.
    if all((a.out/t/'status.json').exists() and
           json.loads((a.out/t/'status.json').read_text()).get('stage')=='complete'
           for t in plan['traces']):
        write(a.out/'complete.json',dict(completed=datetime.now().isoformat(),traces=plan['traces']))


if __name__=='__main__':main()

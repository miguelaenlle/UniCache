#!/usr/bin/env python3
"""Read-only audit of live KV-agent artifacts; no scores sent to the agent."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import yaml


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    for _ in range(10):
        try:return json.loads(p.read_text())
        except json.JSONDecodeError:time.sleep(.05)
    raise ValueError('Concurrent/incomplete JSON: '+str(p))
def history(p):
    for _ in range(10):
        try:return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        except json.JSONDecodeError:time.sleep(.05)
    raise ValueError('Concurrent/incomplete history')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--engine',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();plan=load(a.batch/'run-plan.json');provenance=load(a.batch/'input-provenance.json')
    report={'captured_at':time.time(),'checks':{},'traces':{},'findings':[]}
    report['checks']['frozen_calibration']=digest(a.batch/'calibration.json')==plan['calibration_sha256']
    report['checks']['engine_timing_hash']=digest(a.engine/'vllm/simulator/step_timing.py')==plan['engine_timing_sha256']
    base='9edbf9b62fd803d27688c9f6218ccc555c32d169'
    for f in ['vllm/core/scheduler.py','vllm/core/block/prefix_caching_block.py','vllm/engine/llm_engine.py','run_simulation.py']:
        expected=subprocess.check_output(['git','show',base+':'+f])
        report['checks']['pristine_'+f]=(a.engine/f).read_bytes()==expected
    expected_args={'--device':'cpu','--max-num-seqs':'32','--max-model-len':'131072','--block-size':'16',
                   '--simulator-num-gpu-blocks':'4096','--simulator-num-cpu-blocks':'0',
                   '--simulator-timing':'aic','--simulator-aic-system':'a100_sxm'}
    for trace in plan['traces']:
        d=a.batch/trace;rows=history(d/'submissions.jsonl');base_scores=load(d/'baseline-results.json')
        checks=[];failed=[];sha_counts={};command_count=0
        for r in rows:
            n=r['submission'];folder=d/'internal'/f'submission-{n:04d}'
            sha=digest(folder/'policy.py');sha_counts[sha]=sha_counts.get(sha,0)+1
            if sha!=r['policy_sha256']:failed.append(f'candidate {n}: source hash')
            if r['status']!='ok':continue
            paths=list((folder/'tune').glob('*/latency_summary.json'))
            if len(paths)!=1:failed.append(f'candidate {n}: latency file count');continue
            lat=load(paths[0]);cmd=load(folder/'tune/command.json');command_count+=1
            def arg(k):return cmd[cmd.index(k)+1] if k in cmd else None
            for k,v in expected_args.items():
                if arg(k)!=v:failed.append(f'candidate {n}: {k}')
            cfg=Path(arg('--simulator-task-config'))
            if cfg.name!='tune.local.yaml' or cfg.parent.name!=trace:failed.append(f'candidate {n}: wrong split/trace')
            if digest(cfg)!=provenance['trace_inputs'][trace]['tune']['local_yaml_sha256']:failed.append(f'candidate {n}: tune config changed')
            if Path(arg('--simulator-timing-calibration')).resolve()!=(a.batch/'calibration.json').resolve():failed.append(f'candidate {n}: calibration path')
            if '--request-scheduling-policy' in cmd:failed.append(f'candidate {n}: unexpected scheduling extension')
            if 'Llama-3.2-3B-Instruct' not in arg('--model'):failed.append(f'candidate {n}: model')
            if not math.isclose(lat['ttft_s']['mean'],r['tune']['ttft_mean_s'],rel_tol=1e-12):failed.append(f'candidate {n}: objective mismatch')
            if lat['completed_requests']!=r['tune']['requests'] or lat['unfinished_requests']:failed.append(f'candidate {n}: incomplete')
            if (folder/'eval').exists():failed.append(f'candidate {n}: per-submission eval replay')
        numbers=[r['submission'] for r in rows]
        if numbers!=list(range(max(numbers)+1)):failed.append('nonconsecutive or duplicate submission numbers')
        valid=[r for r in rows if r['status']=='ok']
        best=min(valid,key=lambda r:(r['tune']['ttft_mean_s'],r['submission']))
        selection=load(d/'selection.json')
        if selection['submission']!=best['submission']:failed.append('selected wrong objective')
        parity=load(d/'internal/parity.json')
        if not parity.get('ok'):failed.append('initial parity failed')
        expected_policy='SimpleHYBRID' if parity['policy']=='UniCache' else parity['policy']
        best_heuristic=min(base_scores,key=lambda n:base_scores[n]['tune']['ttft_mean_s'])
        if best_heuristic!=parity['policy']:failed.append('starting heuristic not selected by tune TTFT')
        if not set().union(*(set(r) for r in rows)) <= {
                'submission','policy_sha256','rationale','attempts_used','attempts_remaining','status','tune','error','eval','eval_error'}:
            failed.append('unexpected history fields require feedback audit')
        for r in valid:
            cmd=load(d/'internal'/f"submission-{r['submission']:04d}"/'tune/command.json')
            if cmd[cmd.index('--eviction-policy')+1]!=expected_policy:
                failed.append('starting physical policy label changed: '+str(r['submission']))
        # Recompute split totals and verify all native and candidate scores used the same inputs.
        cmd=load(d/'internal/baselines/LRU/tune/command.json')
        cfg=Path(cmd[cmd.index('--simulator-task-config')+1]);tokens=requests=0
        for task in yaml.safe_load(cfg.read_text())['tasks']:
            data=Path(task['data_path'])
            if digest(data)!=provenance['trace_inputs'][trace]['tune']['data_sha256'][data.name]:failed.append('tune data changed')
            with data.open() as f:
                for line in f:
                    for s in json.loads(line).values():
                        requests+=s['num_turns']
                        tokens+=sum(len(s[f'turn_{i}']['input_ids']) for i in range(1,s['num_turns']+1))
        for name,scores in base_scores.items():
            s=scores['tune']
            if (s['requests'],s['prompt_tokens'])!=(requests,tokens):failed.append('baseline totals '+name)
        for r in valid:
            if (r['tune']['requests'],r['tune']['prompt_tokens'])!=(requests,tokens):failed.append('candidate totals '+str(r['submission']))
        report['traces'][trace]=dict(completed_candidates=sum(n>0 for n in numbers),
             valid_candidate_replays=command_count,unique_policy_sources=len(sha_counts),
             duplicate_source_count=sum(v-1 for v in sha_counts.values()),requests=requests,prompt_tokens=tokens,
             best_submission=best['submission'],starting_policy_parity=parity,
             failed_attempts=[r['submission'] for r in rows if r['status']!='ok'],errors=failed)
    report['findings']=[
      'Native baseline vs submitted policy differs by worker RPC cost; worker-start comparison is needed for algorithm-only interpretation.',
      'Older commands do not include an execution-time candidate-env manifest. Source hashes, immutable snapshots and trusted host launch path establish provenance, but no independent worker digest was logged.',
      'Candidate replay policy labels match each trace\'s recorded starting-policy parity; no configuration drift detected across resume.',
      'No raw prompts/results are persisted from Codex calls; isolation verified by code/config and successful sandbox connectivity, not full per-turn prompt audit.',
      'Modeled policy-call cost is constant; arbitrary candidate compute is not fully priced.',
      'Current frozen loads may be far into queue saturation; rate sweep changes frozen first arrivals only, not mu/sigma/seed.']
    report['passed']=all(report['checks'].values()) and all(not x['errors'] for x in report['traces'].values())
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

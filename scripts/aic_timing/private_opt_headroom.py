#!/usr/bin/env python3
"""Queue private, tune-only OPT headroom runs after an agent CPU slot frees.

Oracle artifacts never enter a coding workspace/prompt. Cache-aware timing
changes request order, so require the future-use map to match its own replay
before calling the result a converged OPT reference. OPT is not a TTFT oracle.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--batch',type=Path,required=True)
p.add_argument('--engine',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--iterations',type=int,default=8)
a=p.parse_args()
for name in ['batch','engine','out']:setattr(a,name,getattr(a,name).resolve())
a.out.mkdir(parents=True,exist_ok=True)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def status(stage,**kw):save(a.out/'status.json',dict(stage=stage,time=time.time(),**kw))

def run(trace,policy,name,source_map=None):
 d=a.out/trace/name
 if (d/'score.json').exists():return json.loads((d/'score.json').read_text())
 d.mkdir(parents=True,exist_ok=False)
 cmd=json.loads((a.batch/trace/'internal/baselines/LRU/tune/command.json').read_text())
 def setarg(k,v):
  if k in cmd:cmd[cmd.index(k)+1]=str(v)
  else:cmd.extend([k,str(v)])
 cfg=Path(cmd[cmd.index('--simulator-task-config')+1])
 if cfg.name!='tune.local.yaml':raise RuntimeError('Only frozen tune configs permitted')
 setarg('--eviction-policy',policy);setarg('--simulator-output-dir',d)
 setarg('--simulator-timing-calibration',a.out/'calibration.json')
 if policy=='NONE':
  cmd=[x for x in cmd if x!='--enable-prefix-caching']
 elif source_map is not None:setarg('--opt-block-use-map-path',source_map)
 env=dict(os.environ,PYTHONHASHSEED='0',VLLM_USE_V1='0',COLLECT_TRACE='1',HF_HUB_OFFLINE='1',
          VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false',UNICACHE_ALLOW_SMALL_KV_CACHE='1',
          UNICACHE_COMPLETIONS=str(d/'completed.json'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 for k in ['UNICACHE_POLICY_CANDIDATE','UNICACHE_POLICY_INTERFACE','POLICY_AGENT_INTERFACE']:env.pop(k,None)
 for k in ['MPLCONFIGDIR','VLLM_CACHE_ROOT','VLLM_CONFIG_ROOT']:env[k]=str(d/k)
 save(d/'command.json',cmd)
 print(trace,name,flush=True)
 with (d/'run.log').open('w') as log:subprocess.run(cmd,cwd=a.engine,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 v=subprocess.run([sys.executable,str(a.engine/'validate_run.py'),str(cfg),str(d)],capture_output=True,text=True,check=True)
 (d/'validation.txt').write_text(v.stdout)
 summary=list(d.glob('*/summary.json'))
 if len(summary)!=1:raise RuntimeError('Expected exactly one result')
 parent=summary[0].parent;data=json.loads(summary[0].read_text());lat=json.loads((parent/'latency_summary.json').read_text())
 future=parent/'use_map.json'
 if not future.exists():raise RuntimeError('Missing future map')
 hit=data.get('hit_rate_summary',{}).get('global_hit_rate',0)
 result=dict(hit_ratio=hit,ttft_mean_s=lat['ttft_s']['mean'],requests=lat['completed_requests'],
             future_map=str(future),future_map_sha256=sha(future))
 save(d/'score.json',result);return result

try:
 if not (a.out/'calibration.json').exists():(a.out/'calibration.json').write_bytes((a.batch/'calibration.json').read_bytes())
 if sha(a.out/'calibration.json')!=sha(a.batch/'calibration.json'):raise RuntimeError('Calibration changed')
 status('waiting-for-agent-cpu-slot')
 while True:
  states=[]
  for t in ['hybrid-t1','hybrid-t2','hybrid-t3']:
   f=a.batch/t/'status.json'
   try:states.append(json.loads(f.read_text()).get('stage'))
   except (FileNotFoundError,json.JSONDecodeError):pass
  if any(x in ['complete','failed'] for x in states):break
  time.sleep(30)
 reports={}
 # Shortest first; one oracle replay at a time, leaving the other agent slots alone.
 for trace in ['hybrid-t3','hybrid-t2','hybrid-t1']:
  status('oracle-running',trace=trace)
  base=json.loads((a.batch/trace/'baseline-results.json').read_text())['LRU']['tune']
  profile=run(trace,'NONE','profile-none')
  future=Path(profile['future_map']);history=[];converged=False
  for k in range(1,a.iterations+1):
   input_sha=sha(future)
   r=run(trace,'OPT',f'opt-{k:02d}',future)
   r=dict(r,iteration=k,input_future_map_sha256=input_sha)
   history.append(r)
   save(a.out/trace/'history.json',history)
   if r['future_map_sha256']==input_sha:
    converged=True;break
   future=Path(r['future_map'])
  last=history[-1]
  reports[trace]=dict(split='tune',capacity_blocks=4096,block_size=16,
     calibration_sha256=sha(a.out/'calibration.json'),converged_exact_future_map=converged,
     lru_hit_ratio=base['token_weighted_hit_ratio'],opt_reference_hit_ratio=last['hit_ratio'],
     hit_headroom_pp=100*(last['hit_ratio']-base['token_weighted_hit_ratio']) if converged else None,
     provisional_hit_gap_pp=100*(last['hit_ratio']-base['token_weighted_hit_ratio']),
     lru_ttft_s=base['ttft_mean_s'],opt_reference_ttft_s=last['ttft_mean_s'],
     note='OPT optimizes future-use eviction on the resulting stream; not a global TTFT oracle or fixed-trace upper bound under all closed-loop schedules',
     iterations=len(history))
  save(a.out/'opt-headroom.json',reports)
 status('complete',reports=reports)
except BaseException as error:
 status('failed',error=str(error));raise

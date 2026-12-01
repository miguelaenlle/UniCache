#!/usr/bin/env python3
"""Prepare full T3 rate validation and a long-context coverage check; no fitting."""
import argparse
import json
from pathlib import Path
import random
import shutil
import sys

import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.aic_timing.a100_calibration import digest

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--model',required=True)
p.add_argument('--calibration',type=Path,required=True)
a=p.parse_args()
a.out.mkdir(exist_ok=False)
shutil.copytree(a.source/'inputs',a.out/'inputs')
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
# Random words drawn from the already verified single-token synthetic vocabulary.
words=sorted(set(w for line in (a.source/'inputs/grid-r0.jsonl').read_text().splitlines()
                 for s in json.loads(line).values() for w in s['turn_1']['input_text'].split()))
rng=random.Random(9710)
records=[];frozen={}
for k,(b,c) in enumerate([(1,32768),(1,49152),(4,8192),(16,3072),(32,1536)]):
 for j in range(b):
  sid=f'context-check-{k}-{j}'
  text=''.join(' '+rng.choice(words) for _ in range(c))
  response=''.join(' '+rng.choice(words) for _ in range(64))
  ids=tok.encode(text); rids=tok.encode(response,add_special_tokens=False)
  assert len(ids)==c+1 and len(rids)==64
  records.append({sid:dict(id=sid,num_turns=1,turn_1=dict(input_text=text,input_ids=ids,response_text=response,response_ids=rids))})
  frozen[sid]=30.*k
path=a.out/'inputs/context-coverage.jsonl'
path.write_text(''.join(json.dumps(r)+'\n' for r in records))
task=dict(name='context-coverage',data_path=path.name,max_record=len(records),
          frozen_arrivals=frozen,lambda_rate=1,mu=0,sigma=0,seed=9710,task_id=1,max_trace_duration=-1)
(a.out/'inputs/context-coverage.yaml').write_text(yaml.safe_dump(dict(tasks=[task])))
plan=json.loads((a.source/'plan.json').read_text())
plan['jobs']=[dict(name='context-coverage',config='inputs/context-coverage.yaml',blocks=4096,policy='LRU',role='heldout-grid')]
for rate in [.25,.5,1.]:
 plan['jobs'].append(dict(name=f't3-rate{rate:g}',config=f'inputs/t3-rate{rate:g}.yaml',blocks=4096,policy='LRU',role='heldout-trace',relative_load=rate))
plan['frozen_calibration_sha256']=digest(a.calibration)
plan['instrument']=True
plan['fitting_rule']='No trace or context-coverage measurement may fit coefficients. Shape frozen on old synthetic development; admission fitted on separate admission-fit only.'
plan['input_sha256']={f.name:digest(f) for f in sorted((a.out/'inputs').iterdir())}
(a.out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
shutil.copy2(a.calibration,a.out/'frozen-calibration.json')
print('Prepared long-context coverage and full T3 at 0.25x, 0.5x and 1x')

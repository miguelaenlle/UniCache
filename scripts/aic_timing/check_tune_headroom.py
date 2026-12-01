#!/usr/bin/env python3
"""Private tune-only headroom diagnostics. Never expose this to policy agents.

Reports observed heuristic latency gains and an optimistic unlimited-prefix reuse
ceiling. The latter relaxes capacity and causal ordering of decode providers;
it is NOT capacity-matched Belady OPT and is NOT a TTFT upper bound.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import struct

import yaml


def prefix_ceiling(config,block_size=16):
    lookups=Counter();other_providers=set();tokens=0;requests=0
    tasks=yaml.safe_load(config.read_text())['tasks']
    for task in tasks:
        with open(task['data_path']) as f:
            for line in f:
                for session in json.loads(line).values():
                    for k in range(1,session['num_turns']+1):
                        turn=session[f'turn_{k}'];prompt=turn['input_ids'];response=turn['response_ids']
                        tokens+=len(prompt);requests+=1
                        cacheable=(len(prompt)-1)//block_size
                        sequence=prompt+response
                        parent=b''
                        for j in range(len(sequence)//block_size):
                            block=sequence[j*block_size:(j+1)*block_size]
                            parent=hashlib.sha256(parent+struct.pack('<'+str(block_size)+'I',*block)).digest()
                            if j<cacheable:lookups[parent]+=1
                            else:other_providers.add(parent)
    compulsory=sum(key not in other_providers for key in lookups)
    refs=sum(lookups.values())
    return dict(prompt_tokens=tokens,requests=requests,cacheable_block_references=refs,
                distinct_prompt_prefix_blocks=len(lookups),
                optimistic_compulsory_prompt_misses=compulsory,
                optimistic_hit_tokens=(refs-compulsory)*block_size,
                optimistic_hit_ratio=(refs-compulsory)*block_size/tokens,
                assumptions=['Unlimited retention; ignores 4096-block capacity',
                  'Allows decode-only provider to precede prompt uses even when real chronology would forbid it',
                  'Includes final response token as a potential provider; deliberately optimistic',
                  'Prefix identities depend only on token content; ignores extra cache-key restrictions',
                  'Not OPT; not an achievable policy score; no TTFT bound inferred'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    reports={};rows=[]
    for trace in ['hybrid-t1','hybrid-t2','hybrid-t3']:
        d=a.batch/trace
        base=json.loads((d/'baseline-results.json').read_text())
        scores={n:v['tune'] for n,v in base.items()}
        submissions=[json.loads(l) for l in (d/'submissions.jsonl').read_text().splitlines() if l.strip()]
        best=min([r for r in submissions if r['status']=='ok'],key=lambda r:(r['tune']['ttft_mean_s'],r['submission']))
        start=next(r for r in submissions if r['submission']==0)['tune']
        lru=scores['LRU'];selector=min(scores,key=lambda n:scores[n]['ttft_mean_s'])
        besthit=max(scores,key=lambda n:scores[n]['token_weighted_hit_ratio'])
        ceiling=prefix_ceiling(a.bundle/'traces'/trace/'tune.local.yaml')
        assert ceiling['requests']==lru['requests'] and ceiling['prompt_tokens']==lru['prompt_tokens']
        row=dict(trace=trace,lru_ttft_s=lru['ttft_mean_s'],best_heuristic=selector,
            heuristic_ttft_s=scores[selector]['ttft_mean_s'],
            observed_heuristic_ttft_gain_pct=100*(1-scores[selector]['ttft_mean_s']/lru['ttft_mean_s']),
            lru_hit_pct=100*lru['token_weighted_hit_ratio'],best_heuristic_hit=besthit,
            best_heuristic_hit_pct=100*scores[besthit]['token_weighted_hit_ratio'],
            observed_heuristic_hit_gain_pp=100*(scores[besthit]['token_weighted_hit_ratio']-lru['token_weighted_hit_ratio']),
            agent_submission=best['submission'],agent_ttft_s=best['tune']['ttft_mean_s'],
            agent_ttft_gain_vs_lru_pct=100*(1-best['tune']['ttft_mean_s']/lru['ttft_mean_s']),
            agent_gain_vs_worker_start_pct=100*(1-best['tune']['ttft_mean_s']/start['ttft_mean_s']),
            optimistic_hit_ceiling_pct=100*ceiling['optimistic_hit_ratio'],
            optimistic_hit_headroom_pp=100*(ceiling['optimistic_hit_ratio']-lru['token_weighted_hit_ratio']))
        rows.append(row);reports[trace]=dict(metrics=row,ceiling=ceiling,capacity_matched_OPT='not measured')
        print(json.dumps(row),flush=True)
    (a.out/'headroom.json').write_text(json.dumps(reports,indent=2)+'\n')
    with (a.out/'headroom.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


if __name__=='__main__':main()

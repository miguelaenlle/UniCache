import json
import sys
from pathlib import Path
import yaml

cfg, out = map(Path, sys.argv[1:])
expected, prompts = {}, {}
for task in yaml.safe_load(cfg.read_text())['tasks']:
    with open(task['data_path']) as f:
        for line in f:
            for sid, s in json.loads(line).items():
                for i in range(1, s['num_turns'] + 1):
                    rid = f'id_{sid}_turn_{i}'
                    expected[rid] = len(s[f'turn_{i}']['response_ids'])
                    prompts[rid] = len(s[f'turn_{i}']['input_ids'])
actual = json.loads((out/'completed.json').read_text())
actual_prompts = json.loads((out/'completed-prompts.json').read_text())
paths = list(out.glob('*/latency_summary.json'))
if len(paths) != 1:
    raise SystemExit('Expected exactly one latency summary')
lat = json.loads(paths[0].read_text())
if actual != expected or actual_prompts != prompts or lat['completed_requests'] != len(expected) or lat['unfinished_requests']:
    raise SystemExit('FAILED: request completion, prompt/output lengths or latency coverage mismatch')
print(f'PASS: {len(expected)} requests, prompt/output lengths and latency coverage')
print(json.dumps({key: lat.get(key) for key in ('ttft_s', 'itl_s', 'e2e_s', 'makespan_s', 'output_tokens_per_s')}, indent=2))

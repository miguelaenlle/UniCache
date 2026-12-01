"""Submit multiple policies to the fast sub-trace in parallel.

All policies run simultaneously on the sub-trace; results come back at once,
sorted by tune hit ratio. FREE — does not count against your submission budget.
Max 4 policies per batch.

Usage:
  python submit_batch.py --policies '[{"name":"freq_lru","file":"variants/freq_lru.py"},
                                      {"name":"slru",    "file":"variants/slru.py"}]'
"""
import argparse
import json
import time
import uuid
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--policies', required=True,
               help='JSON list: [{"name":"x","file":"path/to/x.py"},...]')
a = p.parse_args()
root = Path(__file__).resolve().parent


def _safe(path):
    r = (root / path).resolve()
    if not r.is_relative_to(root):
        p.error('Path leaves workspace')
    return r


try:
    specs = json.loads(a.policies)
    if not isinstance(specs, list) or not specs:
        p.error('--policies must be a non-empty JSON list')
    if len(specs) > 4:
        p.error('Max 4 policies per batch (server may run only 2 in parallel)')
except json.JSONDecodeError as e:
    p.error(f'Invalid JSON: {e}')

policies = [{'name': s['name'], 'source': _safe(s['file']).read_text()} for s in specs]

key = uuid.uuid4().hex
req = {'action': 'batch_fast_submit', 'policies': policies}
pend = root / 'requests' / (key + '.tmp')
pend.write_text(json.dumps(req))
pend.rename(pend.with_suffix('.json'))
resp = root / 'feedback' / (key + '.json')
while not resp.exists():
    time.sleep(.5)
result = json.loads(resp.read_text())
print(result['output'])
raise SystemExit(0 if result.get('ok') else 1)

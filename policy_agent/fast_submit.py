"""Submit a policy to the fast sub-trace replay for quick, free exploration.

Does NOT count against your official submission budget. Use this to test
variants quickly before spending a full attempt on submit.py.

Usage:
  python fast_submit.py                        # test current policy.py
  python fast_submit.py --policy-file variants/freq_lru.py
"""
import argparse
import json
import time
import uuid
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--policy-file', default='policy.py',
               help='Policy file to test (default: policy.py)')
a = p.parse_args()
root = Path(__file__).resolve().parent


def _safe(path):
    r = (root / path).resolve()
    if not r.is_relative_to(root):
        p.error('Path leaves workspace')
    return r


source = _safe(a.policy_file).read_text()
key = uuid.uuid4().hex
req = {'action': 'fast_submit', 'source': source, 'name': a.policy_file}
pend = root / 'requests' / (key + '.tmp')
pend.write_text(json.dumps(req))
pend.rename(pend.with_suffix('.json'))
resp = root / 'feedback' / (key + '.json')
while not resp.exists():
    time.sleep(.5)
result = json.loads(resp.read_text())
print(result['output'])
raise SystemExit(0 if result.get('ok') else 1)

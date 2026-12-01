"""Diagnose completed T2 GPU baseline timing and queue differences."""
from pathlib import Path
import csv,json,statistics as st
from collections import defaultdict
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2]
r=ROOT/'result/a100-t2-rate025-validation/diagnostics'
cal=json.loads((ROOT/'calibrations/a100-shared-3b-offline-v3.json').read_text())['linear']['decode']
report={};shapes={}
for policy in ['LRU','LFU']:
 rows=list(csv.DictReader((r/policy/'steps.csv').open()))
 groups=defaultdict(list)
 for x in rows:
  if x['phase']=='decode':
   key=(int(x['num_decode']),int(x['decode_kv_tokens']))
   groups[key].append(float(x['measured_ms']))
 shapes[policy]=groups
 dec=[x for x in rows if x['phase']=='decode']
 pred=[cal['const']+cal['per_seq']*int(x['num_decode'])+cal['per_1k_kv']*int(x['decode_kv_tokens'])/1000 for x in dec]
 actual=[float(x['measured_ms']) for x in dec]
 parent=next((r/policy).glob('*/summary.json')).parent
 lat=json.loads((parent/'latency_summary.json').read_text())
 summary=json.loads((parent/'summary.json').read_text())
 req=list(csv.DictReader((parent/'latency_requests.csv').open()))
 first=[x for x in req if x['request_id'].endswith('_turn_1')]
 follow=[x for x in req if not x['request_id'].endswith('_turn_1')]
 report[policy]=dict(hit_ratio=summary['hit_rate_summary']['global_hit_rate'],latency=lat,
  preemptions=summary['cache_stats']['preemptions'],steps=len(rows),decode_steps=len(dec),
  decode_measured_mean_ms=st.mean(actual),decode_v3_on_actual_shapes_mean_ms=st.mean(pred),
  decode_measured_total_s=sum(actual)/1000,decode_v3_on_actual_shapes_total_s=sum(pred)/1000,
  max_waiting=max(int(x['num_waiting']) for x in rows),
  fraction_steps_with_waiters=st.mean(int(x['num_waiting'])>0 for x in rows),
  first_turn_mean_ttft_s=st.mean(float(x['ttft_s']) for x in first),
  follow_up_mean_ttft_s=st.mean(float(x['ttft_s']) for x in follow),
  first_decode=dec[0],batch_bins={})
 for lo,hi in [(1,1),(2,8),(9,16),(17,24),(25,32)]:
  sample=[float(x['measured_ms']) for x in dec if lo<=int(x['num_decode'])<=hi]
  report[policy]['batch_bins'][f'{lo}-{hi}']=dict(n=len(sample),median_ms=st.median(sample) if sample else None)
keys=shapes['LRU'].keys()&shapes['LFU'].keys()
ratios=[st.median(shapes['LRU'][k])/st.median(shapes['LFU'][k]) for k in keys]
report['matched_aggregate_decode_shapes']=dict(unique_shapes=len(keys),median_lru_over_lfu_ratio=st.median(ratios),
 caveat='Same batch size and sum KV tokens; per-sequence contexts, CUDA scheduling and contention not controlled')
monitor=list(csv.DictReader((r/'gpu-monitor.csv').open(),skipinitialspace=True))
for policy,start,end in [('LRU','2026/11/30 17:50:39','2026/11/30 18:17:15'),('LFU','2026/11/30 18:17:15','2026/11/30 18:42:53')]:
 sample=[x for x in monitor if x['index']=='0' and start<=x['timestamp']<end]
 report[policy]['gpu_monitor']=dict(samples=len(sample),
  mean_utilization_pct=st.mean(float(x['utilization.gpu [%]'].split()[0]) for x in sample),
  min_used_mib=min(float(x['memory.used [MiB]'].split()[0]) for x in sample),
  max_used_mib=max(float(x['memory.used [MiB]'].split()[0]) for x in sample))
p=r.parent/'gap-analysis.json';p.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

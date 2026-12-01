#!/usr/bin/env python3
"""Export compact KV experiment evidence without traces, credentials or raw CLI logs."""
from pathlib import Path
import hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/a100-kv-sim2real'
def public_text(text):
    return text.replace(str(ROOT),'$REPO').replace('/home/danhn4/','$SERVER_HOME/').replace('idealab-05.cs.illinois.edu','LAB_SERVER').replace('idealab-05','LAB_SERVER')
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if src.suffix=='.py':dst.write_bytes(src.read_bytes())
    else:dst.write_text(public_text(src.read_text()))
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    batches=['2026-11-29-all','2026-11-30-t1-rate05','2026-11-30-t2-rate025']
    inventory=[]
    for batch in batches:
        source=ROOT/'result/policy-agent-offline-v3'/batch
        for name in ['run-plan.json','input-provenance.json','calibration.json','complete.json']:
            p=source/name
            if p.exists():copy(p,OUT/'agent-runs'/batch/name)
        for d in sorted(source.glob('hybrid-t*')):
            if not d.is_dir():continue
            for name in ['status.json','selection.json','frozen-selection.json','submissions.jsonl','baseline-results.json','comparison.csv','latency-comparison.csv','policy.py','input-provenance.json']:
                p=d/name
                if p.exists():copy(p,OUT/'agent-runs'/batch/d.name/name)
            count=0
            for sub in sorted((d/'internal').glob('submission-*')):
                for name in ['policy.py','rationale.md']:
                    p=sub/name
                    if p.exists():copy(p,OUT/'agent-runs'/batch/d.name/'submissions'/sub.name/name)
                count+=1
            # Worker start and zero-cost parity evidence are important controls.
            p=d/'internal/parity.json'
            if p.exists():copy(p,OUT/'agent-runs'/batch/d.name/'parity.json')
            selected=d/'internal/selected-eval-score.json'
            if selected.exists():copy(selected,OUT/'agent-runs'/batch/d.name/'selected-eval-score.json')
            rows=[json.loads(x) for x in (d/'submissions.jsonl').read_text().splitlines() if x.strip()]
            inventory.append(dict(batch=batch,trace=d.name,candidate_submissions=sum(x['submission']>0 for x in rows),
                source_snapshots=count,status=json.loads((d/'status.json').read_text())))
    for source,target in [
        ('result/a100-shared-validation-v2/fresh-validation.json','calibration/fresh-v2-validation.json'),
        ('result/a100-trace-validation-v2/gpu-results-summary.json','calibration/t3-gpu-results.json'),
        ('result/a100-trace-validation-v2/frozen-predictions.json','calibration/t3-v2-frozen-predictions.json'),
        ('result/a100-trace-validation-v2/offline-v3-analysis.json','calibration/v3-fit-and-diagnostics.json'),
        ('result/a100-trace-validation-v2/gap-analysis.json','calibration/t3-gap-analysis.json'),
        ('result/a100-offline-v3-sim/comparison.json','calibration/t3-v2-v3-comparison.json'),
        ('result/headroom-offline-v3-private/loop-audit.json','diagnostics/original-rate-loop-audit.json'),
        ('result/headroom-offline-v3-private/opt-capacity-matched/opt-headroom.json','diagnostics/capacity-matched-opt.json'),
        ('result/rate-sweep-offline-v3-tune/2026-11-30/plan.json','rate-sweep/plan.json'),
        ('result/rate-sweep-offline-v3-tune/2026-11-30/results.json','rate-sweep/results.json'),
        ('result/rate-sweep-offline-v3-tune/2026-11-30/results.csv','rate-sweep/results.csv'),
        ('result/a100-t2-rate025-validation/gap-analysis.json','gpu/t2-gap-analysis.json'),
        ('result/a100-t2-rate025-validation/unicache-sim-v3/score.json','gpu/t2-unicache-v3-sim-eval.json')]:
        p=ROOT/source
        if p.exists():copy(p,OUT/target)
    for t in ['hybrid-t1','hybrid-t2','hybrid-t3']:
        p=ROOT/'result/rate-sweep-offline-v3-tune/2026-11-30/selections'/t/'headroom.json'
        if p.exists():copy(p,OUT/'rate-sweep'/t/'headroom.json')
    for name,source in [('t1-lru','sim16-eval-lru'),('t1-unicache','sim16-eval-unicache'),('t1-miguel-a1','sim16-eval-a1'),
                        ('t3-lru','sim16-t3-eval-lru-1'),('t3-unicache','sim16-t3-eval-unicache-1'),('t3-miguel-a1','sim16-t3-eval-a1-1')]:
        p=ROOT/'result/a100-hybrid-pilot/results'/source
        for kind in ['summary.json','latency_summary.json']:
            matches=list(p.rglob(kind))
            if len(matches)==1:copy(matches[0],OUT/'initial-default'/name/kind)
    for p in (ROOT/'result/a100-hybrid-pilot/results').glob('gpu-full-t1-*-validation.txt'):
        copy(p,OUT/'initial-default/gpu-validation'/p.name)
    (OUT/'inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    manifest={str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest.json'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Exported',len(inventory),'agent experiments,',sum(x['candidate_submissions'] for x in inventory),'candidate submissions')
if __name__=='__main__':main()

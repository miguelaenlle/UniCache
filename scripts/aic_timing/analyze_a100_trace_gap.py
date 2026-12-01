#!/usr/bin/env python3
"""Diagnose existing sim/GPU trace logs without running or fitting GPU workloads."""
import argparse
import bisect
import csv
import json
from pathlib import Path
import statistics


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def stats(xs):
    xs=sorted(xs)
    if not xs:
        return None
    return dict(n=len(xs), mean=statistics.mean(xs), median=statistics.median(xs),
                p90=xs[min(len(xs)-1,int(.9*len(xs)))], total=sum(xs))


def prediction(r, cal):
    m=cal['linear'][r['phase']]
    return (m.get('const',0)+m.get('per_prompt',0)*int(r['num_prefill'])
            +m.get('per_1k_new',0)*int(r['prefill_new_tokens'])/1000
            +m.get('per_1k_cached',0)*int(r['prefill_cached_tokens'])/1000
            +m.get('per_seq',0)*int(r['num_decode'])
            +m.get('per_1k_kv',0)*int(r['decode_kv_tokens'])/1000)


def groupsummary(rows, cal):
    actual=[float(r['measured_ms']) for r in rows]
    pred=[prediction(r,cal) for r in rows]
    err=[p-a for p,a in zip(pred,actual)]
    return dict(n=len(rows), actual_mean_ms=statistics.mean(actual),
                predicted_mean_ms=statistics.mean(pred),
                actual_total_s=sum(actual)/1000, predicted_total_s=sum(pred)/1000,
                aggregate_error_pct=100*(sum(pred)/sum(actual)-1),
                median_ape_pct=100*statistics.median([abs(e)/a for e,a in zip(err,actual)]))


def single(directory, name, cal):
    d=directory/'gpu'/name
    rows=read(d/'steps.csv')
    actual_lat=json.loads(next(d.glob('*/latency_summary.json')).read_text())
    sim=directory/'sim'/name
    simrows=read(sim/'steps.csv')
    sim_lat=json.loads(next(sim.glob('*/latency_summary.json')).read_text())
    admissions=read(d/'admission.csv')
    phases={ph:groupsummary([r for r in rows if r['phase']==ph],cal) for ph in ['prefill','decode']}
    groups={}
    for r in rows:
        if r['phase']=='decode':
            b=int(r['num_decode']);ctx=int(r['decode_kv_tokens'])/b
            bb='1' if b==1 else ('2-8' if b<=8 else ('9-16' if b<=16 else ('17-24' if b<=24 else '25-32')))
            cb='0-1k' if ctx<=1024 else ('1-2k' if ctx<=2048 else ('2-4k' if ctx<=4096 else ('4-8k' if ctx<=8192 else '8k+')))
            key='decode/b'+bb+'/ctx'+cb
        else:
            new=int(r['prefill_new_tokens']);cached=int(r['prefill_cached_tokens']);b=int(r['num_prefill'])
            frac=cached/max(new+cached,1)
            nb='0-512' if new/b<=512 else ('512-2k' if new/b<=2048 else ('2-8k' if new/b<=8192 else '8k+'))
            cb='none' if cached==0 else ('0-50%' if frac<.5 else ('50-90%' if frac<.9 else '90%+'))
            key='prefill/new'+nb+'/cached'+cb
        groups.setdefault(key,[]).append(r)
    previous_t=0.;gaps=[];busy=[]
    for i,r in enumerate(rows):
        t=float(r['t_s']);gap=(t-previous_t)*1000-float(r['measured_ms'])
        gaps.append(gap)
        # With a prior backlog, no intentional engine-idle sleep should occur.
        if i and int(rows[i-1]['num_waiting'])>0:
            busy.append(gap)
        previous_t=t
    admission_true=sum(float(r['measured_ms']) for r in admissions)
    admission_pred=sum(cal['request_ms'].get('const',0)+cal['request_ms'].get('per_1k',0)*int(r['prompt_tokens'])/1000 for r in admissions)
    clocks=[float(r['t_s']) for r in rows]
    latrows=read(next(d.glob('*/latency_requests.csv')))
    waits=[];service=[];delivery=[];unmatched=0;output_phases={}
    for r in latrows:
        first=float(r['arrival_s'])+float(r['ttft_s'])
        i=bisect.bisect_left(clocks,first)
        candidates=[j for j in [i-1,i] if 0<=j<len(rows)]
        j=min(candidates,key=lambda j:abs(clocks[j]-first))
        output_phases[rows[j]['phase']]=output_phases.get(rows[j]['phase'],0)+1
        # GPU async output processing reports the preceding prefill's output.
        # CSVs omit request membership, so this decomposition is conditional on
        # the one-step-lag pattern, not a reconstructed scheduler decision log.
        prefill=j-1
        if abs(clocks[j]-first)>.005 or prefill<0 or rows[prefill]['phase']!='prefill':
            unmatched+=1;continue
        ms=float(rows[prefill]['measured_ms'])/1000
        extra=first-clocks[prefill]
        delivery.append(extra)
        service.append(ms);waits.append(float(r['ttft_s'])-ms-extra)
    n=len(rows)
    return dict(actual_latency=actual_lat, simulated_latency=sim_lat,
                phases=phases, shape_groups={k:groupsummary(v,cal) for k,v in sorted(groups.items())},
                same_actual_step_shapes=dict(actual_engine_s=sum(float(r['measured_ms']) for r in rows)/1000,
                    predicted_engine_s=sum(prediction(r,cal) for r in rows)/1000),
                admission=dict(actual_s=admission_true/1000,predicted_s=admission_pred/1000),
                outside_engine=dict(total_gap_s=sum(gaps)/1000,
                    gap_excluding_admission_s=(sum(gaps)-admission_true)/1000,
                    busy_gap_ms=stats(busy), note='Total includes intended idle waits; busy subset uses previous queue>0. Admission may overlap busy subset.'),
                first_token=dict(inferred_prefill_service_s=stats(service),
                    inferred_pre_prefill_delay_s=stats(waits),delivery_after_previous_prefill_s=stats(delivery),
                    output_phase_counts=output_phases,unmatched=unmatched,
                    caveat='One-step-lag-consistent decomposition; request membership not in step CSV.'),
                quartiles={str(k):groupsummary(rows[k*n//4:(k+1)*n//4],cal) for k in range(4)},
                max_waiting=max(int(r['num_waiting']) for r in rows),
                sim_max_waiting=max(int(r['num_waiting']) for r in simrows),
                decode_batching={mode:dict(steps=len(ds),
                    mean_batch=statistics.mean(int(r['num_decode']) for r in ds),
                    scheduled_sequence_token_steps=sum(int(r['num_decode']) for r in ds))
                    for mode,ds in [('gpu',[r for r in rows if r['phase']=='decode']),
                                    ('sim',[r for r in simrows if r['phase']=='decode'])]},
                gpu_hit_ratio=json.loads(next(d.glob('*/summary.json')).read_text())['hit_rate_summary']['global_hit_rate'],
                sim_hit_ratio=json.loads(next(sim.glob('*/summary.json')).read_text())['hit_rate_summary']['global_hit_rate'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workdir',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();cal=json.loads(a.calibration.read_text())
    report={n:single(a.workdir,n,cal) for n in ['t3-rate0.25','t3-rate0.5','t3-rate1']}
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    for n,d in report.items():
        print(n)
        print(json.dumps({k:v for k,v in d.items() if k not in ['shape_groups','quartiles','actual_latency','simulated_latency']},indent=2))
        print('largest residual groups',json.dumps(sorted(d['shape_groups'].items(),key=lambda kv:abs(kv[1]['actual_total_s']-kv[1]['predicted_total_s']),reverse=True)[:6],indent=2))


if __name__=='__main__':
    main()

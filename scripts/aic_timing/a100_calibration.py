#!/usr/bin/env python3
"""Prepare/run isolated synthetic timing calibration and frozen T3 rate validation.

Run from the pristine GPU pilot checkout; native FCFS and eviction policies only.
The plan is relocatable: input paths resolve relative to --workdir on each host.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(a):
    from transformers import AutoTokenizer
    sys.path.insert(0, str(a.repo))
    from policy_agent.v2_policies import source_for_policy
    tok = AutoTokenizer.from_pretrained(str(a.repo / 'models/Llama-3.2-3B-Instruct'), local_files_only=True)
    # Words whose whitespace-prefixed spelling is exactly one tokenizer token.
    import re
    words = sorted({t[1:] for t, i in tok.get_vocab().items()
                    if t.startswith('Ġ') and re.fullmatch('[a-z]{3,8}', t[1:])
                    and tok.encode(' ' + t[1:], add_special_tokens=False) == [i]})
    if not words:
        raise ValueError('No single-token words')
    a.workdir.mkdir(parents=True, exist_ok=False)
    inputs = a.workdir / 'inputs'
    inputs.mkdir()
    (inputs / 'lru-worker.py').write_text(source_for_policy('LRU'))
    jobs = []
    seed_offset = a.seed - 8100

    def save(name, requests, seed):
        frozen = {}
        path = inputs / (name + '.jsonl')
        with path.open('w') as f:
            for k, (prompt, response, arrival) in enumerate(requests):
                sid = f'{name}-{k:04d}'
                ids = tok.encode(prompt)
                rids = tok.encode(response, add_special_tokens=False)
                f.write(json.dumps({sid: {'id': sid, 'num_turns': 1, 'turn_1': {
                    'input_text': prompt, 'input_ids': ids,
                    'response_text': response, 'response_ids': rids}}}) + '\n')
                frozen[sid] = arrival
        task = dict(name=name, data_path=path.name, max_record=len(requests),
                    frozen_arrivals=frozen, lambda_rate=1, mu=0, sigma=0,
                    seed=seed, task_id=1, max_trace_duration=-1)
        (inputs / (name + '.yaml')).write_text(yaml.safe_dump({'tasks': [task]}))
        return 'inputs/' + name + '.yaml'

    # Each repeated grid has distinct tokens, identical shapes, and isolated bursts.
    for rep in range(3):
        rng = random.Random(8100 + rep + seed_offset)
        text = lambda n: ''.join(' ' + rng.choice(words) for _ in range(n))
        requests, now = [], 0.0
        for n, shared in [(128, 0), (512, 0), (2048, 0), (8192, 0), (2048, 1024), (8192, 6144)]:
            prefix = text(shared)
            for k in range(4):
                requests.append((prefix + text(n - shared), text(4), now))
                now += 2.0
        for batch in [1, 8, 16, 32]:
            for context in [128, 1024]:
                requests += [(text(context), text(64), now) for _ in range(batch)]
                now += 8.0
        name = f'grid-r{rep}'
        config = save(name, requests, 8100 + rep + seed_offset)
        jobs.append(dict(name=name, config=config, blocks=4096, policy='LRU',
                         role='fit' if rep < 2 else 'heldout-grid'))

    # All released at t=0 so native and worker LRU can make identical decisions;
    # accept an IPC cost estimate only after their actual step shapes match.
    rng = random.Random(9110 + seed_offset)
    text = lambda n: ''.join(' ' + rng.choice(words) for _ in range(n))
    evict_config = save('eviction-pair', [(text(512), text(1), 0.0) for _ in range(96)], 9110 + seed_offset)
    for rep in range(3):
        policies = ['LRU', 'worker-LRU'] if rep % 2 == 0 else ['worker-LRU', 'LRU']
        for policy in policies:
            jobs.append(dict(name=f'ipc-r{rep}-{policy.lower()}', config=evict_config,
                             blocks=512, policy=policy, role='ipc', pair=rep))

    # Synthetic load tests: same requests and Poisson realization at every rate.
    rng = random.Random(9210 + seed_offset)
    text = lambda n: ''.join(' ' + rng.choice(words) for _ in range(n))
    prompts = [(text(512), text(64)) for _ in range(128)]
    arrivals, now = [], 0.0
    for k in range(128):
        now += rng.expovariate(1)
        arrivals.append(now)
    for rps in a.rates:
        if rps <= 0:
            raise ValueError('Rates must be positive')
        config = save(f'load-rps{rps:g}', [(p, r, (t-arrivals[0])/rps)
                         for (p, r), t in zip(prompts, arrivals)], 9210 + seed_offset)
        jobs.append(dict(name=f'load-rps{rps:g}', config=config, blocks=4096,
                         policy='LRU', role='heldout-load'))

    original = yaml.safe_load((a.repo / 'sim2real-bundle/traces/hybrid-t3/eval.local.yaml').read_text())
    for rate in [0.25, 0.5, 1.0]:
        data = json.loads(json.dumps(original))
        for task in data['tasks']:
            task['data_path'] = str(Path(task['data_path']).name)
            task['bundle_data'] = True
            task['frozen_arrivals'] = {k: v/rate for k, v in task['frozen_arrivals'].items()}
        name = f't3-rate{rate:g}'
        (inputs / (name + '.yaml')).write_text(yaml.safe_dump(data))
        jobs.append(dict(name=name, config=f'inputs/{name}.yaml', blocks=4096,
                         policy='LRU', role='heldout-trace', relative_load=rate))
    manifest = {p.name: digest(p) for p in sorted(inputs.iterdir())}
    plan = dict(version=1, fixed_scheduler='native-FCFS', seed=a.seed,
                cache_block_size=16, model='Llama-3.2-3B-Instruct', jobs=jobs,
                input_sha256=manifest, conditions='shared-A100; conditional calibration, no exclusivity claim')
    (a.workdir / 'plan.json').write_text(json.dumps(plan, indent=2))
    print(json.dumps({'workdir': str(a.workdir), 'jobs': len(jobs), 'roles': sorted({j['role'] for j in jobs})}))


def run(a):
    plan = json.loads((a.workdir / 'plan.json').read_text())
    for name, sha in plan['input_sha256'].items():
        if digest(a.workdir / 'inputs' / name) != sha:
            raise ValueError('Input hash mismatch: ' + name)
    for job in plan['jobs']:
        if job['role'] not in a.roles or (a.names and job['name'] not in a.names):
            continue
        out = a.workdir / a.mode / job['name']
        if out.exists():
            if (out / 'validated.json').exists():
                print('already validated', job['name'], flush=True)
                continue
            raise ValueError(f'Incomplete output exists: {out}; inspect before restarting')
        out.mkdir(parents=True)
        config = yaml.safe_load((a.workdir / job['config']).read_text())
        for task in config['tasks']:
            bundle = task.pop('bundle_data', False)
            task['data_path'] = str((a.repo / 'sim2real-bundle/traces/data' if bundle
                                     else a.workdir / 'inputs') / task['data_path'])
        cfg = out / 'tasks.yaml'
        cfg.write_text(yaml.safe_dump(config))
        env = dict(os.environ, VLLM_USE_V1='0', PYTHONHASHSEED='0', HF_HUB_OFFLINE='1',
                   VLLM_NO_USAGE_STATS='1', TOKENIZERS_PARALLELISM='false', COLLECT_TRACE='0',
                   UNICACHE_ALLOW_SMALL_KV_CACHE='1', UNICACHE_COMPLETIONS=str(out/'completed.json'),
                   VLLM_ATTENTION_BACKEND='XFORMERS', MPLBACKEND='Agg')
        for key in ['UNICACHE_POLICY_CANDIDATE', 'UNICACHE_POLICY_INTERFACE', 'POLICY_AGENT_INTERFACE']:
            env.pop(key, None)
        if job.get('output_processing') == 'sync':
            if a.mode == 'gpu' and not plan.get('instrument'):
                raise ValueError('Synchronous control requires instrumentation wrapper')
            env['UNICACHE_SYNC_OUTPUT'] = '1'
        else:
            env.pop('UNICACHE_SYNC_OUTPUT', None)
        if job['policy'] == 'worker-LRU':
            env.update(UNICACHE_POLICY_CANDIDATE=str(a.workdir/'inputs/lru-worker.py'),
                       UNICACHE_POLICY_INTERFACE='v2')
            if sys.platform != 'darwin':
                env['UNICACHE_POLICY_SANDBOX'] = 'unshare'
        for key in ['MPLCONFIGDIR', 'VLLM_CACHE_ROOT', 'VLLM_CONFIG_ROOT']:
            env[key] = str(out / key.lower())
        cmd = [sys.executable, '-m', 'policy_agent.replay', '--model',
               str(a.repo/'models/Llama-3.2-3B-Instruct'), '--max-num-seqs', '32',
               '--max-model-len', '131072', '--block-size', '16',
               '--simulator-num-gpu-blocks', str(job['blocks']), '--simulator-num-cpu-blocks', '0',
               '--eviction-policy', 'LRU', '--enable-prefix-caching',
               '--simulator-task-config', str(cfg), '--simulator-output-dir', str(out),
               '--simulator-step-log', str(out/'steps.csv'), '--log-level', 'WARNING']
        if a.mode == 'gpu':
            if 'CUDA_VISIBLE_DEVICES' not in env:
                raise ValueError('Set CUDA_VISIBLE_DEVICES explicitly')
            cmd += ['--device', 'cuda', '--disable-simulation']
            if plan.get('instrument'):
                cmd[1:3] = [str(a.repo/'scripts/aic_timing/instrument_replay.py')]
                env['UNICACHE_INSTRUMENT_OUT'] = str(out)
        else:
            cmd += ['--device', 'cpu', '--simulator-enable-virtual-time',
                    '--simulator-timing', 'aic', '--simulator-aic-system', 'a100_sxm']
            if a.calibration:
                cmd += ['--simulator-timing-calibration', str(a.calibration)]
        (out/'command.json').write_text(json.dumps(cmd, indent=2))
        context = dict(host=os.uname().nodename, python=sys.version,
                       started=time.time(), mode=a.mode,
                       cuda_visible_devices=env.get('CUDA_VISIBLE_DEVICES'),
                       plan_sha256=digest(a.workdir/'plan.json'))
        if a.mode == 'gpu':
            snapshot = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu',
                                       '--format=csv'], capture_output=True, text=True, check=True)
            context['gpu_before'] = snapshot.stdout
        (out/'measurement-context.json').write_text(json.dumps(context, indent=2))
        print('running', job['name'], time.strftime('%Y-%m-%dT%H:%M:%S'), flush=True)
        with (out/'run.log').open('w') as log:
            subprocess.run(cmd, cwd=a.repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        validation = subprocess.run([sys.executable, str(a.repo/'validate_run.py'), str(cfg), str(out)],
                                    cwd=a.repo, capture_output=True, text=True, check=True)
        (out/'validation.txt').write_text(validation.stdout)
        if a.mode == 'gpu':
            snapshot = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu',
                                       '--format=csv'], capture_output=True, text=True, check=True)
            (out/'gpu-after.csv').write_text(snapshot.stdout)
        (out/'validated.json').write_text(json.dumps(dict(job=job, completed=time.time(),
                                                       calibration_sha256=digest(a.calibration) if a.calibration else None)))
        print(validation.stdout, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'run'])
    p.add_argument('--repo', type=Path, required=True, help='pristine pilot checkout with model/bundle/validator')
    p.add_argument('--workdir', type=Path, required=True)
    p.add_argument('--mode', choices=['sim', 'gpu'], default='gpu')
    p.add_argument('--roles', nargs='+', default=['fit', 'ipc', 'heldout-grid', 'heldout-load'])
    p.add_argument('--names', nargs='+')
    p.add_argument('--calibration', type=Path)
    p.add_argument('--seed', type=int, default=8100)
    p.add_argument('--rates', nargs='+', type=float, default=[2, 8, 32])
    a = p.parse_args()
    a.repo = a.repo.resolve(); a.workdir = a.workdir.resolve()
    if a.calibration:
        a.calibration = a.calibration.resolve()
    (prepare if a.action == 'prepare' else run)(a)


if __name__ == '__main__':
    main()

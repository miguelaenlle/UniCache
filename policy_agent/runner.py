"""Policy optimization runner; host evaluator, restricted Claude CLI and Seatbelt-isolated policy workers."""
import argparse
from contextlib import nullcontext
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import threading
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np
import yaml
from policy_agent.bridge import Remote

ROOT = Path(__file__).resolve().parents[1]
ALIASES = {'UniCache': 'SimpleHYBRID'}
POLICIES = ['UniCache', 'LRU', 'LFU', 'FIFO', 'LeCaR', 'ARC', 'WA', 'OPT']
ALL_POLICIES = POLICIES + ['OPT-Online', 'SimpleHYBRID-OPT', 'OFFSET-HEAD', 'OFFSET-TAIL', 'NONE']
TRACE_CONFIGS = {
    'sharegpt': 'TaskData/SharedGPT-multi-turn/tasks_config.yaml',
    'mashqa': 'TaskData/mashqa_data/tasks_config.yaml',
    'agentbank-apps': 'TaskData/AgentBankData/tasks_config.yaml',
    'alfred': 'TaskData/AgentBankData/tasks_config_alfred.yaml',
    'codeparrot': 'TaskData/Codeparrot/tasks_config.yaml',
    # UniCache paper Table 5 mixes (multi-task); datasets missing locally (ToolBench) are dropped.
    'hybrid-t1': 'TaskData/Hybrid/test1/tasks_config.yaml',
    'hybrid-t2': 'TaskData/Hybrid/test2/tasks_config.yaml',
    'hybrid-t3': 'TaskData/Hybrid/test3/tasks_config.yaml',
}
SERVING_MODELS = {'llama-3.2-1b-instruct': 'models/Llama-3.2-1B-Instruct',
                  'llama-3.2-3b-instruct': 'models/Llama-3.2-3B-Instruct'}
PROMPT = '''Improve policy.py to {goal} on the tune split.
Read policy_api.md and run_context.json. Use past and current cache information only.
Check your policy with: python smoke_test.py
You may write custom Python tests and run: python run_local.py tests/my_test.py
Local tests are offline, use no traces, and do not consume submission attempts.
Explain each change briefly in rationale.md, then run:
python submit.py --rationale-file rationale.md
Read the feedback and history.jsonl, then iterate. You get {budget} attempts;
accepted failures count. Eval results are hidden. Your best tune submission is kept.
Finish early: python submit.py --done --reason "<why you are stopping>"
'''
DETAILED_PROMPT = '''Detailed tune feedback: feedback/submission-NNNN-requests.csv has one row per tune request
(session, turn, arrival_s, prompt_tokens, hit_tokens, output_tokens, ttft_s, e2e_s). Session numbers
are anonymous. You may analyse these files with scripts run through run_local.py. The policy itself
must not embed per-request or per-session data from them.
'''
# --prompt-variant guided: four lines appended to prompt.md once the baselines have run. {ref} is the
# UniCache tune mean TTFT from this run's own baseline replay (tune only; no eval or OPT number).
GUIDED_PROMPT = '''Your final policy is judged once on a held-out eval split of the same workload, which you never see. Prefer changes that should generalise over ones that only fit the tune split.
For reference, the best existing heuristic scores {ref:.3f} s mean TTFT on this tune split. Aim to beat it.
When parameter tweaks stop helping, try a structurally different idea before stopping.
Do not assume a miss is unavoidable: different sessions can share prompt prefixes, so first-turn requests can hit too.
'''


def guided_prompt(unicache_tune_ttft):
    return GUIDED_PROMPT.format(ref=unicache_tune_ttft)


DETAIL_COLUMNS = ['session', 'turn', 'arrival_s', 'prompt_tokens', 'hit_tokens', 'output_tokens', 'ttft_s', 'e2e_s']


def tune_detail(parent, metadata, score, salt):
    """Per-request rows of one tune replay, for --feedback detailed.

    Built only from the replay's own outputs. The rows carry no workload label: the trace is one
    workload to the agent. Session keys are replaced by salted numbers so the rows cannot be joined
    to the request ids a policy sees at run time.
    """
    counts, mapping = metadata['request_id_2_hit_count_map'], metadata['request_id_2_conv_key_map']
    hits = {mapping[k]: v for k, v in counts.items()}
    with (parent/'latency_requests.csv').open() as f:
        latency = {r['request_id']: r for r in csv.DictReader(f)}
    if set(latency) != set(hits):
        raise RuntimeError('Trace correctness failed: latency rows and hit accounting cover different requests')
    sessions = sorted({rid.rsplit('_turn_', 1)[0] for rid in hits},
                      key=lambda key: hashlib.sha256((salt + key).encode()).hexdigest())
    number = {key: i for i, key in enumerate(sessions)}
    rows, ttft_sum = [], 0.0
    for rid, lat in latency.items():
        key, turn = rid.rsplit('_turn_', 1)
        hit, prompt = hits[rid]
        ttft = float(lat['ttft_s'])
        ttft_sum += ttft
        rows.append({'session': number[key], 'turn': int(turn), 'arrival_s': round(float(lat['arrival_s']), 3),
                     'prompt_tokens': prompt, 'hit_tokens': hit, 'output_tokens': int(float(lat['output_tokens'])),
                     'ttft_s': round(ttft, 6), 'e2e_s': round(float(lat['e2e_s']), 6)})
    rows.sort(key=lambda r: (r['arrival_s'], r['session'], r['turn']))
    if (len(rows), sum(r['prompt_tokens'] for r in rows), sum(r['hit_tokens'] for r in rows)) != \
            (score['requests'], score['prompt_tokens'], score['hit_tokens']) or abs(ttft_sum/len(rows) - score['ttft_mean_s']) > 1e-9:
        raise RuntimeError('Trace correctness failed: detailed feedback does not add up to the tune score')
    return rows


GOALS = {'hit_ratio': 'increase cache hit ratio',
         'ttft': 'reduce mean time to first token (TTFT, arrival to first token, including queueing)'}
API = '''# Policy interface
Implement class Policy with __init__(), on_event(event), and evict(now).
on_event receives batches in their original order before evict is called.
- add: a block becomes eligible. Fields: block_id, content_hash,
  num_hashed_tokens, plus starting-policy metadata when available:
  last_accessed, access_count, task_type, is_decode.
- remove: block_id is no longer eligible; forget it.
- update: merge supplied fields for an existing block. Some policies emit an
  update without a block_id; ignore that event if not useful.
evict(now) returns an eligible integer block_id, or None to use the starting
policy's unchanged eviction decision. now is simulated seconds.
Only eviction decisions are editable in v1; allocator tracking stays unchanged.
Maintain your own state in Policy. No simulator imports, trace access or network.
Python standard library is available. Each callback batch has 30 seconds.
CPU limit: 600 seconds per policy worker. State resets for each replay.
stdout is reserved for the protocol. Exceptions fail the submission.
'''


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_text(path, text):
    """Replace a file atomically. Shared split files are rewritten at every run's start while other
    runs may be reading them; a reader sees the old or the new file, never a partial one."""
    path = Path(path)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def write(path, data):
    write_text(path, json.dumps(data, indent=2))


def prepare(args):
    trace = getattr(args, 'trace', 'sharegpt')
    config_path = ROOT / TRACE_CONFIGS[trace]
    tasks = yaml.safe_load(config_path.read_text())['tasks']
    if len(tasks) == 1:
        return prepare_task(trace, tasks[0], args.sessions or tasks[0]['max_record'])
    # Multi-task mix: split every task 50/50 by its own session starts, then recombine,
    # so tune and eval each keep the mix and per-task arrival rate (tune + eval = the trace).
    configs, expected = {}, {'tune': {}, 'eval': {}}
    parts, dropped = {'tune': [], 'eval': []}, []
    manifests = []
    for task in tasks:
        path = ROOT / task['data_path']
        if not path.is_file():
            # As scripts/paper_qttft/run_table5.py: configs may point at an 8B-tokenized copy we
            # don't have; the same sessions one level up use the shared Llama-3 tokenizer.
            path = path.parent.parent / path.name
        if not path.is_file():
            dropped.append(task['name'])
            continue
        task = dict(task, data_path=str(path.relative_to(ROOT)))
        sub, exp, man = prepare_task(f"{trace}-{task['name']}", task, task['max_record'])
        for split in parts:
            parts[split] += yaml.safe_load(Path(sub[split]).read_text())['tasks']
            if set(exp[split]) & set(expected[split]):
                raise ValueError('Request ids collide across tasks')
            expected[split].update(exp[split])
        manifests.append(man)
    store = config_path.parent / 'agent-splits' / trace
    store.mkdir(parents=True, exist_ok=True)
    for split, cfg_tasks in parts.items():
        configs[split] = store / f'{split}.yaml'
        write_text(configs[split], yaml.safe_dump({'tasks': cfg_tasks}))
    manifest = {'trace': trace, 'source': str(config_path), 'source_sha256': digest(config_path),
                'dropped_tasks': dropped, 'tasks': manifests,
                'source_session_limit': sum(m['source_session_limit'] for m in manifests),
                'split': '50/50 by session start within each task; whole sessions; independent cold caches',
                'configs': {s: {'path': str(p), 'sha256': digest(p)} for s, p in configs.items()}}
    write(store / 'trace.json', manifest)
    return configs, expected, manifest


def prepare_task(trace, task, count):
    source = (ROOT / task['data_path']).resolve()
    folder = source.parent
    if count < 2:
        raise ValueError('At least two sessions required')
    store = folder / 'agent-splits' / trace / f'v1-{count}'
    store.mkdir(parents=True, exist_ok=True)
    entries = []
    seen = set()
    with source.open() as f:
        for line in f:
            for sid, data in json.loads(line).items():
                if sid in seen or sid != data['id']:
                    raise ValueError('Duplicate or inconsistent session identity')
                seen.add(sid)
                if data['num_turns'] < 1:
                    raise ValueError('Empty session')
                for t in range(1, data['num_turns']+1):
                    turn = data[f'turn_{t}']
                    for field in ('input_ids', 'response_ids'):
                        if not turn[field] or any(type(x) is not int or x < 0 for x in turn[field]):
                            raise ValueError('Invalid token IDs')
                    if len(turn['input_ids']) + len(turn['response_ids']) > 131072:
                        raise ValueError('Unsupported context length; choose a supported source subset explicitly')
                entries.append((sid, data))
            if len(entries) >= count:
                break
    if len(entries) != count:
        raise ValueError('Requested session count is unavailable')
    rng = np.random.default_rng(task['seed']+task['task_id'])
    rng.shuffle(entries)
    arrivals = np.cumsum(np.random.default_rng(task['seed']+task['task_id']).exponential(
        1/task['lambda_rate'], count))
    configs, expected = {}, {}
    for split, lo, hi in [('tune', 0, count//2), ('eval', count//2, count)]:
        records = entries[lo:hi]
        datafile = store / f'{split}.jsonl'
        write_text(datafile, ''.join(json.dumps({sid: data})+'\n' for sid, data in records))
        write(store / f'{split}-session-ids.json', [sid for sid, _ in records])
        frozen = {sid: float(arrivals[i]-arrivals[lo]) for i, (sid, _) in enumerate(entries) if lo <= i < hi}
        cfg = dict(task, data_path=str(datafile), max_record=len(records), frozen_arrivals=frozen)
        configs[split] = store / f'{split}.yaml'
        write_text(configs[split], yaml.safe_dump({'tasks': [cfg]}))
        expected[split] = {f'id_{sid}_turn_{t}': (len(data[f'turn_{t}']['input_ids']),
                                                        len(data[f'turn_{t}']['response_ids']))
                           for sid, data in records for t in range(1, data['num_turns']+1)}
    manifest = {'trace': trace, 'source': str(source), 'source_sha256': digest(source),
                'source_session_limit': count, 'chronology': 'simulated session starts; original generator shuffle/seed',
                'split': '50/50 by session start; whole sessions; independent cold caches',
                'configs': {s: {'path': str(p), 'sha256': digest(p),
                                'data_sha256': digest(store / f'{s}.jsonl')} for s, p in configs.items()}}
    write(store / 'trace.json', manifest)
    return configs, expected, manifest


def objective_value(args, score):
    """Higher is better for selection: hit ratio, or minus mean TTFT."""
    if getattr(args, 'objective', 'hit_ratio') == 'ttft':
        return -score['ttft_mean_s']
    return score['token_weighted_hit_ratio']


class Evaluator:
    def __init__(self, args, out, configs, expected):
        self.args, self.out, self.configs, self.expected = args, out, configs, expected
        self.rows, self.comparisons = [], []
        self.closed = False
        self.salt = os.urandom(16).hex()   # anonymises sessions in detailed feedback; never written out

    def replay(self, policy, split, folder, candidate=None, use_map=None):
        print(f'Replay {policy}/{split}: {folder.name}', flush=True)
        folder.mkdir(parents=True, exist_ok=False)
        completed = folder / 'completed.json'
        disabled_control = policy == 'NONE'
        if candidate and getattr(self.args, 'policy_interface', 'v1') == 'v2':
            from policy_agent.v2_bridge import V2Remote
            probe = V2Remote(Path(candidate).read_text(),
                             {'api_version':2, 'capacity':self.args.gpu_blocks, 'block_size':self.args.block_size},
                             mode_only=True)
            try:
                disabled_control = probe.initial['cache_mode'] == 'disabled'
            finally:
                probe.close()
        env = dict(os.environ, VLLM_USE_V1='0', VLLM_NO_USAGE_STATS='1', PYTHONHASHSEED='0',
                   HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', MPLBACKEND='Agg',
                   COLLECT_TRACE='1' if policy == 'NONE' else '0', UNICACHE_COMPLETIONS=str(completed))
        env.pop('UNICACHE_POLICY_CANDIDATE', None)
        env.pop('UNICACHE_POLICY_INTERFACE', None)
        env.pop('POLICY_AGENT_INTERFACE', None)
        if candidate:
            env['UNICACHE_POLICY_CANDIDATE'] = str(candidate)
            if getattr(self.args, 'policy_interface', 'v1') == 'v2':
                env['UNICACHE_POLICY_INTERFACE'] = 'v2'
        for var in ['MPLCONFIGDIR', 'VLLM_CACHE_ROOT', 'VLLM_CONFIG_ROOT']:
            path = folder / var
            path.mkdir()
            env[var] = str(path)
        cmd = [sys.executable, '-m', 'policy_agent.replay', '--model', str(ROOT/SERVING_MODELS[self.args.serving_model]),
               '--device', 'cpu', '--max-num-seqs', str(getattr(self.args, 'max_num_seqs', 32)), '--max-model-len', '131072', '--block-size', str(self.args.block_size),
               '--simulator-enable-virtual-time', '--simulator-num-gpu-blocks', str(self.args.gpu_blocks),
               '--simulator-num-cpu-blocks', '50000', '--eviction-policy', ALIASES.get(policy, policy),
               '--simulator-ttft', '3.9e-05 * (batch_size ** 0.997) * (max_len ** 1.014)',
               '--simulator-tpot', '.01', '--simulator-output-dir', str(folder),
               '--simulator-task-config', str(self.configs[split]), '--log-level', 'WARNING']
        if not disabled_control:
            cmd.append('--enable-prefix-caching')
        if self.args.timing == 'aic':
            cmd += ['--simulator-timing', 'aic', '--simulator-aic-system', self.args.aic_system]
            if self.args.timing_calibration:
                cmd += ['--simulator-timing-calibration', str(Path(self.args.timing_calibration).resolve())]
        if use_map:
            cmd += ['--opt-block-use-map-path', str(use_map)]
        write(folder/'command.json', cmd)
        with (folder/'run.log').open('w') as log:
            try:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=1800)
            except (subprocess.SubprocessError, OSError) as error:
                tail = (folder/'run.log').read_text()[-10000:]
                # Only policy frames and the final exception reach Claude. Full logs stay private.
                lines = tail.splitlines()
                public = [line for line in lines if line.startswith(('policy_agent.bridge.PolicyFailure:', 'PolicyFailure:'))]
                for index, line in enumerate(lines):
                    if 'File "policy.py"' in line:
                        public.extend(lines[index:index+2])
                if public and lines:
                    public.append(lines[-1])
                raise RuntimeError('\n'.join(public) or 'Replay failed; see private evaluator log') from error
        paths = list(folder.glob('**/summary.json'))
        if len(paths) != 1:
            raise RuntimeError('Expected exactly one simulator summary')
        parent = paths[0].parent
        with (parent/'simulator_data.pkl').open('rb') as f:
            metadata = pickle.load(f)  # Trusted simulator output, never candidate data.
        expected = self.expected[split]
        done = json.loads(completed.read_text())
        if done != {k: v[1] for k, v in expected.items()}:
            raise RuntimeError('Trace correctness failed: completed IDs/response lengths differ')
        actual_prompts = json.loads(completed.with_name('completed-prompts.json').read_text())
        if actual_prompts != {k:v[0] for k,v in expected.items()}:
            raise RuntimeError('Trace correctness failed: completed prompt lengths differ')
        if disabled_control:
            # Upstream omits cache-hit records when prefix caching is disabled.
            # The independent completion ledger still verifies every request and token length.
            return {'token_weighted_hit_ratio':0., 'hit_tokens':0,
                    'prompt_tokens':sum(actual_prompts.values()), 'requests':len(done)}, parent
        counts = metadata['request_id_2_hit_count_map']
        mapping = metadata['request_id_2_conv_key_map']
        if {mapping[k] for k in counts} != set(expected) or len(counts) != len(expected):
            raise RuntimeError('Trace correctness failed: hit accounting omitted/duplicated requests')
        for key, (hit, prompt) in counts.items():
            if prompt != expected[mapping[key]][0] or not 0 <= hit <= prompt:
                raise RuntimeError('Trace correctness failed: token accounting mismatch')
        h = json.loads(paths[0].read_text())['hit_rate_summary']
        hit = sum(v[0] for v in counts.values())
        prompt = sum(v[1] for v in counts.values())
        if h['global_hit_tokens_num'] != hit or h['global_tokens'] != prompt or prompt <= 0:
            raise RuntimeError('Trace correctness failed: aggregate mismatch')
        score = {'token_weighted_hit_ratio': hit/prompt, 'hit_tokens': hit,
                 'prompt_tokens': prompt, 'requests': len(expected)}
        lat_path = parent/'latency_summary.json'
        if lat_path.exists():
            lat = json.loads(lat_path.read_text())
            if self.args.objective == 'ttft' and (lat.get('completed_requests') != len(expected)
                                                  or lat.get('unfinished_requests')):
                raise RuntimeError('Trace correctness failed: latency summary does not cover every request')
            for key, name in [('ttft_s', 'ttft'), ('itl_s', 'itl'), ('e2e_s', 'e2e')]:
                for stat in ('mean', 'p90'):
                    value = (lat.get(key) or {}).get(stat)
                    if value is not None:
                        score[f'{name}_{stat}_s'] = value
        if self.args.objective == 'ttft' and 'ttft_mean_s' not in score:
            raise RuntimeError('TTFT objective but no latency summary was written')
        return score, parent

    def selected(self):
        """The best ok submission by tune score, earliest on ties; None if there is none."""
        valid = [r for r in self.rows if r['status'] == 'ok']
        return max(valid, key=lambda r: (objective_value(self.args, r['tune']), -r['submission'])) if valid else None

    def eval_selected(self):
        """--eval-timing end: after the loop, replay eval once, for the selected submission only.

        Writes only to internal/ and the row; the workspace never sees the result.
        """
        best = self.selected()
        if best is None or 'eval' in best or 'eval_error' in best:
            return
        folder = self.out/'internal'/f"submission-{best['submission']:04d}"
        print(f"Selected submission {best['submission']}: evaluating eval", flush=True)
        try:
            best['eval'], _ = self.replay(self.args.start_policy, 'eval', folder/'eval', folder/'policy.py')
        except Exception as error:
            best['eval_error'] = str(error)

    def artifacts(self):
        best = self.selected()
        if best:
            shutil.copyfile(self.out/'internal'/f"submission-{best['submission']:04d}"/'policy.py', self.out/'policy.py')
        with (self.out/'comparison.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['policy', 'kind', 'submission', 'tune_hit_ratio', 'eval_hit_ratio'])
            for name, scores in self.comparisons:
                w.writerow([name, 'baseline', '', *[scores.get(s, {}).get('token_weighted_hit_ratio', '') for s in ('tune', 'eval')]])
            if best:
                w.writerow(['Agent', 'selected', best['submission'], *[best.get(s, {}).get('token_weighted_hit_ratio', '') for s in ('tune', 'eval')]])
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, split in zip(axes, ['tune', 'eval']):
            points = [r for r in self.rows if split in r]
            ax.plot([r['submission'] for r in points], [100*r[split]['token_weighted_hit_ratio'] for r in points], 'o-', label='Agent')
            for name, scores in self.comparisons:
                if split in scores:
                    ax.axhline(100*scores[split]['token_weighted_hit_ratio'], linestyle='--', alpha=.6, label=name)
            if best and split in best:
                ax.plot(best['submission'], 100*best[split]['token_weighted_hit_ratio'], '*', markersize=14, color='black', label='Selected by tune')
            ax.set(title=split, xlabel='Submission', ylabel='Token-weighted hit ratio (%)')
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[1].legend(fontsize=7, ncol=2 if len(self.comparisons)>8 else 1)
        fig.tight_layout()
        fig.savefig(self.out/'hit-ratio.png')
        plt.close(fig)
        (self.out/'submissions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        write(self.out/'selection.json', {'submission': best['submission'] if best else None})

    def submit(self, source, rationale, number):
        print(f'Submission {number}/{self.args.max_submissions}: evaluating tune', flush=True)
        folder = self.out/'internal'/f'submission-{number:04d}'
        folder.mkdir()
        candidate = folder/'policy.py'
        candidate.write_text(source)
        (folder/'rationale.md').write_text(rationale)
        row = {'submission': number, 'policy_sha256': digest(candidate), 'rationale': rationale,
               'attempts_used': number, 'attempts_remaining': self.args.max_submissions-number}
        detail_rows = None
        try:
            row['tune'], parent = self.replay(self.args.start_policy, 'tune', folder/'tune', candidate)
            if getattr(self.args, 'feedback', 'aggregate') == 'detailed':
                # Tune replay only. The eval replay below never reaches the workspace.
                with (parent/'simulator_data.pkl').open('rb') as f:
                    metadata = pickle.load(f)  # Trusted simulator output, never candidate data.
                detail_rows = tune_detail(parent, metadata, row['tune'], self.salt)
            row['status'] = 'ok'
        except Exception as error:
            row.update(status='validity_failed' if any(x in str(error) for x in ('PolicyTimeout', 'PermissionError')) else 'correctness_failed', error=str(error))
        # --eval-timing end: only submission 0 (needed by the parity check) replays eval here;
        # the selected submission is scored by eval_selected() after the loop.
        eval_now = number == 0 or getattr(self.args, 'eval_timing', 'each') == 'each'
        if row['status'] == 'ok' and eval_now:
            try:
                print(f'Submission {number}: tune hit ratio {row["tune"]["token_weighted_hit_ratio"]:.2%}; evaluating eval', flush=True)
                row['eval'], _ = self.replay(self.args.start_policy, 'eval', folder/'eval', candidate)
            except Exception as error:
                row['eval_error'] = str(error)
        self.rows.append(row)
        public = {k:v for k,v in row.items() if k not in ('eval', 'eval_error')}
        # Remove host paths from errors. Raw traceback remains in internal logs.
        if 'error' in public:
            public['error'] = public['error'].replace(str(self.out), '<evaluator>')
        sandbox = self.out/'sandbox'
        with (sandbox/'history.jsonl').open('a') as f:
            f.write(json.dumps(public)+'\n')
        write(sandbox/'feedback'/f'submission-{number:04d}.json', public)
        if detail_rows is not None and row['status'] == 'ok':
            with (sandbox/'feedback'/f'submission-{number:04d}-requests.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=DETAIL_COLUMNS)
                w.writeheader()
                w.writerows(detail_rows)
        self.artifacts()
        print(f'Submission {number}: {row["status"]}; {row["attempts_remaining"]} attempts left', flush=True)
        return public


def claude_command(sandbox, coding_model):
    claude = shutil.which('claude')
    if not claude:
        raise RuntimeError('Claude CLI not installed')
    normal_auth = os.environ.get('UNICACHE_NORMAL_CLI_AUTH') == '1'
    env = {'PATH':f'{sandbox / "bin"}:/usr/bin:/bin:/opt/homebrew/bin',
           'HOME':os.environ['HOME'] if normal_auth else str(sandbox/'home'),
           'TMPDIR':str(sandbox/'tmp'), 'PYTHONNOUSERSITE':'1',
           'CLAUDE_CODE_DISABLE_BACKGROUND_TASKS':'1',
           'BASH_DEFAULT_TIMEOUT_MS':'1800000', 'BASH_MAX_TIMEOUT_MS':'1800000'}
    if normal_auth:
        for key in ('USER', 'LOGNAME', 'SHELL', '__CF_USER_TEXT_ENCODING'):
            if os.environ.get(key):
                env[key] = os.environ[key]
    for key in ['ANTHROPIC_API_KEY','CLAUDE_CODE_OAUTH_TOKEN']:
        if os.environ.get(key):
            env[key] = os.environ[key]
    cmd = [claude,'--print','--output-format','stream-json','--verbose','--model',coding_model.split(':',1)[1],
           '--restricted','--safe-mode','--no-session-persistence','--debug-file','/dev/null','--permission-mode','dontAsk','--permission-prompts','none','--setting-sources','','--strict-mcp-config','--mcp-config','{"mcpServers":{}}',
           '--tools','Read,Edit,Write,Bash','--allowedTools','Read,Edit,Write,Bash(python submit.py *),Bash(python smoke_test.py),Bash(python run_local.py *)',
           '--disallowedTools','Edit(./bin/**),Write(./bin/**),Edit(./bin),Write(./bin)',
           '--append-system-prompt',(sandbox/'prompt.md').read_text(),
           'Read policy_api.md, run_context.json and policy.py. Follow the task prompt.']
    return cmd, env


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['run'])
    p.add_argument('--trace', choices=list(TRACE_CONFIGS), required=True)
    p.add_argument('--serving_model', choices=list(SERVING_MODELS), required=True)
    p.add_argument('--coding_model', default='claude:opus')
    p.add_argument('--start-policy', choices=[x for x in ALL_POLICIES if x not in ('OPT', 'NONE')], default='UniCache')
    p.add_argument('--policy-interface', choices=['v1', 'v2'], default='v1',
                   help='v2 owns all policy bookkeeping and requires an explicit victim')
    p.add_argument('--compare', default=','.join(POLICIES), help='Comma-separated policies, all, or empty string')
    p.add_argument('--require-baselines', nargs='+', choices=ALL_POLICIES, default=[], help='Do not start Claude unless these baselines pass both splits')
    p.add_argument('--max-submissions', type=int, default=30)
    p.add_argument('--debug', action='store_true', help='Save the full Claude event stream to claude.log')
    p.add_argument('--normal-cli-auth', action='store_true',
                   help='Use the normal Claude CLI login with personal customizations disabled')
    p.add_argument('--prepare-only', action='store_true', help='Build sandbox and splits without simulations or Claude')
    p.add_argument('--sessions', type=int, help='Explicit source subset override; default authors standalone limit (1000)')
    p.add_argument('--gpu-blocks', type=int, default=50000)
    p.add_argument('--block-size', type=int, default=8, help='KV block size in tokens (sim2real GPU runs use 16)')
    p.add_argument('--objective', choices=['hit_ratio', 'ttft'], default='hit_ratio',
                   help='What the agent optimizes and what selects the best tune submission')
    p.add_argument('--timing', choices=['legacy', 'aic'], default='legacy',
                   help='Simulator step-time model; ttft needs aic (legacy charges every prefill fully)')
    p.add_argument('--aic-system', default='h100_sxm')
    p.add_argument('--timing-calibration', help='Calibration JSON for --timing aic (e.g. calibrations/gh200-...json)')
    p.add_argument('--slice-sessions', type=int,
                   help='Use only the first K sessions (by simulated start) of each split, in run-local copies')
    p.add_argument('--feedback', choices=['aggregate', 'detailed'], default='aggregate',
                   help='Tune feedback returned to the coding agent: aggregate scores only (default), or also '
                        'a per-request CSV of the tune replay, with no workload labels (needs --objective ttft)')
    p.add_argument('--eval-timing', choices=['each', 'end'], default='each',
                   help='each: replay eval after every submission (default); end: agent submissions replay tune '
                        'only, and eval is replayed once for the selected submission after the loop')
    p.add_argument('--prompt-variant', choices=['default', 'guided'], default='default',
                   help='guided: append four lines to prompt.md (generalise; the UniCache tune mean TTFT from '
                        "this run's baseline as a reference; try structural ideas; first turns can hit too). "
                        'Needs --objective ttft and UniCache in --compare')
    p.add_argument('--max-num-seqs', type=int, default=32,
                   help="Engine batch cap (UniCache's scripts use 32; vLLM's default is 256)")
    p.add_argument('--load', type=float, default=1.0,
                   help='Replay k times faster: session starts x k and multi-turn think times / k '
                        '(lognormal mu - ln k), as scripts/paper_qttft/run_table5.py --load')
    p.add_argument('--arrival-scale', type=float, default=1.0,
                   help='Multiply first-turn arrival times (<1 raises load). Applied to this run\'s own split copies')
    args = p.parse_args()
    if args.objective == 'ttft' and args.timing != 'aic':
        p.error('--objective ttft needs --timing aic')
    if args.feedback == 'detailed' and args.objective != 'ttft':
        p.error('--feedback detailed needs --objective ttft')
    if args.arrival_scale <= 0 or args.load <= 0:
        p.error('--arrival-scale and --load must be positive')
    if not args.coding_model.startswith('claude:') or not args.coding_model.split(':',1)[1]:
        p.error('Only claude:<model> is supported')
    if args.max_submissions < 1 or args.gpu_blocks < 1:
        p.error('Budget and cache capacity must be positive')
    comparisons = list(ALL_POLICIES) if args.compare == 'all' else (args.compare.split(',') if args.compare else [])
    if args.prompt_variant == 'guided' and (args.objective != 'ttft' or 'UniCache' not in comparisons):
        p.error('--prompt-variant guided needs --objective ttft and UniCache in --compare')
    if any(x not in ALL_POLICIES for x in comparisons):
        p.error('Unsupported comparison policy')
    if any(x not in comparisons and x != args.start_policy for x in args.require_baselines):
        p.error('Required baselines must also be selected for comparison')
    if sys.version_info < (3,12):
        p.error('Use the Python 3.12 simulator environment')
    if not Path('/usr/bin/sandbox-exec').exists():
        p.error('V1 currently requires macOS Seatbelt; no unsafe fallback')
    if args.normal_cli_auth and not args.prepare_only:
        auth = subprocess.run(['claude','auth','status'], capture_output=True, text=True, check=True)
        if not json.loads(auth.stdout).get('loggedIn'):
            p.error('Run claude auth login first')
        os.environ['UNICACHE_NORMAL_CLI_AUTH'] = '1'
    if not args.prepare_only and not args.normal_cli_auth and not (os.environ.get('ANTHROPIC_API_KEY') or os.environ.get('CLAUDE_CODE_OAUTH_TOKEN')):
        p.error('Export ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN for the isolated Claude CLI, or use --prepare-only')
    configs, expected, manifest = prepare(args)
    stamp = datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d/%H%M%S-%f')
    out = ROOT/'result/policy-agent'/(stamp + '-' + args.trace)
    sandbox = out/'sandbox'
    for name in ['feedback', 'requests', 'home', 'tmp', 'bin', 'tests', 'local-output']:
        (sandbox/name).mkdir(parents=True, exist_ok=True)
    (out/'internal').mkdir()
    if args.arrival_scale != 1.0 or args.slice_sessions or args.load != 1.0:
        # Never modify the shared split files: slice and/or scale run-local copies.
        local = out/'internal'/'splits'
        local.mkdir()
        for split, path in list(configs.items()):
            tasks = yaml.safe_load(Path(path).read_text())
            for t in tasks['tasks']:
                arrivals = t['frozen_arrivals']
                if args.slice_sessions:
                    # First K sessions by simulated start, as scripts/sim2real/build_subsets.py
                    # cuts the sim2real subsets (the eval slice equals <trace>@K there).
                    keep = sorted(arrivals, key=lambda sid: (arrivals[sid], sid))[:args.slice_sessions]
                    if len(keep) < args.slice_sessions:
                        raise SystemExit(f'--slice-sessions {args.slice_sessions} exceeds the {split} split')
                    keep_set = set(keep)
                    data = local/f'{split}.jsonl'
                    with open(t['data_path']) as src, data.open('w') as dst:
                        for line in src:
                            if next(iter(json.loads(line))) in keep_set:
                                dst.write(line)
                    t['data_path'], t['max_record'] = str(data), len(keep)
                    arrivals = {sid: arrivals[sid] for sid in keep}
                    expected[split] = {k: v for k, v in expected[split].items()
                                       if k.split('_turn_')[0][len('id_'):] in keep_set}
                t['frozen_arrivals'] = {k: v*args.arrival_scale/args.load for k, v in arrivals.items()}
                if args.load != 1.0 and float(t.get('sigma') or 0) > 0:
                    t['mu'] = float(t['mu']) - math.log(args.load)
            configs[split] = local/f'{split}.yaml'
            configs[split].write_text(yaml.safe_dump(tasks))
    from policy_agent.client_python import install_client_python
    install_client_python(sandbox)
    for name in ['submit.py', 'local_client.py', 'run_local.py', 'smoke_test.py']:
        shutil.copyfile(ROOT/'policy_agent'/name, sandbox/name)
    if args.policy_interface == 'v2':
        from policy_agent.v2_policies import source_for_policy
        (sandbox/'policy.py').write_text(source_for_policy(args.start_policy))
    else:
        shutil.copyfile(ROOT/'policy_agent/starter.py', sandbox/'policy.py')
    (sandbox/'rationale.md').write_text('Keep the starting policy unchanged.\n')
    detailed = args.feedback == 'detailed'
    (sandbox/'prompt.md').write_text(PROMPT.format(budget=args.max_submissions, goal=GOALS[args.objective])
                                    + (DETAILED_PROMPT if detailed else ''))
    api = (ROOT/'policy_agent/v2_api.md').read_text() if args.policy_interface == 'v2' else API
    if detailed:
        api = api.replace('Only aggregate tune feedback is returned.',
                          'Tune feedback is returned in aggregate and per request.')
    (sandbox/'policy_api.md').write_text(api)
    (sandbox/'history.jsonl').touch()
    write(sandbox/'run_context.json', {'trace':args.trace, 'serving_model':args.serving_model,
          'starting_policy':args.start_policy, 'policy_interface':args.policy_interface,
          'max_submissions':args.max_submissions,
          'block_size':args.block_size, 'gpu_blocks':args.gpu_blocks, 'cpu_blocks':50000,
          'objective':args.objective, 'timing':args.timing, 'arrival_scale':args.arrival_scale, 'load':args.load, 'max_num_seqs':args.max_num_seqs,
          'slice_sessions':args.slice_sessions,
          'split':'50/50 by simulated session start, whole sessions, cold caches',
          'tune_requests':len(expected['tune']), 'source_session_limit':manifest['source_session_limit'],
          **({'feedback':'detailed'} if detailed else {}),   # absent in the default mode, as before
          **({'prompt_variant':args.prompt_variant} if args.prompt_variant != 'default' else {})})
    write(out/'run.json', {'args':vars(args), 'trace':manifest,
          'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'python':sys.version, 'model_checksums':{str(x.relative_to(ROOT)):digest(x) for x in (ROOT/SERVING_MODELS[args.serving_model]).glob('*.json')},
          'limitations':[('v1 retains starting-policy tracking hooks; None delegates unchanged.'
                           if args.policy_interface == 'v1' else
                           'v2 uses a fixed LRU physical scaffold; its derived metadata is ignored by the editable worker.'),
                        'Claude uses restricted tool permissions, not OS isolation; web tools disabled and Bash limited to submission and offline local-test clients. API network remains available.',
                        'Worker has CPU and callback deadlines; strict resident-memory cap not implemented.',
                        'Original virtual-time gap generation is completion-relative, not a fixed wall-clock replay.']})
    print(f'Results: {out}', flush=True)
    if args.prepare_only:
        print('Prepared only; no simulations or Claude calls made.')
        return
    # Fail closed if OS isolation cannot be activated, before spending on Claude.
    if args.policy_interface == 'v2':
        from policy_agent.v2_bridge import V2Remote
        probe = V2Remote((sandbox/'policy.py').read_text(),
                         {'api_version':2, 'capacity':args.gpu_blocks, 'block_size':args.block_size},
                         mode_only=True)
    else:
        probe = Remote((ROOT/'policy_agent/starter.py').read_text())
    probe.close()
    evaluator = Evaluator(args,out,configs,expected)
    profiles = {}
    for policy in dict.fromkeys([args.start_policy, *comparisons]):
        scores = {}
        for split in ['tune','eval']:
            print(f'Baseline {policy}/{split}', flush=True)
            basefolder = out/'internal'/'baselines'/policy/split
            use_map = None
            try:
                if policy == 'OPT':
                    profile_score, parent = evaluator.replay('NONE',split,basefolder/'profile')
                    profiles[split] = profile_score
                    use_map = parent/'use_map.json'
                if policy == 'NONE' and split in profiles:
                    scores[split] = profiles[split]
                else:
                    scores[split], _ = evaluator.replay(policy,split,basefolder/'replay',use_map=use_map)
            except Exception as error:
                if policy == args.start_policy:
                    raise
                scores[split + '_error'] = str(error)
        write(out/'baseline-results.json', dict(evaluator.comparisons + [(policy,scores)]))
        evaluator.comparisons.append((policy,scores))
    for required in args.require_baselines:
        if not all(split in dict(evaluator.comparisons)[required] for split in ('tune', 'eval')):
            write(out/'stop.json', {'reason':'required_baseline_failed','policy':required})
            evaluator.artifacts()
            raise RuntimeError(f'Required baseline {required} failed; refusing to start Claude. See baseline-results.json.')
    zero = evaluator.submit((sandbox/'policy.py').read_text(), 'Unchanged starting policy',0)
    baseline = dict(evaluator.comparisons)[args.start_policy]
    # Parity = the editable controller makes the same eviction decisions as the built-in
    # starting policy. Compare the deterministic cache fields only: latency fields differ by
    # design (the sandboxed controller pays IPC CPU time, and --timing aic charges measured CPU).
    parity_keys = ('token_weighted_hit_ratio', 'hit_tokens', 'prompt_tokens', 'requests')
    if args.objective == 'ttft' and not args.timing_calibration:
        # Without a calibration file no policy CPU time is charged to the simulated clock, so the
        # sandboxed starting policy must also reproduce the built-in policy's TTFT exactly.
        parity_keys += ('ttft_mean_s', 'ttft_p90_s')
    if any({k: (evaluator.rows[0].get(s) or {}).get(k) for k in parity_keys} !=
           {k: baseline[s].get(k) for k in parity_keys} for s in ['tune','eval']):
        raise RuntimeError('Starting-controller parity failed; refusing to launch Claude')
    if args.prompt_variant == 'guided':
        # Filled in only now, from this run's own UniCache tune replay, before Claude starts.
        with (sandbox/'prompt.md').open('a') as f:
            f.write(guided_prompt(dict(evaluator.comparisons)['UniCache']['tune']['ttft_mean_s']))
    stop = threading.Event()
    def serve():
        while not stop.is_set():
            for request in sorted((sandbox/'requests').glob('*.json')):
                response = sandbox/'feedback'/request.name
                # Spool directories are writable by clients. Never follow a
                # symlink they create into private evaluator files.
                if not response.resolve().is_relative_to(sandbox.resolve()):
                    print('ERROR: feedback path leaves the coding workspace', flush=True)
                    continue
                if response.exists():
                    continue
                try:
                    if not request.resolve().is_relative_to(sandbox.resolve()):
                        raise ValueError('Request path leaves the coding workspace')
                    if request.stat().st_size > 1024*1024:
                        raise ValueError('Request exceeds 1 MiB')
                    if request.is_symlink():
                        raise ValueError('Symlink requests are not permitted')
                    message = json.loads(request.read_text())
                    if message.get('action') in ('local_test','smoke_test'):
                        from policy_agent.local_runner import run_test
                        print(f'Local test: {message.get("script", "built-in smoke test")}', flush=True)
                        write(response, run_test(sandbox,message))
                        continue
                    n = len(evaluator.rows)
                    if evaluator.closed or n > args.max_submissions:
                        raise ValueError('Submission budget exhausted or run closed')
                    if message.get('done'):
                        evaluator.closed = True
                        write(out/'stop.json', {'reason': str(message.get('reason','done'))})
                        write(response, {'ok':True,'output':'Run completed. Best tune submission selected.'})
                        continue
                    if not isinstance(message.get('source'),str) or not str(message.get('rationale','')).strip():
                        raise ValueError('Source and rationale required')
                    row = evaluator.submit(message['source'],message['rationale'],n)
                    text = f"Submission {n}: {row['status'].replace('_',' ').upper()}\n"
                    if 'tune' in row:
                        h = row['tune']
                        if args.objective == 'ttft':
                            text += f"Tune mean TTFT: {h['ttft_mean_s']*1000:.2f} ms (p90 {h.get('ttft_p90_s', float('nan'))*1000:.2f} ms)\n"
                        text += f"Tune hit ratio: {h['token_weighted_hit_ratio']:.2%}\nHit tokens: {h['hit_tokens']:,} / {h['prompt_tokens']:,}\nRequests: {h['requests']:,}\n"
                    if 'error' in row:
                        text += '\n'+row['error']+'\n'
                    text += f"Attempts left: {row['attempts_remaining']}\nFeedback: feedback/submission-{n:04d}.json"
                    if args.feedback == 'detailed' and row['status'] == 'ok':
                        text += f"\nPer-request rows: feedback/submission-{n:04d}-requests.csv"
                    write(response, {'ok':row['status']=='ok','output':text})
                    if n == args.max_submissions:
                        evaluator.closed = True
                except Exception as error:
                    write(response, {'ok':False,'output':str(error)})
            time.sleep(.2)
    thread = threading.Thread(target=serve,daemon=True)
    thread.start()
    cmd, env = claude_command(sandbox, args.coding_model)
    try:
        with ((out/'claude.log').open('w') if args.debug else nullcontext(None)) as log:
            print(f'Starting {args.coding_model}; streaming activity to terminal' + (' and claude.log' if args.debug else ' (agent log disabled)'), flush=True)
            # Stream CLI events through the host, keeping logs outside Claude's working directory.
            process = subprocess.Popen(cmd,cwd=sandbox,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT,text=True,bufsize=1)
            first_output = threading.Event()
            def stream():
                for line in process.stdout:
                    first_output.set()
                    if log is not None:
                        log.write(line)
                        log.flush()
                    try:
                        event = json.loads(line)
                        if event.get('type') == 'assistant':
                            for item in event.get('message',{}).get('content',[]):
                                if item.get('type') == 'text':
                                    print('[Claude] ' + item['text'], flush=True)
                                elif item.get('type') == 'tool_use':
                                    print('[Claude] ' + item.get('name','tool') + ': ' + str(item.get('input',{}))[:350], flush=True)
                        elif event.get('type') == 'result':
                            print('[Claude] ' + str(event.get('result',event.get('errors',event.get('subtype','finished')))), flush=True)
                        elif event.get('type') == 'system':
                            print('[Claude] ' + event.get('subtype','status'), flush=True)
                    except ValueError:
                        print('[Claude] ' + line.rstrip(), flush=True)
            reader = threading.Thread(target=stream,daemon=True)
            reader.start()
            closed_at = None
            started_at = time.monotonic()
            while process.poll() is None:
                if not first_output.is_set() and time.monotonic()-started_at > 90:
                    print('Claude emitted no startup output within 90 seconds; stopping. Use --debug for full agent logging.', flush=True)
                    write(out/'stop.json', {'reason':'claude_startup_timeout'})
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    break
                if evaluator.closed:
                    closed_at = closed_at or time.monotonic()
                    if time.monotonic()-closed_at > 10:
                        process.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                        break
                time.sleep(.5)
            status = process.wait()
            reader.join(timeout=5)
        if not (out/'stop.json').exists():
            write(out/'stop.json', {'reason':'budget' if evaluator.closed else ('agent_exit' if status==0 else 'agent_error'), 'exit_code':status})
    finally:
        if 'process' in locals() and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        stop.set()
        thread.join()
        if args.eval_timing == 'end':
            evaluator.eval_selected()
        evaluator.artifacts()
    print(f'Finished. Results: {out}')


if __name__ == '__main__':
    main()

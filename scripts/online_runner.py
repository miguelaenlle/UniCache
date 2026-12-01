"""Online policy adaptation runner.

Runs the agent over a sequence of workload windows.  For each window:
  1. The agent optimises policy.py on the PAST window (tune).
  2. The best policy is scored on the NEXT window (deploy/eval) — hidden from the agent.
  3. If the adapted policy beats the carried one on tune, it replaces it;
     otherwise the carried policy is forwarded unchanged.
  4. A short summary of each window is accumulated in experience.md and
     prepended to the next window's agent prompt.

Approximate cold-cache model: each window replay starts with an empty KV cache.
Policy code (and the agent's written experience) carry across windows; cache state
does not.  This is a known simplification — document it in results.

Usage
-----
  python scripts/online_runner.py \\
      --trace result/online-trace/pilot-4w \\
      --serving-model llama-3.2-1b-instruct \\
      --coding-model claude:opus \\
      --start-policy LRU \\
      --policy-interface v2 \\
      --max-submissions 10 \\
      --gpu-blocks 50000
"""
import argparse
import concurrent.futures
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy_agent.client_python import install_client_python
from policy_agent.runner import API, ALIASES, Evaluator, claude_command, digest, write
from policy_agent.window_slicer import WindowSlicer

# Experience is capped at this many past windows to keep the prompt manageable.
_EXPERIENCE_WINDOW_CAP = 3

ONLINE_PROMPT = """\
You are adapting a KV-cache eviction policy to a live, shifting workload.
This is window {window_id} of a multi-window online run.
Current window workload: {tune_workload}.
Deployment (next) window workload: unknown — it may differ.
{time_limit_line}
Read policy_api.md and run_context.json. Use past and current cache information only.
Check your policy with: python smoke_test.py
You may write custom Python tests and run: python run_local.py tests/my_test.py

Free exploration — does NOT count against your {budget}-attempt budget:
  python fast_submit.py [--policy-file path/to/variant.py]
      Runs on the tune window; tests policy.py by default. Free: use it without hesitation.
  python submit_batch.py --policies '[{{"name":"x","file":"path.py"}},...]'
      Runs up to 4 policies sequentially in one call; returns all results ranked by hit ratio.
      Convenient for comparing variants. Free exploration budget: {fast_budget} attempts total.

Official submission — counts against your {budget}-attempt budget:
  python submit.py --rationale-file rationale.md
      Your best official submission by tune score is kept.
  python submit.py --done --reason "<why stopping>"

Workflow: use fast_submit / submit_batch to explore variants freely, then confirm
the best with submit.py. Free and official results are identical in accuracy —
the only difference is budget cost. Explore broadly before committing.
{experience_section}"""


def _build_experience_section(entries):
    if not entries:
        return ''
    body = '\n\n---\n\n'.join(entries[:_EXPERIENCE_WINDOW_CAP])
    return f'\nPast-window experience (most recent first):\n{body}\n'


def _window_summary(window_id, tune_workload, deploy_workload,
                    tune_score, deploy_score, lru_deploy, unicache_deploy,
                    adapted, submissions_used, rationale):
    lines = [
        f'Window {window_id}: tuned on {tune_workload}, deployed to {deploy_workload}',
        f'  Tune hit ratio : {tune_score:.2%}',
        f'  Deploy hit ratio: agent {deploy_score:.2%} | LRU {lru_deploy:.2%} | UniCache {unicache_deploy:.2%}',
        f'  Decision: {"adapted" if adapted else "carried prior policy (no improvement on tune)"}',
        f'  Submissions used: {submissions_used}',
    ]
    if rationale:
        short = rationale.strip()[:300].replace('\n', ' ')
        lines.append(f'  Agent rationale: {short}{"..." if len(rationale) > 300 else ""}')
    return '\n'.join(lines)


def _setup_sandbox(wout, wsandbox, args, window_id, tune_workload, carry_policy,
                   experience_section, fast_budget=0):
    for name in ['feedback', 'requests', 'home', 'tmp', 'bin', 'tests', 'local-output']:
        (wsandbox / name).mkdir(parents=True, exist_ok=True)
    (wout / 'internal').mkdir(exist_ok=True)

    install_client_python(wsandbox)
    for name in ['submit.py', 'local_client.py', 'run_local.py', 'smoke_test.py',
                 'fast_submit.py', 'submit_batch.py']:
        shutil.copyfile(ROOT / 'policy_agent' / name, wsandbox / name)

    if args.policy_interface == 'v2':
        from policy_agent.v2_policies import source_for_policy
        if carry_policy and carry_policy.exists():
            (wsandbox / 'policy.py').write_text(carry_policy.read_text())
        else:
            (wsandbox / 'policy.py').write_text(source_for_policy(args.start_policy))
    else:
        if carry_policy and carry_policy.exists():
            shutil.copyfile(carry_policy, wsandbox / 'policy.py')
        else:
            shutil.copyfile(ROOT / 'policy_agent/starter.py', wsandbox / 'policy.py')

    (wsandbox / 'rationale.md').write_text('Keep the starting policy unchanged.\n')
    (wsandbox / 'history.jsonl').touch()

    tl = getattr(args, 'time_limit', None)
    time_limit_line = f'Time limit: {tl // 60} minutes from now. Submit your best policy before it expires.\n' if tl else ''
    prompt = ONLINE_PROMPT.format(
        window_id=window_id,
        tune_workload=tune_workload,
        budget=args.max_submissions,
        fast_budget=fast_budget,
        time_limit_line=time_limit_line,
        experience_section=experience_section,
    )
    (wsandbox / 'prompt.md').write_text(prompt)
    (wsandbox / 'policy_api.md').write_text(
        (ROOT / 'policy_agent/v2_api.md').read_text()
        if args.policy_interface == 'v2' else API
    )


def _run_fast_replay(ev_args, fast_config, fast_expected, candidate_path, replay_folder):
    """Run one replay on the fast sub-trace. replay_folder must not exist yet."""
    try:
        ev = Evaluator(
            ev_args,
            replay_folder.parent,
            configs={'tune': fast_config, 'eval': fast_config},
            expected={'tune': fast_expected, 'eval': fast_expected},
        )
        score, _ = ev.replay(ev_args.start_policy, 'tune', replay_folder, candidate_path)
        return {'status': 'ok', 'score': score}
    except Exception as e:
        msg = str(e)[:400].replace(str(ROOT), '<repo>').replace(str(replay_folder.parents[3]), '<run>')
        return {'status': 'failed', 'error': msg}


def _make_fast_config(tune_config, tune_expected, n_sessions, fast_dir):
    """Build a small sub-sampled replay config for fast exploration.

    Picks the N shortest sessions (by total token count) to minimise wall time.
    Returns (config_path, expected_dict) for use with Evaluator.replay().
    """
    import yaml as _yaml
    fast_dir = Path(fast_dir)
    fast_dir.mkdir(parents=True, exist_ok=True)
    cfg = _yaml.safe_load(Path(tune_config).read_text())
    task = cfg['tasks'][0]
    sessions_path = Path(task['data_path'])
    all_sessions = {}
    with open(sessions_path) as f:
        for line in f:
            all_sessions.update(json.loads(line))
    if not all_sessions:
        raise ValueError('No sessions available for fast sub-trace')
    # Pick shortest by total token count so the fast replay is actually fast.
    by_len = sorted(all_sessions.items(),
                    key=lambda kv: sum(len(kv[1][f'turn_{t}']['input_ids'])
                                       + len(kv[1][f'turn_{t}']['response_ids'])
                                       for t in range(1, kv[1]['num_turns'] + 1)))
    sessions = dict(by_len[:n_sessions])
    if not sessions:
        raise ValueError('No sessions available for fast sub-trace')
    kept_ids = set(sessions.keys())
    fast_sessions_file = fast_dir / 'sessions.jsonl'
    with open(fast_sessions_file, 'w') as f:
        for sid, data in sessions.items():
            f.write(json.dumps({sid: data}) + '\n')
    task['data_path'] = str(fast_sessions_file)
    task['frozen_arrivals'] = {k: v for k, v in task['frozen_arrivals'].items() if k in kept_ids}
    task['max_record'] = len(sessions)
    fast_config_path = fast_dir / 'tasks_config.yaml'
    fast_config_path.write_text(_yaml.safe_dump(cfg))
    fast_expected = {}
    for sid, data in sessions.items():
        for t in range(1, data['num_turns'] + 1):
            turn = data[f'turn_{t}']
            fast_expected[f'id_{sid}_turn_{t}'] = (
                len(turn['input_ids']), len(turn['response_ids']))
    return fast_config_path, fast_expected


def _launch_claude(args, evaluator, wsandbox, wout, time_limit_s=None,
                   fast_config=None, fast_expected=None, fast_budget=0, ev_args=None,
                   batch_workers=1):
    """Run Claude in the sandbox; block until it exits, budget exhausted, or time limit hit."""
    cmd, env = claude_command(wsandbox, args.coding_model)
    stop = threading.Event()
    fast_used_count = 0

    def serve():
        nonlocal fast_used_count
        while not stop.is_set():
            for req_path in sorted((wsandbox / 'requests').glob('*.json')):
                resp_path = wsandbox / 'feedback' / req_path.name
                if not resp_path.resolve().is_relative_to(wsandbox.resolve()):
                    continue
                if resp_path.exists():
                    continue
                try:
                    if not req_path.resolve().is_relative_to(wsandbox.resolve()):
                        raise ValueError('Request path leaves workspace')
                    if req_path.stat().st_size > 1024 * 1024:
                        raise ValueError('Request exceeds 1 MiB')
                    if req_path.is_symlink():
                        raise ValueError('Symlink requests not permitted')
                    message = json.loads(req_path.read_text())
                    if message.get('action') in ('local_test', 'smoke_test'):
                        from policy_agent.local_runner import run_test
                        write(resp_path, run_test(wsandbox, message))
                        continue
                    if message.get('action') == 'fast_submit':
                        if fast_config is None:
                            raise ValueError('Fast replay not configured; run without --fast-sessions to disable')
                        if fast_used_count >= fast_budget:
                            raise ValueError(f'Fast budget exhausted ({fast_budget} used)')
                        source = message.get('source')
                        if not isinstance(source, str):
                            raise ValueError('source required')
                        idx = fast_used_count
                        fast_used_count += 1
                        parent = wout / 'internal' / 'fast' / f'fast_{idx:04d}'
                        parent.mkdir(parents=True, exist_ok=True)
                        cp = parent / 'policy.py'
                        cp.write_text(source)
                        name = str(message.get('name', 'policy'))[:40]
                        r = _run_fast_replay(ev_args, fast_config, fast_expected,
                                             cp, parent / 'replay')
                        if r['status'] == 'ok':
                            h = r['score']
                            text = (f"Fast replay ({name}):\n"
                                    f"  Tune hit ratio : {h['token_weighted_hit_ratio']:.2%}\n"
                                    f"  Requests       : {h['requests']}\n"
                                    f"  Fast remaining : {fast_budget - fast_used_count}\n")
                            write(resp_path, {'ok': True, 'output': text,
                                              'tune_hit_ratio': h['token_weighted_hit_ratio']})
                        else:
                            write(resp_path, {'ok': False,
                                              'output': (f"Fast replay failed: {r['error']}\n"
                                                         f"Fast remaining: {fast_budget - fast_used_count}\n")})
                        continue
                    if message.get('action') == 'batch_fast_submit':
                        if fast_config is None:
                            raise ValueError('Fast replay not configured')
                        policies = message.get('policies', [])
                        if not isinstance(policies, list) or not policies:
                            raise ValueError('policies must be a non-empty list')
                        n_pol = len(policies)
                        if n_pol > 4:
                            raise ValueError('Max 4 policies per batch')
                        remaining = fast_budget - fast_used_count
                        if n_pol > remaining:
                            raise ValueError(f'Only {remaining} fast attempts left; {n_pol} requested')
                        base_idx = fast_used_count
                        fast_used_count += n_pol

                        def _run_one(idx_pol, _base=base_idx):
                            idx, pol = idx_pol
                            parent = wout / 'internal' / 'fast' / f'fast_{_base + idx:04d}'
                            parent.mkdir(parents=True, exist_ok=True)
                            cp = parent / 'policy.py'
                            cp.write_text(pol['source'])
                            return _run_fast_replay(ev_args, fast_config, fast_expected,
                                                    cp, parent / 'replay')

                        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_workers) as pool:
                            results = list(pool.map(_run_one, enumerate(policies)))

                        lines = []
                        for pol, r in zip(policies, results):
                            nm = str(pol.get('name', '?'))[:30]
                            if r['status'] == 'ok':
                                lines.append(f"  {nm}: {r['score']['token_weighted_hit_ratio']:.2%}")
                            else:
                                lines.append(f"  {nm}: FAILED — {r['error'][:80]}")
                        ok_res = [(pol, r) for pol, r in zip(policies, results)
                                  if r['status'] == 'ok']
                        if ok_res:
                            ok_res.sort(key=lambda pr: -pr[1]['score']['token_weighted_hit_ratio'])
                            best_nm = str(ok_res[0][0].get('name', '?'))[:30]
                            best_hr = ok_res[0][1]['score']['token_weighted_hit_ratio']
                            lines.append(f"Best: {best_nm} at {best_hr:.2%}")
                        lines.append(f"Fast remaining: {fast_budget - fast_used_count}")
                        out_results = []
                        for pol, r in zip(policies, results):
                            entry = {'name': str(pol.get('name', '?'))}
                            if r['status'] == 'ok':
                                entry.update(status='ok',
                                             tune_hit_ratio=r['score']['token_weighted_hit_ratio'])
                            else:
                                entry.update(status='failed', error=r['error'][:200])
                            out_results.append(entry)
                        write(resp_path, {
                            'ok': True,
                            'output': 'Batch fast replay results:\n' + '\n'.join(lines),
                            'results': out_results,
                        })
                        continue
                    n = len(evaluator.rows)
                    if evaluator.closed or n > args.max_submissions:
                        raise ValueError('Budget exhausted or run closed')
                    if message.get('done'):
                        evaluator.closed = True
                        write(wout / 'stop.json', {'reason': str(message.get('reason', 'done'))})
                        write(resp_path, {'ok': True, 'output': 'Run completed.'})
                        continue
                    if not isinstance(message.get('source'), str) or not str(message.get('rationale', '')).strip():
                        raise ValueError('Source and rationale required')
                    row = evaluator.submit(message['source'], message['rationale'], n)
                    text = f"Submission {n}: {row['status'].replace('_', ' ').upper()}\n"
                    if 'tune' in row:
                        h = row['tune']
                        text += (f"Tune hit ratio: {h['token_weighted_hit_ratio']:.2%}\n"
                                 f"Hit tokens: {h['hit_tokens']:,} / {h['prompt_tokens']:,}\n"
                                 f"Requests: {h['requests']:,}\n")
                    if 'error' in row:
                        text += '\n' + row['error'] + '\n'
                    text += f"Attempts left: {row['attempts_remaining']}\n"
                    write(resp_path, {'ok': row['status'] == 'ok', 'output': text})
                    if n == args.max_submissions:
                        evaluator.closed = True
                except Exception as exc:
                    write(resp_path, {'ok': False, 'output': str(exc)})
            time.sleep(.2)

    serve_thread = threading.Thread(target=serve, daemon=True)
    serve_thread.start()

    process = None
    try:
        with ((wout / 'claude.log').open('w') if args.debug else nullcontext(None)) as log:
            process = subprocess.Popen(
                cmd, cwd=wsandbox, env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            first_output = threading.Event()

            def stream():
                for line in process.stdout:
                    first_output.set()
                    if log is not None:
                        log.write(line); log.flush()
                    try:
                        event = json.loads(line)
                        if event.get('type') == 'assistant':
                            for item in event.get('message', {}).get('content', []):
                                if item.get('type') == 'text':
                                    print('[Claude] ' + item['text'], flush=True)
                                elif item.get('type') == 'tool_use':
                                    print('[Claude] ' + item.get('name', 'tool') + ': '
                                          + str(item.get('input', {}))[:300], flush=True)
                        elif event.get('type') == 'result':
                            print('[Claude] ' + str(event.get('result', event.get('subtype', 'done'))), flush=True)
                    except ValueError:
                        print('[Claude] ' + line.rstrip(), flush=True)

            reader = threading.Thread(target=stream, daemon=True)
            reader.start()

            started_at = time.monotonic()
            closed_at = None
            while process.poll() is None:
                elapsed = time.monotonic() - started_at
                if not first_output.is_set() and elapsed > 90:
                    print('No Claude output within 90 s; stopping.', flush=True)
                    write(wout / 'stop.json', {'reason': 'claude_startup_timeout'})
                    process.terminate()
                    break
                if time_limit_s and elapsed >= time_limit_s and not evaluator.closed:
                    print(f'Time limit {time_limit_s}s reached; closing run.', flush=True)
                    evaluator.closed = True
                    write(wout / 'stop.json', {'reason': 'time_limit'})
                if evaluator.closed:
                    closed_at = closed_at or time.monotonic()
                    if time.monotonic() - closed_at > 10:
                        process.terminate()
                        break
                time.sleep(.5)
            status = process.wait()
            reader.join(timeout=5)

        if not (wout / 'stop.json').exists():
            reason = 'budget' if evaluator.closed else ('agent_exit' if status == 0 else 'agent_error')
            write(wout / 'stop.json', {'reason': reason, 'exit_code': status})
        return status
    finally:
        if process and process.poll() is None:
            process.terminate()
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: process.kill()
        stop.set()
        serve_thread.join()
        evaluator.artifacts()


def _run_baseline(evaluator, policy, split, folder):
    """Return hit ratio for a baseline policy or 0.0 on failure."""
    try:
        score, _ = evaluator.replay(policy, split, folder)
        return score['token_weighted_hit_ratio']
    except Exception as exc:
        print(f'  Baseline {policy}/{split} failed: {exc}', flush=True)
        return 0.0


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('--trace', required=True,
                   help='Online trace directory (output of build_online_trace.py)')
    p.add_argument('--serving-model', dest='serving_model',
                   choices=['llama-3.2-1b-instruct'], required=True)
    p.add_argument('--coding-model', dest='coding_model', default='claude:opus')
    p.add_argument('--start-policy', dest='start_policy', default='LRU',
                   help='Starting policy name for the first window (default LRU)')
    p.add_argument('--policy-interface', dest='policy_interface',
                   choices=['v1', 'v2'], default='v2')
    p.add_argument('--max-submissions', dest='max_submissions', type=int, default=10)
    p.add_argument('--gpu-blocks', dest='gpu_blocks', type=int, default=50000)
    p.add_argument('--block-size', dest='block_size', type=int, default=8,
                   help='KV cache block size in tokens (default 8; use 16 for Chutes trace)')
    p.add_argument('--time-limit', dest='time_limit', type=int, default=None,
                   help='Wall-clock seconds Claude gets per window (hard cut-off)')
    p.add_argument('--fast-sessions', dest='fast_sessions', type=int, default=0,
                   help='Sessions in the fast sub-trace (default 0 = full tune window). '
                        'Only useful when replay startup time is not dominant.')
    p.add_argument('--fast-budget', dest='fast_budget', type=int, default=20,
                   help='Max free exploration attempts per window (default 20)')
    p.add_argument('--batch-workers', dest='batch_workers', type=int, default=1,
                   help='Workers for submit_batch parallel execution (default 1 = sequential). '
                        'Set to 2 on a multi-core server (e.g. GH200) for real parallelism. '
                        'On a Mac with 8 GB RAM, 2 workers cause memory pressure and are slower.')
    p.add_argument('--debug', action='store_true')
    p.add_argument('--normal-cli-auth', dest='normal_cli_auth', action='store_true')
    p.add_argument('--prepare-only', dest='prepare_only', action='store_true',
                   help='Set up directories without running simulations or Claude')
    p.add_argument('--windows', type=int, default=None,
                   help='Limit to first N window pairs (default: all)')
    args = p.parse_args()

    if not args.coding_model.startswith('claude:') or not args.coding_model.split(':', 1)[1]:
        p.error('Only claude:<model> is supported')
    if sys.version_info < (3, 12):
        p.error('Use the Python 3.12 simulator environment')
    if not args.prepare_only and not Path('/usr/bin/sandbox-exec').exists():
        p.error('Requires macOS Seatbelt (sandbox-exec)')
    if args.normal_cli_auth and not args.prepare_only:
        import subprocess as _sp
        auth = _sp.run(['claude', 'auth', 'status'], capture_output=True, text=True, check=True)
        if not json.loads(auth.stdout).get('loggedIn'):
            p.error('Run: claude auth login')
        os.environ['UNICACHE_NORMAL_CLI_AUTH'] = '1'
    if (not args.prepare_only and not args.normal_cli_auth
            and not (os.environ.get('ANTHROPIC_API_KEY') or os.environ.get('CLAUDE_CODE_OAUTH_TOKEN'))):
        p.error('Export ANTHROPIC_API_KEY or CLAUDE_CODE_OAUTH_TOKEN, or use --normal-cli-auth')

    slicer = WindowSlicer(Path(args.trace) / 'manifest.json')
    n_pairs = slicer.n_pairs() if args.windows is None else min(args.windows, slicer.n_pairs())
    if n_pairs < 1:
        p.error('Trace needs at least 2 windows')

    stamp = datetime.now(ZoneInfo('America/Chicago')).strftime('%Y-%m-%d/%H%M%S-%f')
    run_out = ROOT / 'result/online-agent' / stamp
    run_out.mkdir(parents=True, exist_ok=True)

    print(f'Online trace : {args.trace}')
    print(f'Window pairs : {n_pairs}')
    print(slicer.schedule_summary())
    print(f'Results      : {run_out}', flush=True)

    results_rows = []
    carry_policy = None      # Path to best policy.py from previous window, or None
    experience_entries = []  # Most-recent-first window summaries

    for w in range(n_pairs):
        tune_config, eval_config, tune_expected, eval_expected = slicer.pair(w)
        tune_workload = slicer.workload_at(w)
        deploy_workload = slicer.workload_at(w + 1)

        print(f'\n=== Window {w}/{n_pairs - 1}: tune={tune_workload}  deploy={deploy_workload} ===',
              flush=True)

        wout = run_out / f'window_{w:03d}'
        wsandbox = wout / 'sandbox'

        # Evaluator args mirror what runner.py puts in its argparse Namespace.
        ev_args = argparse.Namespace(
            start_policy=args.start_policy,
            gpu_blocks=args.gpu_blocks,
            block_size=args.block_size,
            max_submissions=args.max_submissions,
            policy_interface=args.policy_interface,
        )
        evaluator = Evaluator(
            ev_args, wout,
            configs={'tune': tune_config, 'eval': eval_config},
            expected={'tune': tune_expected, 'eval': eval_expected},
        )

        # Set up free-exploration config (sub-sampled if --fast-sessions > 0, else full tune).
        fast_config, fast_expected = None, None
        if args.fast_sessions > 0:
            try:
                fast_config, fast_expected = _make_fast_config(
                    tune_config, tune_expected, args.fast_sessions,
                    wout / 'internal' / 'fast_config')
            except Exception as exc:
                print(f'  Fast config failed: {exc}; using full tune config for fast exploration',
                      flush=True)
        if fast_config is None:
            fast_config, fast_expected = tune_config, tune_expected

        experience_section = _build_experience_section(experience_entries)
        _setup_sandbox(wout, wsandbox, args, w, tune_workload, carry_policy,
                       experience_section, fast_budget=args.fast_budget)

        write(wout / 'run.json', {
            'window_id': w,
            'tune_workload': tune_workload,
            'deploy_workload': deploy_workload,
            'serving_model': args.serving_model,
            'starting_policy': 'carried' if carry_policy else args.start_policy,
            'policy_interface': args.policy_interface,
            'max_submissions': args.max_submissions,
            'gpu_blocks': args.gpu_blocks,
        })
        write(wsandbox / 'run_context.json', {
            'window_id': w,
            'tune_workload': tune_workload,
            'deploy_workload_note': 'hidden — will be revealed after scoring',
            'serving_model': args.serving_model,
            'starting_policy': 'carried from previous window' if carry_policy else args.start_policy,
            'policy_interface': args.policy_interface,
            'max_submissions': args.max_submissions,
            'fast_budget': args.fast_budget,
            'block_size': args.block_size,
            'gpu_blocks': args.gpu_blocks,
            'cpu_blocks': 50000,
            'cold_cache_note': (
                'Each window replay starts with an empty cache. '
                'Policy code and agent experience carry across windows; cache state does not.'
            ),
            'workload_note': (
                'This is a real LLM-serving trace (Chutes) at 8x load — high eviction pressure. '
                'LRU achieves ~54-67% hit ratio on typical windows; OPT achieves ~72%. '
                'There is genuine headroom (~6-18pp). Prior experience from multi-turn text '
                'workloads (ShareGPT, ALFRED) may not apply here — those had little eviction '
                'pressure and LRU was near-optimal. On this trace, frequency-aware or '
                'access-pattern-aware policies may outperform plain LRU.'
            ),
        })

        if args.prepare_only:
            print(f'  Window {w}: prepared (--prepare-only, no simulations).', flush=True)
            continue

        # --- Baselines on the DEPLOY window (what we care about comparing) ---
        lru_deploy = _run_baseline(evaluator, 'LRU', 'eval',
                                   wout / 'internal' / 'baselines' / 'LRU' / 'eval')
        unicache_deploy = _run_baseline(evaluator, 'UniCache', 'eval',
                                        wout / 'internal' / 'baselines' / 'UniCache' / 'eval')

        # --- Submission 0: starting/carry policy on TUNE (establishes the bar) ---
        start_source = (wsandbox / 'policy.py').read_text()
        evaluator.submit(start_source, 'Starting policy (carry or cold start)', 0)
        carried_tune_score = (evaluator.rows[0].get('tune', {}).get('token_weighted_hit_ratio', 0.0)
                              if evaluator.rows else 0.0)

        # --- Run Claude ---
        _launch_claude(args, evaluator, wsandbox, wout, time_limit_s=args.time_limit,
                       fast_config=fast_config, fast_expected=fast_expected,
                       fast_budget=args.fast_budget, ev_args=ev_args,
                       batch_workers=args.batch_workers)

        # --- Pick best submission ---
        valid = [r for r in evaluator.rows if r.get('status') == 'ok']
        best = (max(valid, key=lambda r: r['tune']['token_weighted_hit_ratio'])
                if valid else None)
        tune_score = best['tune']['token_weighted_hit_ratio'] if best else 0.0
        rationale = best.get('rationale', '') if best else ''
        submissions_used = len(evaluator.rows)

        # --- Adapt-or-carry decision ---
        # Adapt only if the agent improved on tune vs. the starting policy.
        adapted = best is not None and tune_score > carried_tune_score
        if not adapted:
            print(f'  Carry: agent tune {tune_score:.2%} ≤ carried {carried_tune_score:.2%}; '
                  'forwarding prior policy.', flush=True)

        # --- Score on deploy window (once, hidden from agent) ---
        deploy_candidate = (wout / 'policy.py'
                            if adapted and (wout / 'policy.py').exists()
                            else carry_policy)
        deploy_score = 0.0
        if deploy_candidate and deploy_candidate.exists():
            try:
                ds, _ = evaluator.replay(
                    args.start_policy, 'eval',
                    wout / 'internal' / 'deploy_eval',
                    candidate=deploy_candidate,
                )
                deploy_score = ds['token_weighted_hit_ratio']
            except Exception as exc:
                print(f'  Deploy eval failed: {exc}', flush=True)
        elif not adapted and not carry_policy:
            # Window 0, agent didn't improve: deployed policy is the start policy (LRU).
            # Its deploy score equals the already-computed LRU baseline.
            deploy_score = lru_deploy

        # Update carry policy for next window.
        if adapted and (wout / 'policy.py').exists():
            carry_policy = wout / 'policy.py'

        # --- Experience accumulation ---
        summary = _window_summary(
            w, tune_workload, deploy_workload,
            tune_score, deploy_score, lru_deploy, unicache_deploy,
            adapted, submissions_used, rationale,
        )
        experience_entries.insert(0, summary)
        (run_out / 'experience.md').write_text('\n\n---\n\n'.join(experience_entries))

        # --- Per-window results row ---
        row = {
            'window_id': w,
            'tune_workload': tune_workload,
            'deploy_workload': deploy_workload,
            'tune_hit_ratio': round(tune_score, 6),
            'deploy_hit_ratio': round(deploy_score, 6),
            'lru_deploy_hit_ratio': round(lru_deploy, 6),
            'unicache_deploy_hit_ratio': round(unicache_deploy, 6),
            'adapted': adapted,
            'submissions_used': submissions_used,
            'policy_sha256': (digest(deploy_candidate)
                              if deploy_candidate and deploy_candidate.exists() else ''),
        }
        results_rows.append(row)

        results_path = run_out / 'window_results.csv'
        with results_path.open('w', newline='') as f:
            cw = csv.DictWriter(f, fieldnames=list(row.keys()))
            cw.writeheader()
            cw.writerows(results_rows)

        print(f'  Window {w}: tune={tune_score:.2%}  deploy={deploy_score:.2%}  '
              f'LRU={lru_deploy:.2%}  UniCache={unicache_deploy:.2%}  '
              f'{"ADAPTED" if adapted else "CARRIED"}', flush=True)

    # --- Final summary ---
    print(f'\nFinished. Results: {run_out}')
    if results_rows:
        mean_deploy   = sum(r['deploy_hit_ratio']          for r in results_rows) / len(results_rows)
        mean_lru      = sum(r['lru_deploy_hit_ratio']      for r in results_rows) / len(results_rows)
        mean_unicache = sum(r['unicache_deploy_hit_ratio'] for r in results_rows) / len(results_rows)
        n_adapted     = sum(1 for r in results_rows if r['adapted'])
        print(f'Mean deploy hit ratio — agent {mean_deploy:.2%}  LRU {mean_lru:.2%}  UniCache {mean_unicache:.2%}')
        print(f'Adapted {n_adapted}/{len(results_rows)} windows')


if __name__ == '__main__':
    main()

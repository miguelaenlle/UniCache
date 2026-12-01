"""Structured policy proposals from a tool-disabled, file-isolated Codex client.

The model sees only supplied context. A trusted host evaluates submissions.
Auth stays outside the repo; the temporary client home links the existing login.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from policy_agent.bridge import profile

DISABLE = ['shell_tool', 'shell_snapshot', 'apps', 'computer_use', 'browser_use',
           'image_generation', 'multi_agent', 'multi_agent_v2']


def propose(prompt, schema, *, timeout=600):
    binary = shutil.which('codex')
    if not binary:
        raise RuntimeError('Codex CLI unavailable')
    auth = Path(os.environ.get('CODEX_HOME', str(Path.home()/'.codex')))/'auth.json'
    if not auth.is_file():
        raise RuntimeError('Normal Codex login file unavailable; run codex login')
    # Nothing from evaluator output or repo parent instructions enters this cwd.
    with tempfile.TemporaryDirectory(prefix='unicache-proposal-', dir='/private/tmp') as tmp:
        root = Path(tmp)
        root.chmod(0o700)
        home = root/'client-home'; home.mkdir()
        (home/'auth.json').symlink_to(auth.resolve())
        (root/'schema.json').write_text(json.dumps(schema))
        cmd = [binary, 'exec', '--ignore-user-config', '--ignore-rules', '--ephemeral',
               '--skip-git-repo-check', '--sandbox', 'read-only', '--json',
               '-c', 'web_search="disabled"', '--output-schema', str(root/'schema.json'),
               '--output-last-message', str(root/'answer.json')]
        for feature in DISABLE:
            cmd += ['--disable', feature]
        cmd += ['-']
        rules = profile([root, Path(binary).resolve().parent, auth.resolve()], writable=root, network=True)
        rules += '\n(deny process-fork)'
        env = {k:v for k,v in os.environ.items() if k in ('PATH','USER','LOGNAME','SHELL','LANG','SSL_CERT_FILE','SSL_CERT_DIR')}
        env.update(HOME=str(root), CODEX_HOME=str(home), TMPDIR=str(root),
                   RUST_LOG='error', PYTHONNOUSERSITE='1')
        r = subprocess.run(['/usr/bin/sandbox-exec','-p',rules,*cmd], input=prompt,
                           cwd=root, env=env, capture_output=True, text=True, timeout=timeout)
        # Fail closed if the model attempted tool use, even if the OS denied it.
        events = []
        for line in r.stdout.splitlines():
            try: events.append(json.loads(line))
            except ValueError: continue
        for event in events:
            item = event.get('item', {})
            if item and item.get('type') not in ('reasoning', 'agent_message', 'plan', 'todo_list'):
                raise RuntimeError('Proposal agent attempted tool use; response rejected')
        if r.returncode or not (root/'answer.json').exists():
            raise RuntimeError(f'Codex proposal failed (exit {r.returncode}): '+r.stderr[-2000:]+'\n'+r.stdout[-2000:])
        answer = json.loads((root/'answer.json').read_text())
        return answer, {'client':'codex exec', 'tools_disabled':DISABLE,
                        'filesystem':'Seatbelt allowlist, no child processes',
                        'usage':[e for e in events if e.get('type')=='turn.completed']}

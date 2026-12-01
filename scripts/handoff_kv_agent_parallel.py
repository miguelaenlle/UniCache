#!/usr/bin/env python3
"""Migrate the old sequential controller at an unsubmitted-proposal checkpoint.

Never interrupts an evaluator replay. T2/T3 companion workers use per-trace locks;
the new three-worker supervisor joins them without duplicating submissions.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--old-pid',type=int,required=True)
a=p.parse_args();a.out=a.out.resolve()
statefile=a.out/'parallel-handoff.json'

def record(stage,**kw):
    statefile.write_text(json.dumps(dict(stage=stage,old_pid=a.old_pid,time=time.time(),**kw),indent=2))


def stage():
    try:return json.loads((a.out/'hybrid-t1/status.json').read_text()).get('stage')
    except (ValueError,FileNotFoundError):return None


def alive():
    try:os.kill(a.old_pid,0);return True
    except ProcessLookupError:return False


def descendants():
    data=subprocess.check_output(['ps','-axo','pid=,ppid='],text=True)
    pairs=[tuple(map(int,l.split())) for l in data.splitlines() if l.strip()]
    found={a.old_pid}
    while True:
        new={pid for pid,parent in pairs if parent in found}
        if new<=found:return found-{a.old_pid}
        found|=new


command=subprocess.check_output(['ps','-p',str(a.old_pid),'-o','args='],text=True)
if 'scripts/run_offline_kv_agent.py' not in command or '2026-11-29-all' not in command:
    raise RuntimeError('PID does not match the authorized old controller')
record('waiting-for-safe-checkpoint',current_stage=stage())
while True:
    if not alive():
        record('needs-inspection',reason='Old controller exited before safe checkpoint')
        raise SystemExit(1)
    if stage()=='failed':
        record('needs-inspection',reason='Old trace failed; preserve outputs for inspection')
        raise SystemExit(1)
    if stage()!='agent-proposal':
        time.sleep(.1);continue
    os.kill(a.old_pid,signal.SIGSTOP)
    # Recheck AFTER suspension to eliminate the race with a new replay starting.
    if stage()!='agent-proposal':
        os.kill(a.old_pid,signal.SIGCONT)
        time.sleep(.1);continue
    children=descendants()
    for pid in children:
        try:os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:pass
    os.kill(a.old_pid,signal.SIGTERM)
    os.kill(a.old_pid,signal.SIGCONT)
    for _ in range(50):
        if not alive():break
        time.sleep(.1)
    if alive():
        record('needs-inspection',reason='Old controller did not exit; no duplicate supervisor started')
        raise SystemExit(1)
    break
record('parallel-supervisor-running',jobs=3,
       note='Completed tune scores preserved; only an unsubmitted proposal may have been cancelled')
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
with (a.out/'parallel-main.log').open('a') as log:
    rc=subprocess.call([sys.executable,'-u','scripts/run_offline_kv_agent.py','--out',str(a.out),
                         '--traces','hybrid-t1','hybrid-t2','hybrid-t3','--submissions','30','--jobs','3'],
                         cwd=Path(__file__).resolve().parents[1],env=env,stdout=log,stderr=subprocess.STDOUT)
record('parallel-supervisor-exited',exit_code=rc)
raise SystemExit(rc)

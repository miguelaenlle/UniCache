#!/usr/bin/env python3
"""External GPU replay instrumentation; no scheduler/cache/clock modifications.

Times request admission and policy RPC separately. Writes only on process exit
so policy calls incur no per-call disk I/O. These measurements overlap engine
step wall time; they must not be added to that wall time a second time.
"""
import atexit
import csv
import json
import os
from pathlib import Path
import runpy
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from policy_agent.bridge import Remote
from vllm.engine.llm_engine import LLMEngine
from vllm import LLM

out = Path(os.environ['UNICACHE_INSTRUMENT_OUT'])
admissions = []
rpc = {'startup': {'calls': 0, 'wall_ms': 0.0},
       'runtime': {'calls': 0, 'wall_ms': 0.0, 'max_ms': 0.0, 'events': 0}}
original_add = LLMEngine.add_request
original_call = Remote.call
original_init = LLM.__init__
output_modes = []


def initialize(self, *args, **kwargs):
    if os.environ.get('UNICACHE_SYNC_OUTPUT') == '1':
        kwargs['disable_async_output_proc'] = True
    original_init(self, *args, **kwargs)
    output_modes.append(dict(use_async_output_proc=self.llm_engine.model_config.use_async_output_proc))


def add(self, *args, **kwargs):
    rid = kwargs.get('request_id', args[0] if args else None)
    start = time.perf_counter()
    result = original_add(self, *args, **kwargs)
    ms = (time.perf_counter()-start)*1000
    tokens = None
    for scheduler in self.scheduler:
        if scheduler.waiting and scheduler.waiting[-1].request_id == rid:
            tokens = scheduler.waiting[-1].seqs[0].get_prompt_len()
            break
    admissions.append(dict(request_id=rid, prompt_tokens=tokens, measured_ms=ms))
    return result


def call(self, data):
    start = time.perf_counter()
    try:
        return original_call(self, data)
    finally:
        ms = (time.perf_counter()-start)*1000
        group = rpc['startup' if 'source' in data else 'runtime']
        group['calls'] += 1
        group['wall_ms'] += ms
        if 'max_ms' in group:
            group['max_ms'] = max(group['max_ms'], ms)
            group['events'] += len(data.get('events', []))


@atexit.register
def save():
    out.mkdir(parents=True, exist_ok=True)
    with (out/'admission.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['request_id', 'prompt_tokens', 'measured_ms'])
        writer.writeheader(); writer.writerows(admissions)
    (out/'rpc-timing.json').write_text(json.dumps(rpc, indent=2))
    (out/'execution-mode.json').write_text(json.dumps(output_modes, indent=2))


LLMEngine.add_request = add
Remote.call = call
LLM.__init__ = initialize
runpy.run_module('policy_agent.replay', run_name='__main__', alter_sys=True)

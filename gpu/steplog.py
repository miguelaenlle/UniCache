"""Step logger for vLLM 0.33.0: one JSON line per scheduler pass.

Load it with `--scheduler-cls steplog.StepLogScheduler` (this file's folder on
PYTHONPATH) and set STEPLOG_PATH to the output file. It subclasses vLLM's
default scheduler and changes no scheduling decision: it only reads what a
pass contains and when the engine loop called in.

Per pass it records
  seq                 pass number
  t_sched0, t_sched1  when schedule() was entered and returned (s, monotonic)
  t_out0, t_out1      when update_from_output() for this pass was entered and
                      returned; t_out0 is when the pass's results were ready
  prefill             [[new tokens, tokens already in KV before this pass], ...]
  decode              [context tokens, ...] for requests past their prompt
  waiting, running    queue lengths after scheduling
  kv_usage            share of KV blocks in use
  preempted           requests preempted while forming this pass
  evicted             cached blocks evicted since the previous pass was formed

The five numbers the simulator's timing model takes follow directly:
prefill requests, prefill tokens, prefill tokens already cached, decode
requests, decode context tokens.
"""
from __future__ import annotations

import atexit
import json
import os
import time

# STEPLOG_SYNC=1 (with the server flag --no-async-scheduling) logs on top of the
# plain scheduler: the engine then runs one pass at a time, so each pass's time
# is unambiguous. With async scheduling the engine queues pass N+1 while N is on
# the GPU, and N's results are only seen once N+1 has run too.
if os.environ.get("STEPLOG_SYNC") == "1":
    from vllm.v1.core.sched.scheduler import Scheduler as _Base
else:
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler as _Base


class StepLogScheduler(_Base):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        path = os.environ.get("STEPLOG_PATH", "steplog.jsonl")
        self._log = open(path, "a", buffering=1 << 20)
        self._seq = 0
        self._pending: dict[int, dict] = {}
        # Count cached blocks evicted to make room (vLLM evicts lazily, on allocation).
        self._evicted = 0
        self._evicted_logged = 0
        pool = self.kv_cache_manager.block_pool
        evict = pool._maybe_evict_cached_block

        def counting_evict(block):
            done = evict(block)
            if done:
                self._evicted += 1
            return done

        pool._maybe_evict_cached_block = counting_evict
        # Optional eviction policy (same files as the simulator), see gpu/kv_hook.py.
        self._kv_hook = None
        policy_args = os.environ.get("KVSIM_POLICY_ARGS")
        if policy_args:
            import importlib

            # kv_hook2 numbers blocks itself (ids never reused, as in the simulator); kv_hook is the first version.
            kv_hook = importlib.import_module(os.environ.get("KVSIM_HOOK", "kv_hook"))
            self._kv_hook = kv_hook.install(self, json.loads(policy_args))
        # Optional scheduling policy (same files as the simulator), see gpu/sched_hook.py.
        self._sched_hook = None
        sched_args = os.environ.get("KVSIM_SCHED_ARGS")
        if sched_args:
            import sched_hook

            self._sched_hook = sched_hook.install(self, json.loads(sched_args), self._kv_hook)
        header = {
            "header": True,
            "wall_time": time.time(),
            "monotonic": time.perf_counter(),
            "num_gpu_blocks": self.cache_config.num_gpu_blocks,
            "block_size": self.block_size,
            "max_num_seqs": self.max_num_running_reqs,
            "max_num_scheduled_tokens": self.max_num_scheduled_tokens,
            "scheduler": type(self).__mro__[1].__name__,
            "pid": os.getpid(),
            "policy": os.environ.get("KVSIM_POLICY_ARGS"),
            "sched": os.environ.get("KVSIM_SCHED_ARGS"),
        }
        self._log.write(json.dumps(header) + "\n")
        self._log.flush()
        atexit.register(self._close)

    def schedule(self, *args, **kwargs):
        t0 = time.perf_counter()
        if self._sched_hook is not None:
            held = self._sched_hook.before()
            output = super().schedule(*args, **kwargs)
            self._sched_hook.after(held)
        else:
            output = super().schedule(*args, **kwargs)
        t1 = time.perf_counter()
        prefill, decode = [], []
        requests = self.requests
        for req_id, n in output.num_scheduled_tokens.items():
            request = requests.get(req_id)
            if request is None:
                continue
            before = request.num_computed_tokens - n  # schedule() already advanced it
            if before < request.num_prompt_tokens:
                prefill.append([n, before])
            else:
                decode.append(before)
        self._seq += 1
        if self._seq % 500 == 0:
            # The job kills the server without a clean shutdown, so whatever sits in the write
            # buffer is lost: flush often (before this, runs lost up to their last 1 MiB, 20 to 90 s of passes).
            self._log.flush()
            if self._kv_hook is not None or self._sched_hook is not None:
                self._dump_hook_stats()
        record = {
            "seq": self._seq,
            "t_sched0": t0,
            "t_sched1": t1,
            "prefill": prefill,
            "decode": decode,
            "waiting": len(self.waiting),
            "running": len(self.running),
            "kv_usage": round(self.kv_cache_manager.usage, 5),
            "preempted": len(output.preempted_req_ids or ()),
            "evicted": self._evicted - self._evicted_logged,
        }
        self._evicted_logged = self._evicted
        if output.total_num_scheduled_tokens > 0:
            self._pending[id(output)] = record
        else:
            self._log.write(json.dumps(record) + "\n")  # an empty pass runs no model
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        t0 = time.perf_counter()
        result = super().update_from_output(scheduler_output, model_runner_output)
        record = self._pending.pop(id(scheduler_output), None)
        if record is not None:
            record["t_out0"] = t0
            record["t_out1"] = time.perf_counter()
            self._log.write(json.dumps(record) + "\n")
        return result

    def _dump_hook_stats(self) -> None:
        if self._kv_hook is not None:
            with open(self._log.name + ".kvhook.json", "w") as f:
                json.dump(self._kv_hook.stats(), f, indent=1)
        if self._sched_hook is not None:
            with open(self._log.name + ".schedhook.json", "w") as f:
                json.dump(self._sched_hook.stats(self._sched_hook.joint), f, indent=1)

    def _close(self) -> None:
        try:
            if self._kv_hook is not None or self._sched_hook is not None:
                self._dump_hook_stats()
                self._kv_hook = self._sched_hook = None
            self._log.flush()
            self._log.close()
        except Exception:
            pass

    def shutdown(self) -> None:
        self._close()
        super().shutdown()

#!/bin/bash
# Eviction-only single-agent runs scored on mean latency with the p99 limit (the same score as the joint and
# scheduling-only cells), three per trace, 5 at a time. Waits for the scheduling-only queue to finish first.
cd "$(dirname "$0")/../.." || exit 1
A=runs/arms
while tmux -L night has-session -t qorder 2>/dev/null; do sleep 30; done
agent/run_queue.sh 5 \
  $A/t3-kv-latency_guard-r{1,2,3} $A/t2-kv-latency_guard-r{1,2,3} \
  $A/bc-kv-latency_guard-r{1,2,3} $A/ch-kv-latency_guard-r{1,2,3} \
  $A/t1-kv-latency_guard-r{1,2,3} $A/mt-kv-latency_guard-r{1,2,3} \
  $A/fi-kv-latency_guard-r{1,2,3} $A/t7-kv-latency_guard-r{1,2,3} \
  $A/bt-kv-latency_guard-r{1,2,3} 2>&1 | tee -a $A/night-evict.log

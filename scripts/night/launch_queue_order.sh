#!/bin/bash
# Scheduling-only single-agent runs (mean latency with the p99 limit), 5 at a time.
cd "$(dirname "$0")/../.." || exit 1
A=runs/arms
agent/run_queue.sh 5 \
  $A/t3-sched-latency_guard-r{4,5,6} $A/t2-sched-latency_guard-r{4,5,6} \
  $A/bc-sched-latency_guard-r{1,2,3} $A/fi-sched-latency_guard-r{1,2,3} \
  $A/ch-sched-latency_guard-r{1,2,3} $A/mt-sched-latency_guard-r{1,2,3} \
  $A/t1-sched-latency_guard-r{4,5,6} $A/t7-sched-latency_guard-r{1,2,3} \
  $A/bt-sched-latency_guard-r{1,2,3} 2>&1 | tee -a $A/night-sched.log

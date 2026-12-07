#!/bin/bash
# Team runs of the night of 5 to 6 December, 7 at a time: T#1 first (its policy goes to the GPU), then the raw-goodput
# and untuned-simulator teams, then the other four traces.   Start from a shell where the Claude CLI is logged in.
cd "$(dirname "$0")/../.." || exit 1
G=runs/glia
agent/run_queue_glia.sh 7 \
  $G/t1-both-latency_guard-glia-r{1,2,3} \
  $G/t3-both-goodput-glia-r{1,2,3} \
  $G/t2-both-latency_guard-glia-untuned-r{1,2,3} \
  $G/t7-both-latency_guard-glia-r{1,2,3} \
  $G/ch-both-latency_guard-glia-r{1,2,3} \
  $G/fi-both-latency_guard-glia-r{1,2,3} \
  $G/bt-both-latency_guard-glia-r{1,2,3} 2>&1 | tee -a $G/night-teams.log

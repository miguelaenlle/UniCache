# Online serving: re-tuning a KV eviction policy on a long real trace

Work from 2026-11-27 to 2026-11-30, simulator only. Branch `experiment/online-serving`.

A coding agent writes a prefix-cache eviction policy. Here the workload is a long real trace, and
the question is how to keep the policy good as traffic changes: tune once, or re-tune on a schedule.
Each experiment below has a question, an experimental design and a result. Every change is against
**LRU on the same requests**, which is also the policy every agent starts from; negative is faster.

Contents: [summary](#summary), [shared setup](#shared-setup), experiments
[1](#experiment-1-which-trace-and-which-load), [2](#experiment-2-can-the-agent-be-held-to-a-hard-time-limit),
[3](#experiment-3-does-a-longer-budget-help), [4](#experiment-4-four-loops-on-fresh-windows-each-window-scored-from-an-empty-cache),
[5](#experiment-5-one-continuous-stream-with-the-policy-swapped-on-a-full-cache),
[swapping the policy on a full cache](#swapping-the-eviction-policy-while-the-cache-is-full),
[reproduce](#reproduce), [limits](#limits), [files](#files).

## Summary

Headline result (Experiment 5): Chutes trace, 36 hours served as one stream at 8 times the recorded
request rate, one simulated A100. Scored on the 3,583 requests of the last 24 hours.

| | Mean QTTFT | vs LRU | p99 QTTFT | vs LRU | Mean hit ratio | vs LRU | LRU-to-OPT gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| LRU | 0.968 s | | 14.07 s | | 66.5 % | | |
| UniCache | 1.604 s | +65.6 % | 15.43 s | +9.6 % | 56.0 % | −10.5 pp | |
| Naive loop (tune once) | 0.926 s | −4.4 % | 13.10 s | −6.9 % | 66.7 % | +0.2 pp | 17 % |
| Basic loop (re-tune every 6 hours) | 0.917 s | −5.3 % | 12.83 s | −8.8 % | 66.9 % | +0.4 pp | 20 % |
| OPT | 0.713 s | −26.4 % | 11.22 s | −20.3 % | 72.1 % | +5.6 pp | 100 % |

* **Agent policies beat LRU, but by a small part of what is possible.** OPT is 26.4 % faster than
  LRU; the loops close 17 to 20 % of that gap.
* **Re-tuning every window is not clearly better than tuning once.** The basic loop leads by 1.0 %
  on mean QTTFT here and trailed by 1.8 % under the earlier scoring (Experiment 4). One agent run
  per policy, so neither gap is established.
* **How the loop is scored matters.** Scoring each window from an empty cache (Experiment 4) and
  scoring one continuous stream (Experiment 5) rank the loops differently and change per-window
  gains from about 1 % to 15 to 21 %.
* **The eviction policy can be swapped while the cache is full**, with no simulator change
  ([how](#swapping-the-eviction-policy-while-the-cache-is-full)).

## Shared setup

| | |
|---|---|
| Simulator | UniCache (vLLM control plane on CPU, virtual clock), `--simulator-timing aic` with the `a100_sxm` tables. The tables are not calibrated against a GPU. |
| Server | One simulated A100, Llama-3.2-3B, 33,177 KV blocks of 16 tokens (0.53 M tokens), batch cap 32 |
| Trace | Chutes, from `harvardMadsys/2026_prefixcache` (CC BY 4.0): chat and roleplay on an inference proxy, real arrival times, prompts given as 16-token prefix block ids. 130.9 days, 515,817 requests. |
| Windows | 6 trace hours each. **Validation** windows w1 to w6 are trace days 40.0 to 41.5. **Test** windows T1 to T6 are days 42.0 to 43.5. |
| Load | Every recorded arrival time is divided by 8 ("x8"), on every window. A 6-hour window then lasts 45 minutes on the simulated server. |
| Agent | Claude (`claude:opus` in the runner), v2 policy interface, starts from LRU, objective mean QTTFT, aggregate feedback on the tune window only |
| Stagger | A policy tuned on window i is deployed on window i+2: window i is collected, the agent works during i+1, the policy serves i+2 |

**Terms.**

* **QTTFT:** time from a request's arrival to its first output token, queueing included.
* **Hit ratio:** cached prompt tokens / all prompt tokens, token-weighted over the scored requests.
* **OPT:** Bélády's offline rule, which knows the future. Under `aic` timing it is refined until its
  schedule stops changing (`scripts/paper_qttft/refine_opt.py`). It is never shown to an agent.
* **Tune / deploy:** the window an agent optimizes on, and the later window its policy serves. The
  agent never sees the deploy window or its score.

![Requests per 6-hour window, Chutes days 40 to 50](online-serving/requests-per-window.png)

Requests per 6-hour window over days 40 to 50 range from 602 to 5,059 (median 953). The test
windows have 657 to 1,121 requests each and contain no burst.

| Window | Trace day | Requests | Prompt tokens |
|---|---|---:|---:|
| T1 | 42.00 to 42.25 | 688 | 15.9 M |
| T2 | 42.25 to 42.50 | 690 | 16.6 M |
| T3 | 42.50 to 42.75 | 657 | 16.0 M |
| T4 | 42.75 to 43.00 | 1,103 | 20.7 M |
| T5 | 43.00 to 43.25 | 1,121 | 24.6 M |
| T6 | 43.25 to 43.50 | 702 | 13.8 M |

## Experiment 1: which trace and which load?

**Question.** Which long real trace gives many windows, and at what load does the eviction policy
change latency?

**Experimental design.**

* Candidates had to have real timestamps, prefix block ids and days of traffic. Two public traces
  qualify, both from `harvardMadsys/2026_prefixcache`: Chutes (130.9 days) and FreeInference
  (7 days). Shorter traces screened earlier (Bailian, 2 hours; WildChat, synthetic arrivals) were
  set aside.
* One 6-hour window of each was replayed with LRU at increasing rate multipliers to find the knee,
  the load where QTTFT starts to rise sharply. The built-in policies were replayed at each load.

**Result.** Chutes at x8.

| Chutes validation window w2 (813 requests) | x2 | x4 | x6 | x8 | x10 | x20 |
|---|---:|---:|---:|---:|---:|---:|
| LRU mean QTTFT | 0.616 s | 0.746 s | 1.008 s | 1.469 s | 17.0 s | 252 s |

At x8 on that window the policy matters: LFU is 26.0 % faster than LRU and OPT 42.4 % faster.
FreeInference was dropped: LRU was already at or near the best built-in policy there, and 39 % of
its tokens are in requests longer than the 131,072-token context. Six-hour windows were chosen
because one agent replay then takes about 7 minutes; with 12-hour windows it took 24 to 30 minutes
and hit the runner's 30-minute limit.

## Experiment 2: can the agent be held to a hard time limit?

**Question.** If the agent must finish within the window it is tuning during, does it stop in time,
and does it still produce a useful policy?

**Experimental design.**

* The limit is wall-clock from the moment the agent starts. The prompt states it, and every reply
  to a submission shows the time left. At the limit no new submission is accepted. A replay already
  running counts only if it finishes within a tolerance (10 % of the limit by default); otherwise it
  is killed. The best completed tune submission is kept.
* Validation windows, x8, 45-minute limit (the length of a window on the simulated server), three
  agent runs. A scripted agent that ignores the limit tests the forced stop.

**Result.** Every agent stopped inside the limit, and the forced stop works.

| Run | Limit | Submissions | Agent's last output | How it ended |
|---|---:|---:|---:|---|
| w1 → w3 | 45 min | 5 | 30.0 min | stopped itself |
| w2 → w4 | 45 min | 4 | 32.9 min | stopped itself |
| w4 → w6 | 45 min | 4 | 28.1 min | stopped itself |
| Scripted agent that ignores the limit | 5 min | 2 counted, 1 killed | closed at 5.5 min | forced stop |

Mean QTTFT against LRU on the same window:

| Run | LRU on tune | Agent on tune, vs LRU | LRU on deploy | Agent on deploy, vs LRU |
|---|---:|---:|---:|---:|
| w1 → w3 | 0.556 s | −0.7 % | 1.095 s | −7.4 % |
| w2 → w4 | 1.469 s | −29.9 % | 0.858 s | +7.4 % |
| w4 → w6 | 0.858 s | 0.0 % (kept LRU) | 4.931 s | 0.0 % |

The limit works. The policies are good on the tune window when it has room, and a large tune gain
did not carry to the window two steps later.

## Experiment 3: does a longer budget help?

**Question.** With four times the time and a larger submission budget, does the deployed policy
improve?

**Experimental design.** Same three validation runs with a 3-hour limit (10-minute tolerance) and
20 submissions, whichever runs out first; the prompt tells the agent to be thorough. Added for
reference: the first run's policy left unchanged ("tuned once"), the best built-in heuristic chosen
on the tune window, and OPT.

**Result.** No. All three runs stayed inside the limit (147, 155 and 168.5 minutes).

Tune window, vs LRU:

| Run | Tune window | LRU | Agent, 3 h | Agent, 45 min | OPT |
|---|---|---:|---:|---:|---:|
| P1 | w1 | 0.556 s | −0.7 % | −0.7 % | −4.8 % |
| P2 | w2 | 1.469 s | −28.6 % | −29.9 % | −42.4 % |
| P4 | w4 | 0.858 s | −3.4 % | 0.0 % | −15.3 % |

Deploy window (unseen, two windows later), vs LRU:

| Deploy window | LRU | Agent, 3 h | Agent, 45 min | Tuned once (P1's policy) | Best heuristic picked on tune | OPT |
|---|---:|---:|---:|---:|---:|---:|
| w3 (from P1) | 1.095 s | −4.2 % | −7.4 % | −4.2 % | LRU: 0.0 % | −16.4 % |
| w4 (from P2) | 0.858 s | +5.9 % | +7.4 % | −1.0 % | LFU: +15.3 % | −15.3 % |
| w6 (from P4) | 4.931 s | +0.5 % | 0.0 % | +0.3 % | ARC: −0.2 % | −2.2 % |
| Mean | | +0.7 % | 0.0 % | −1.6 % | +5.0 % | −11.3 % |

* More tuning time did not help on deploy (+0.7 % against 0.0 %).
* The policy tuned once did at least as well as re-tuning (−1.6 %).
* A stale agent policy still did better than a stale heuristic choice (+0.7 % against +5.0 %).
* A check computed afterwards from replays, "keep the deployed policy unless the new one is faster
  on the window that just elapsed", gives −1.6 % and avoids the w4 regression. It is not built into
  the loop.

## Experiment 4: four loops on fresh windows, each window scored from an empty cache

**Question.** Over several served windows, which loop gives the lowest latency: tune once, re-tune
each window, re-tune on all windows so far, or re-tune with experience carried forward?

**Experimental design.**

* Test windows T1 to T6, x8. Each agent run has 45 minutes (4.5-minute tolerance) and 8 submissions.
  Thirteen agent runs.
* Loops:

  | Loop | Tunes on | Deploys |
  |---|---|---|
  | Naive | T1 only | the T1 policy on T3 to T6 |
  | Basic | the latest window, from scratch | the best tune submission |
  | Basic, all previous | every window so far, each weighted equally, from scratch | the best tune submission |
  | Experiential | the latest window, with an `experience/` folder | the submission the agent names |
  | Experiential, all previous | every window so far, with an `experience/` folder | the submission the agent names |

* The `experience/` folder holds every earlier submission (idea, tune score, hit ratio, status), the
  policy deployed now, and notes the previous agent wrote. Tune-side information only: no deploy
  scores, no OPT.
* Served windows are T3 to T6 (T1 and T2 are served by LRU in every loop). T3 is served by the T1
  policy in every loop, so the loops differ on T4 to T6.
* Each window is replayed on its own from an empty cache. Experiment 5 removes that simplification.

**Result.** Pooled over the 3,583 requests of T3 to T6:

| Loop | Mean QTTFT | vs LRU | p99 QTTFT | vs LRU | Mean hit ratio | vs LRU | p99 hit ratio | Requests with no hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | 1.012 s | | 14.17 s | | 65.6 % | | 100 % | 10.5 % |
| Naive loop | 0.965 s | −4.7 % | 13.78 s | −2.7 % | 66.4 % | +0.8 pp | 100 % | 8.3 % |
| Basic loop | 0.983 s | −2.9 % | 14.15 s | −0.2 % | 65.9 % | +0.3 pp | 100 % | 9.2 % |
| Basic loop, all previous | 1.040 s | +2.8 % | 14.62 s | +3.2 % | 66.0 % | +0.5 pp | 100 % | 8.6 % |
| Experiential loop | 0.981 s | −3.1 % | 13.82 s | −2.5 % | 66.2 % | +0.7 pp | 100 % | 8.4 % |
| Experiential loop, all previous | 0.992 s | −2.0 % | 13.82 s | −2.5 % | 66.3 % | +0.7 pp | 100 % | 7.8 % |

Per window: mean QTTFT, its change against LRU, and hit ratio.

| Loop | T3 | T4 | T5 | T6 |
|---|---:|---:|---:|---:|
| LRU | 1.152 s, 63.0 % | 0.969 s, 64.2 % | 1.040 s, 71.5 % | 0.907 s, 60.0 % |
| Naive loop | 1.144 s (−0.7 %), 63.2 % | 0.922 s (−4.8 %), 65.7 % | 0.946 s (−9.0 %), 71.8 % | 0.896 s (−1.2 %), 61.2 % |
| Basic loop | 1.144 s (−0.7 %), 63.2 % | 0.977 s (+0.8 %), 64.5 % | 0.947 s (−8.9 %), 71.6 % | 0.897 s (−1.0 %), 61.0 % |
| Basic loop, all previous | 1.144 s (−0.7 %), 63.2 % | 0.914 s (−5.7 %), 65.9 % | 1.194 s (+14.8 %), 70.8 % | 0.897 s (−1.0 %), 61.1 % |
| Experiential loop | 1.144 s (−0.7 %), 63.2 % | 0.954 s (−1.6 %), 65.0 % | 0.964 s (−7.3 %), 72.1 % | 0.898 s (−1.0 %), 61.0 % |
| Experiential loop, all previous | 1.144 s (−0.7 %), 63.2 % | 0.941 s (−2.9 %), 65.7 % | 1.013 s (−2.6 %), 72.0 % | 0.898 s (−0.9 %), 60.9 % |

Tune against deploy, per agent run (mean QTTFT vs LRU): see
[online-serving/policies/README.md](online-serving/policies/README.md), which also lists the 13
deployed policies.

* **The naive loop was best, and every loop but one beat LRU.** The gaps between naive, basic and
  experiential (1.6 to 2.8 % of mean QTTFT) are inside the roughly 3 % spread seen between repeat
  agent runs.
* **Each loss comes from one policy on one window.** The basic loop's gap to naive is the T2 policy
  on T4. The all-previous loop's is its T5 policy, 14.8 % slower than LRU after scoring 1.8 % faster
  on its tune windows.
* **Almost every agent wrote the same policy:** LRU plus a logarithmic bonus for how often a block
  has been reused. Re-tuning changed the constants, not the idea.
* **Tune gain did not predict deploy gain.** In the basic loop the two largest tune gains (−4.6 %
  and −9.3 %) deployed at +0.8 % and −1.0 %; the smallest (−1.7 %) deployed at −8.9 %.
* **Experiential agents never kept the deployed policy.** All six decisions deployed something new,
  three of them on a tune margin under 0.5 %.
* **p99 hit ratio is 100 % for every policy,** because many requests hit almost everything. The
  share of requests with no hit separates policies better.

All 13 agents stopped inside the limit (36.8 to 45.2 minutes), using 4 to 7 of 8 submissions.

## Experiment 5: one continuous stream, with the policy swapped on a full cache

**Question.** A deployed policy inherits the cache, the queue and the consequences of the policy
before it. Scored that way, does re-tuning every window beat tuning once, and how much of the gap
between LRU and OPT does either close?

**Experimental design.**

* T1 to T6 replayed as a single trace per row: 36 trace hours, 4.5 hours on the simulated server at
  x8, 4,961 requests. The cache is never emptied.
* A loop is one `policy.py` holding several policies and a timetable
  ([details](#swapping-the-eviction-policy-while-the-cache-is-full)). Naive: LRU, then the T1 policy
  from 5,400 simulated seconds (the start of T3). Basic: LRU, then the T1, T2, T3 and T4 policies
  from 5,400, 8,100, 10,800 and 13,500 s. The policies are the ones from Experiment 4; no new agent
  runs.
* Baselines: LRU, UniCache (`SimpleHYBRID` in the simulator) and OPT refined to a fixed point (two
  iterations).
* Scored on the 3,583 requests arriving from 5,400 s on (T3 to T6).

**Checks before the run** (continuous T1 to T2, 1,378 requests):

| Check | Result |
|---|---|
| Schedule that switches LRU to LRU at 2,700 s, against plain LRU | Identical QTTFT and hit tokens on all 1,378 requests |
| Built-in LRU against the v2 LRU | Identical on all 1,378 |
| Schedule that switches LRU to the T1 policy at 2,700 s, against plain LRU | Identical on all 688 requests before the swap; 203 of 690 differ after it (mean QTTFT 0.940 s → 0.898 s, −4.5 %) |

**Result.**

| | Mean QTTFT | vs LRU | p99 QTTFT | vs LRU | Mean hit ratio | vs LRU | Requests with no hit | LRU-to-OPT gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | 0.968 s | | 14.07 s | | 66.5 % | | 9.3 % | |
| UniCache | 1.604 s | +65.6 % | 15.43 s | +9.6 % | 56.0 % | −10.5 pp | 1.5 % | |
| Naive loop | 0.926 s | −4.4 % | 13.10 s | −6.9 % | 66.7 % | +0.2 pp | 6.4 % | 17 % |
| Basic loop | 0.917 s | −5.3 % | 12.83 s | −8.8 % | 66.9 % | +0.4 pp | 7.9 % | 20 % |
| OPT | 0.713 s | −26.4 % | 11.22 s | −20.3 % | 72.1 % | +5.6 pp | 2.9 % | 100 % |

By arrival window: mean QTTFT, its change against LRU, and hit ratio. T1 and T2 are LRU in both
loops.

| | T1 | T2 | T3 | T4 | T5 | T6 |
|---|---:|---:|---:|---:|---:|---:|
| LRU | 1.058 s, 53.8 % | 0.940 s, 66.0 % | 1.142 s, 63.5 % | 0.939 s, 65.2 % | 0.938 s, 72.7 % | 0.899 s, 60.8 % |
| UniCache | 1.218 s (+15.2 %), 46.0 % | 1.363 s (+45.0 %), 55.2 % | 1.701 s (+48.9 %), 53.5 % | 1.560 s (+66.0 %), 54.8 % | 1.846 s (+96.7 %), 61.6 % | 1.196 s (+33.0 %), 50.5 % |
| Naive loop | 1.058 s, 53.8 % | 0.940 s, 66.0 % | 1.163 s (+1.8 %), 63.2 % | 0.924 s (−1.6 %), 66.2 % | 0.890 s (−5.1 %), 71.6 % | 0.764 s (−15.1 %), 62.8 % |
| Basic loop | 1.058 s, 53.8 % | 0.940 s, 66.0 % | 1.163 s (+1.8 %), 63.2 % | 0.972 s (+3.5 %), 65.1 % | 0.847 s (−9.7 %), 72.7 % | 0.712 s (−20.8 %), 63.3 % |
| OPT | 1.019 s (−3.6 %), 56.5 % | 0.854 s (−9.2 %), 69.8 % | 1.014 s (−11.3 %), 69.5 % | 0.718 s (−23.5 %), 71.0 % | 0.533 s (−43.2 %), 78.6 % | 0.711 s (−20.9 %), 65.1 % |

* **There is a lot of headroom.** OPT is 26.4 % faster than LRU; the loops close 17 to 20 % of the
  gap. The agents are under-searching.
* **The basic loop is slightly ahead of naive** (1.0 % on mean QTTFT, 2.1 % on p99), the reverse of
  Experiment 4. One agent run per policy, so the gap is not established.
* **Scoring from an empty cache distorted the picture.** LRU itself is 4.3 % faster scored
  continuously (0.968 s against 1.012 s). On T6 the loops gain 15 to 21 % over LRU with carried
  state, against about 1 % from an empty cache. On T3 the T1 policy is 1.8 % slower than LRU,
  against 0.7 % faster.
* **UniCache is far behind LRU on this trace.** Its design uses workload labels and Chutes requests
  carry none; whether that is the cause was not tested. It was also behind LRU in the Experiment 1
  sweep.

Not done: the experiential and all-previous loops are not re-scored this way; tuning was still done
on single windows from an empty cache.

## Swapping the eviction policy while the cache is full

This is what a continuously running agent needs: hand eviction to a new policy at a chosen time
without emptying the KV cache. It works today, with the limits listed below.

**What exists.** `scripts/online_serving/make_schedule_policy.py` builds one ordinary v2 `policy.py`
from a timetable of policies:

```bash
python scripts/online_serving/make_schedule_policy.py out/schedule.py \
    0=LRU 5400=docs/online-serving/policies/basic-T1.py 8100=docs/online-serving/policies/basic-T2.py
```

Each entry is `<start in simulated seconds>=<policy>`, where the policy is `LRU`, a `policy.py`
file, or an agent run folder. The simulator sees one policy and needs no change. Replay it like any
other policy (`replay_policy.py`, below). Simulated seconds are trace seconds divided by the load,
so at x8 a 6-hour window is 2,700 s and 15 simulated minutes are 2 trace hours.

**How the handover works.**

* Every policy in the timetable receives every event from time 0, so it has its history (reuse
  counts, timing estimates) when it comes on duty. Only the policy on duty at the current simulated
  time chooses the victim.
* A policy drops a victim from its own books when it chooses it. The other policies did not choose
  that victim, so the wrapper sends them one extra event before the eviction confirmation:
  `eligibility_changed` with `eligible: false` and `reason: evicted_by_policy_on_duty`. Without it,
  a policy coming on duty would name blocks that are no longer in the cache. All 13 agent policies
  handle that event already, because the simulator sends the same kind when a block is reused.
* A victim that is not evictable raises an error. Nothing is silently replaced.

**What is verified.** The three checks in Experiment 5: a swap from LRU to LRU changes nothing, and
requests before a swap are identical whatever policy comes after it. The second property means a
replay of the same timetable prefix always reproduces the same past.

**What is not built.**

* **Adding a policy during a replay.** The timetable is fixed before the replay starts; the
  simulator cannot pause, save its state, or load a policy halfway. For an agent that writes policy
  k while interval k−1 is served, the workable route today is to replay from time 0 with the
  timetable so far, up to the end of the next interval, each time a policy is added. The past
  reproduces exactly, so this is correct, but the cost grows with the square of the number of
  intervals: 18 intervals of 15 simulated minutes on this trace is about 7 hours of replay in total,
  at 47 minutes for the full stream.
* **Tuning with carried state.** `run_window_agent.py` scores an agent's submissions on a single
  window from an empty cache. To tune the way the policy will be deployed, each submission should be
  scored as "the timetable so far, then this candidate from time t" on the trace cut to end at
  t plus one interval, counting only requests after t. `convert_window.py` can cut any time range;
  the wrapping of a submission into a timetable is not wired into the runner.
* **A policy that starts with no history.** Only the "watches from time 0" handover exists.

**For 15-minute intervals.** At x8 an interval of 15 simulated minutes holds about 275 requests on
this trace (4,961 over 18 intervals), a third of what the 6-hour windows had. Tune scores on so few
requests will be noisy; Experiment 4 already found that tune gains under a few percent do not
predict deploy gains.

**Session labels.** `UNICACHE_POLICY_HIDE_SESSION=1` (in `policy_agent/v2_bridge.py`) hides session
ids, workload class and request ids from the policy. On the Chutes conversions here it changes
little: the session id is a running counter, one per request, with no dataset name or turn number.

## Reproduce

Times are from a 52 GB, 18-core Apple laptop. One replay holds 1.5 to 2.5 GB; five at once was safe.

### 0. Setup

```bash
bash setup-simulator312.sh          # creates .venv-sim312 (see LOCAL_SETUP.md)
source .venv-sim312/bin/activate
```

The simulator needs the tokenizer and config of Llama-3.2-3B-Instruct in
`models/Llama-3.2-3B-Instruct`; no weights are loaded. Agent runs need the Claude CLI logged in
(`claude auth login`); replays do not.

### 1. Traces

**From the shared bundle** (ready to run). Unpack at the repository root, then fix the paths:

```bash
zstd -dc chutes-online-serving-traces.tar.zst | tar -x
python scripts/online_serving/relocate_windows.py TaskData/OnlineServing
```

This gives `TaskData/OnlineServing/chutes-test/w1` to `w6` (T1 to T6, one folder per window),
`TaskData/OnlineServing/chutes-test-cont/t1-t6` (the same six windows as one trace) and
`TaskData/PrefixCache2026/chutes-d40-49.jsonl` (the raw requests of trace days 40 to 50, for
cutting other windows). Each window folder has `sessions.jsonl`, `tasks_config.yaml` and
`manifest.json`.

**Or from the public dataset.** Download `chutes.lcp.zst` from the Hugging Face dataset
`harvardMadsys/2026_prefixcache` into `TaskData/PrefixCache2026/`, then:

```bash
pip install zstandard
# days 40 to 50 as JSONL (times in seconds from the start of the trace)
python scripts/online_serving/lcp_read.py jsonl TaskData/PrefixCache2026/chutes.lcp.zst \
    TaskData/PrefixCache2026/chutes-d40-49.jsonl 3456000 4320000
```

Cut windows from the JSONL. Arguments: trace, block size, start and end in seconds from day 40,
output folder, session prefix.

```bash
J=TaskData/PrefixCache2026/chutes-d40-49.jsonl
# validation windows w1..w6 (days 40.0 to 41.5)
for k in 1 2 3 4 5 6; do python scripts/online_serving/convert_window.py $J 16 \
    $(( (k-1)*21600 )) $(( k*21600 )) TaskData/OnlineServing/chutes-6h-raw/w$k chu; done
# test windows T1..T6 (days 42.0 to 43.5)
for k in 1 2 3 4 5 6; do python scripts/online_serving/convert_window.py $J 16 \
    $(( 172800+(k-1)*21600 )) $(( 172800+k*21600 )) TaskData/OnlineServing/chutes-test/w$k chu; done
# the same six test windows as one continuous trace, and the two-window smoke trace
python scripts/online_serving/convert_window.py $J 16 172800 302400 TaskData/OnlineServing/chutes-test-cont/t1-t6 chu
python scripts/online_serving/convert_window.py $J 16 172800 216000 TaskData/OnlineServing/chutes-test-cont/t1-t2 chu
```

A request becomes synthetic text whose tokens repeat exactly where the trace's block ids repeat;
the header of `convert_window.py` gives the rules. Requests per window should match the table above.

### 2. Experiment 1: knee and built-in policies

```bash
python scripts/online_serving/sweep_window.py TaskData/OnlineServing/chutes-6h-raw/w2 \
    result/online-serving/sweeps/chutes-w2 --loads 2 4 6 8 10 \
    --policies LRU LFU ARC LeCaR FIFO SimpleHYBRID OPT --block-size 16 --blocks 33177 --jobs 3
```

Output: `sweep.csv` in the output folder. A built-in replay of one window takes 2 to 3 minutes.
`SimpleHYBRID` is UniCache. `OPT` runs a no-cache profile, OPT, then the refinement.

### 3. Experiments 2 and 3: one agent run with a time limit

```bash
# tune on w<i>, deploy on w<i+2>; 45-minute limit, x8
TIME_LIMIT_MIN=45 LOAD=8 bash scripts/online_serving/agent_run.sh TaskData/OnlineServing/chutes-6h-raw <i>
# Experiment 3: 3 hours and 20 submissions
TIME_LIMIT_MIN=180 TOLERANCE_MIN=10 LOAD=8 MAX_SUB=20 \
    bash scripts/online_serving/agent_run.sh TaskData/OnlineServing/chutes-6h-raw <i>
python scripts/online_serving/check_time_limit.py <agent run folder> [...]   # did each run stop inside its limit
python scripts/online_serving/collect_results.py chutes-6h-raw-x8-cap180 <baselines dir>
```

Run folders land in `result/policy-agent/<date>/<time>-<label>/`; the log is
`result/online-serving/agent-runs/<label>.log`. The setup before the agent starts (LRU and
starting-policy replays of both windows) takes about 20 minutes unless `REPLAY_CACHE` is set.

### 4. Experiment 4: the four loops

```bash
bash scripts/online_serving/run_loops.sh TaskData/OnlineServing/chutes-test
```

Thirteen agent runs in four phases (five, three, three, two at a time), then the naive replays, the
LRU reference and the table. It took 3 h 25 min. It waits before each phase until 25 % of memory is
free. To rebuild only the table from finished runs:

```bash
python scripts/online_serving/summarize_loops.py chutes-test-x8-cap45 result/online-serving/loops
```

Agent runs are not deterministic, so new runs give different policies. The 13 policies from this
run are in `docs/online-serving/policies/`.

### 5. Experiment 5: continuous replay

No agent runs are needed; this uses the shipped policies and settings.

```bash
P=docs/online-serving/policies; S=docs/online-serving/settings.json
W=TaskData/OnlineServing/chutes-test-cont/t1-t6; O=result/online-serving/continuous/t1-t6

# built-in baselines: LRU, UniCache, refined OPT (about 9 minutes per replay; OPT needs several)
python scripts/online_serving/sweep_window.py $W $O/builtin --loads 8 \
    --policies LRU SimpleHYBRID OPT --block-size 16 --blocks 33177 --jobs 3

# the two loops as timetables
python scripts/online_serving/make_schedule_policy.py $O/naive.py 0=LRU 5400=$P/basic-T1.py
python scripts/online_serving/make_schedule_policy.py $O/basic.py 0=LRU 5400=$P/basic-T1.py \
    8100=$P/basic-T2.py 10800=$P/basic-T3.py 13500=$P/basic-T4.py

# replay each (about 47 minutes each; run them in parallel)
for n in naive basic; do
  python scripts/online_serving/replay_policy.py $O/$n.py $W $O/$n --run-json $S \
      --timeout-s 14400 --worker-cpu-s 28800 > $O/$n.log 2>&1 &
done; wait

python scripts/online_serving/summarize_continuous.py $O --from-s 5400 LRU=$O/builtin/x8/LRU \
    UniCache=$O/builtin/x8/SimpleHYBRID "Naive loop"=$O/naive "Basic loop"=$O/basic OPT=$O/builtin/x8/OPT-refined
```

Replays are deterministic: the same policy on the same trace gives the same numbers. The smoke
checks use the two-window trace:

```bash
T=TaskData/OnlineServing/chutes-test-cont/t1-t2; V=result/online-serving/continuous/smoke
python scripts/online_serving/make_schedule_policy.py $V/lru-lru.py 0=LRU 2700=LRU
python scripts/online_serving/make_schedule_policy.py $V/lru-p1.py 0=LRU 2700=$P/basic-T1.py
for n in LRU $V/lru-lru.py $V/lru-p1.py; do
  python scripts/online_serving/replay_policy.py $n $T $V/$(basename $n .py) --run-json $S \
      --timeout-s 10800 --worker-cpu-s 14400 &
done; wait
python scripts/online_serving/compare_replays.py $V/LRU $V/lru-lru     # expect identical on all 1,378
python scripts/online_serving/compare_replays.py $V/LRU $V/lru-p1      # expect identical before 2,700 s
```

Expected for `lru-p1`: mean QTTFT 0.9777 s and hit ratio 60.94 % over all 1,378 requests.

`--timeout-s` and `--worker-cpu-s` lift the runner's 30-minute replay limit and the policy worker's
600 CPU-second limit for these long scoring replays. Agents' own replays keep both limits.

## Limits

* One trace, one load, one server configuration, and uncalibrated timing tables.
* One agent run per policy. Agent runs vary; gaps under about 3 % between loops are not established.
* Four served windows with no burst, so nothing here speaks to overload.
* Agents tuned on single windows from an empty cache, and the all-previous and experiential agents
  were told that windows exist. Only the scoring in Experiment 5 treats the trace as one stream.
* The experiential and all-previous loops were not re-scored continuously.
* The experience folder carries no feedback on how an earlier policy did after it was deployed.
* In per-window replays (Experiments 2 to 4) a follow-up turn reuses its earlier turn's blocks only
  when both fall in the same window. The continuous trace does not have this limit, though the
  difference is small here: 691 linked follow-ups against 677 summed over the six cut windows.
* Requests longer than 131,072 tokens would be dropped by the converter; none were in these windows.
* Built-in ARC crashes on validation window w3 at x8 (`KeyError: None` in `vllm/core/evictor.py`).

## Files

| Path | What |
|---|---|
| `scripts/online_serving/lcp_read.py` | Read the public `lcp` trace; export a time range as JSONL |
| `scripts/online_serving/convert_window.py` | Cut a time range into simulator inputs (`sessions.jsonl`, `tasks_config.yaml`, `manifest.json`) |
| `scripts/online_serving/relocate_windows.py` | Fix `data_path` in converted windows after moving or unpacking them |
| `scripts/online_serving/sweep_window.py` | Replay a window at several loads with built-in policies, including refined OPT |
| `scripts/online_serving/run_window_agent.py`, `agent_run.sh` | One agent run: tune on one window, deploy on another; time limit, experience folder, tuning on several windows, replay cache |
| `scripts/online_serving/run_loops.sh`, `summarize_loops.py` | Experiment 4 driver and table |
| `scripts/online_serving/make_schedule_policy.py` | Build a time-switched policy from a timetable |
| `scripts/online_serving/replay_policy.py` | Replay a policy file, a schedule, an agent run's policy, or LRU on a window through the agent runner's replay |
| `scripts/online_serving/summarize_continuous.py`, `compare_replays.py` | Experiment 5 table; request-by-request comparison of two replays |
| `scripts/online_serving/check_time_limit.py`, `status.py`, `collect_results.py` | Checks and sheets for Experiments 2 and 3 |
| `scripts/online_serving/screen_hours.py`, `screen_headroom.py`, `summarize_screen.py`, `scale_window.py`, `plot_requests_per_window.py` | Trace screening and the requests-per-window plot |
| `docs/online-serving/policies/` | The 13 deployed policies from Experiment 4, with tune and deploy scores |
| `docs/online-serving/settings.json` | Engine settings for `replay_policy.py --run-json` |
| `policy_agent/runner.py` | Adds `--eval-timing end` (score the deploy window once, after the loop) and atomic split writes, which the scripts above use |
| `policy_agent/v2_bridge.py` | Adds `UNICACHE_POLICY_CPU_SECONDS` (worker CPU limit for scoring replays) and `UNICACHE_POLICY_HIDE_SESSION` |

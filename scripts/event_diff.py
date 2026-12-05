#!/usr/bin/env python3
"""What does a policy see at the start of a request? Summarise a hook event log.

  event_diff.py <events.tsv> [<events.tsv> ...]

Logs come from KVSIM_EVENT_LOG (kvpolicy/entry.py in the simulator, gpu/kv_hook.py on the GPU).
For every request after a session's first, at the moment its first block is cached:
  idle      prompt blocks of the session that turned idle since its previous request began and are still idle
  recached  of those, how many have their hash cached again within 60 s (the request, or a later one, recomputed them)
  hole      of the recached ones, how many sat BEHIND an evicted block of the same chain: the block the new
            request cached first (the first miss) had been evicted earlier, so the cached blocks after it
            could not be reached
Also: event counts, how a request's blocks are released (one batch, tail first?), and how its prompt
blocks are cached (how many separate times).
"""
import sys
from collections import Counter, defaultdict


def analyse(path):
    kinds = Counter()
    idle = {}                      # block id -> (hash, depth, session, is_output)
    info = {}                      # block id -> (hash, depth, session, is_output, request)
    last_req = {}                  # session -> request id of its latest request
    rel = defaultdict(list)        # session -> block ids idled since its latest request began
    evicted_at = {}                # hash -> last eviction time
    pending = []                   # (deadline, hash) of idle-at-start blocks awaiting a recache
    watch = {}                     # hash -> [t_start, counted?, behind_hole]
    starts = idle_total = recached = hole = 0
    per_start = Counter()
    release_batches = Counter()    # blocks released per (request, time)
    release_order_bad = 0
    last_idle = None               # (t, creator request, depth)
    cache_times = defaultdict(set) # request -> distinct times its prompt blocks were cached
    hit_kinds = Counter()
    first_c_after_evict = 0
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        kind, t = f[0], float(f[1])
        kinds[kind] += 1
        if kind == "S":
            continue
        bid, h, depth, out, req, sess = f[2], f[3], int(f[4]), f[5] == "1", f[6], f[7]
        if kind == "C":
            info[bid] = (h, depth, sess, out, req)
            if not out:
                cache_times[req].add(t)
            w = watch.get(h)
            if w and not w[1] and t - w[0] <= 60000:
                w[1] = True
                recached += 1
                hole += w[2]
            if sess != "None" and last_req.get(sess) != req:
                if sess in last_req:
                    starts += 1
                    still = [b for b in rel[sess] if b in idle]
                    per_start[min(len(still), 50)] += 1
                    idle_total += len(still)
                    # was the first block this request had to compute evicted earlier?
                    broke = h in evicted_at
                    first_c_after_evict += broke
                    for b in still:
                        bh, bd = idle[b][0], idle[b][1]
                        watch[bh] = [t, False, int(broke and bd > depth)]
                last_req[sess] = req
                rel[sess] = []
        elif kind == "I":
            if bid in info:
                h, depth, sess, out, req = info[bid]
                idle[bid] = (h, depth, sess, out)
                if not out and sess != "None":
                    rel[sess].append(bid)
                release_batches[(req, t)] += 1
                if last_idle and last_idle[0] == t and last_idle[1] == req and depth > last_idle[2]:
                    release_order_bad += 1
                last_idle = (t, req, depth)
        elif kind in ("H", "B"):
            idle.pop(bid, None)
            hit_kinds[(kind, f[8])] += 1
        elif kind == "E":
            idle.pop(bid, None)
            if bid in info:
                evicted_at[info[bid][0]] = t
                del info[bid]
    n_req = len(cache_times)
    print(f"== {path}")
    print("  events:", dict(sorted(kinds.items())), " hits by (kind, block was idle):", dict(sorted(hit_kinds.items())))
    print(f"  requests that cached prompt blocks: {n_req}; cached at one moment: "
          f"{sum(1 for v in cache_times.values() if len(v) == 1)}, at 2: {sum(1 for v in cache_times.values() if len(v) == 2)}, "
          f"at 3+: {sum(1 for v in cache_times.values() if len(v) > 2)}")
    sizes = Counter(min(v, 50) for v in release_batches.values())
    print(f"  release batches (same request, same time): {len(release_batches)}; out-of-order steps inside a batch: {release_order_bad}")
    print(f"  request starts after a session's first: {starts}")
    print(f"    session blocks still idle at that moment: {idle_total} ({idle_total / max(starts, 1):.1f} per start); "
          f"starts with 0: {per_start[0]}, 1-5: {sum(v for k, v in per_start.items() if 1 <= k <= 5)}, "
          f"6-49: {sum(v for k, v in per_start.items() if 6 <= k < 50)}, 50+: {per_start[50]}")
    print(f"    of those, hash cached again within 60 s: {recached}; of which behind an evicted block (hole): {hole}")
    print(f"    starts whose first computed block had been evicted before: {first_c_after_evict}")


for p in sys.argv[1:]:
    analyse(p)

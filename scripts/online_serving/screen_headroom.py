"""Pass 2 trace screen: block-level LRU / FIFO / Belady-OPT hit ratio per time window.

First-order only: requests are served in arrival order with no timing, batching or pinning, and
every window starts from a cold cache. Hit = longest cached prefix of the request's block ids.
Token-weighted hit ratio = sum(hit tokens) / sum(prompt tokens), as in the project metric.

Usage: python screen_headroom.py <name> <trace.jsonl> <block_size> <window_s> <cap_tokens,...> [first_win last_win]
"""
import json, sys, heapq
from collections import OrderedDict

name, path, bs, win_s = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
caps = [int(float(c)) for c in sys.argv[5].split(",")]
lo, hi = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (0, 10**9)
win_ms = win_s * 1000


def ordered(reqs, cap, refresh):
    """LRU (refresh=True) or FIFO (refresh=False). Deepest block is oldest within a request."""
    cache, hit = OrderedDict(), 0
    for inp, ids in reqs:
        n = 0
        for h in ids:
            if h in cache: n += 1
            else: break
        hit += min(inp, n * bs)
        for h in reversed(ids):
            if h in cache:
                if refresh: cache.move_to_end(h)
            else:
                cache[h] = None
        while len(cache) > cap:
            cache.popitem(last=False)
    return hit


def belady(reqs, cap):
    INF = 1 << 60
    nxt, last = [], {}
    for i in range(len(reqs) - 1, -1, -1):          # next request index that touches each block
        row = []
        for h in reqs[i][1]:
            row.append(last.get(h, INF)); last[h] = i
        nxt.append(row)
    nxt.reverse()
    cache, heap, hit = {}, [], 0                     # cache: block -> next use
    for i, (inp, ids) in enumerate(reqs):
        n = 0
        for h in ids:
            if h in cache: n += 1
            else: break
        hit += min(inp, n * bs)
        for h, t in zip(ids, nxt[i]):
            cache[h] = t
            heapq.heappush(heap, (-t, h))
        while len(cache) > cap:
            t, h = heapq.heappop(heap)
            if cache.get(h) == -t:
                del cache[h]
    return hit


def flush(w, reqs):
    if not reqs or not (lo <= w <= hi): return
    tok = sum(r[0] for r in reqs)
    out = [f"{w:4d} {len(reqs):6d} {tok / 1e6:7.2f}"]
    for c in caps:
        cap = max(1, c // bs)
        l, f, o = ordered(reqs, cap, True), ordered(reqs, cap, False), belady(reqs, cap)
        out.append(f"{100 * l / tok:6.1f} {100 * f / tok:6.1f} {100 * o / tok:6.1f} {100 * (o - l) / tok:+6.1f}")
    print(" | ".join(out), flush=True)


print(f"\n== {name}: window {win_s:.0f}s, block {bs} tokens; per capacity: LRU% FIFO% OPT% (OPT-LRU pp)")
print(" win   reqs  tokM  | " + " | ".join(f"cap {c / 1e6:.2f}M tok".center(27) for c in caps))
cur, reqs = None, []
with open(path) as f:
    for line in f:
        r = json.loads(line)
        w = int(r["timestamp"] // win_ms)
        if w > hi: break
        if w != cur:
            flush(cur, reqs); cur, reqs = w, []
        if w >= lo:
            reqs.append((r["input_length"], r["hash_ids"]))
flush(cur, reqs)

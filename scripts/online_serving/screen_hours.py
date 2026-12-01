"""Pass 1 trace screen: per-hour traffic and prefix reuse (cold cache at each hour start, unlimited size).

Usage: python screen_hours.py <name> <trace.jsonl> <block_size_tokens> [window_s=3600]
Prints one row per window plus a summary line. Reads only; writes nothing.
"""
import json, sys, statistics as st

name, path, bs = sys.argv[1], sys.argv[2], int(sys.argv[3])
win_ms = float(sys.argv[4]) * 1000 if len(sys.argv) > 4 else 3600e3

rows = []            # per window: [reqs, in_tok, out_tok, hit_tok, turns>1 share proxy]
cur, seen, acc = None, set(), None
with open(path) as f:
    for line in f:
        r = json.loads(line)
        w = int(r["timestamp"] // win_ms)
        if w != cur:
            if acc: rows.append((cur, acc))
            cur, seen, acc = w, set(), [0, 0, 0, 0]
        ids = r["hash_ids"]
        n = 0
        for h in ids:
            if h in seen: n += 1
            else: break
        seen.update(ids[n:])
        inp = r["input_length"]
        acc[0] += 1; acc[1] += inp; acc[2] += r["output_length"]; acc[3] += min(inp, n * bs)
if acc: rows.append((cur, acc))

print(f"\n== {name}: {len(rows)} windows with traffic, span {rows[-1][0] + 1} windows of {win_ms / 1000:.0f}s")
show = rows if len(rows) <= 12 else rows[:6] + rows[len(rows) // 2 - 1: len(rows) // 2 + 2] + rows[-3:]
print("  win    reqs  in_tokM  mean_in  out/in  reuse%")
for w, (q, i, o, h) in show:
    print(f"  {w:4d} {q:7d} {i / 1e6:8.2f} {i / q:8.0f} {o / max(i, 1):7.2f} {100 * h / max(i, 1):7.1f}")
q = [a[0] for _, a in rows]; tok = [a[1] / 1e6 for _, a in rows]
reuse = [100 * a[3] / max(a[1], 1) for _, a in rows]
def rng(v): return f"min {min(v):.1f} / median {st.median(v):.1f} / max {max(v):.1f}"
print(f"  reqs per window: {rng(q)}")
print(f"  in_tokM per window: {rng(tok)}")
print(f"  reuse% per window: {rng(reuse)}")

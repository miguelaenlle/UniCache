"""Summarise screen_headroom.py outputs into one row per trace (at one cache capacity).

Usage: python summarize_screen.py <out.csv> <cap label, e.g. 0.53M> <screen txt>... [name:first-last ...]
A `name:first-last` argument adds a row restricted to that window range of trace `name`.
"""
import csv, re, sys

out, cap, args = sys.argv[1], sys.argv[2], sys.argv[3:]
ranges = [a for a in args if ":" in a and not a.endswith(".txt")]
sections = {}
for path in (a for a in args if a not in ranges):
    name = col = None
    for line in open(path):
        m = re.match(r"== (\S+): window (\d+)s, block (\d+)", line)
        if m:
            name = m.group(1); sections[name] = dict(window_s=int(m.group(2)), block=int(m.group(3)), rows=[]); continue
        if name and line.lstrip().startswith("win"):
            caps = re.findall(r"cap ([\d.]+M) tok", line); col = caps.index(cap) if cap in caps else None; continue
        if name and col is not None and "|" in line:
            parts = line.split("|"); w, reqs, tok = parts[0].split(); lru, fifo, opt, gap = parts[1 + col].split()
            sections[name]["rows"].append((int(w), int(reqs), float(tok), float(lru), float(fifo), float(opt), float(gap)))

def row(label, s, rows):
    rng = lambda i, f="{:.1f}": f"{f.format(min(r[i] for r in rows))} to {f.format(max(r[i] for r in rows))}"
    return {"trace": label, "window_s": s["window_s"], "block_tokens": s["block"], "windows": len(rows),
            "requests_per_window": rng(1, "{:d}"), "prompt_tokens_M_per_window": rng(2),
            f"lru_hit_pct_cap{cap}": rng(3), f"fifo_hit_pct_cap{cap}": rng(4), f"opt_hit_pct_cap{cap}": rng(5),
            f"opt_minus_lru_pp_cap{cap}": rng(6), "lru_hit_spread_pp": f"{max(r[3] for r in rows) - min(r[3] for r in rows):.1f}"}

table = [row(n, s, s["rows"]) for n, s in sections.items() if s["rows"]]
for spec in ranges:
    n, r = spec.split(":"); a, b = map(int, r.split("-")); s = sections[n]
    table.append(row(f"{n}[{a}-{b}]", s, [x for x in s["rows"] if a <= x[0] <= b]))
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
for t in table: print(" | ".join(str(v) for v in t.values()))

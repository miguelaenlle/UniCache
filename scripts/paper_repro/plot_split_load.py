"""Plot offered load and QTTFT over time for an agent run's tune and eval splits.

Usage: python scripts/paper_repro/plot_split_load.py <policy-agent run dir> [baseline=LRU] [bucket_s=30]
Load = prompt tokens arriving per second, stacked by task (sessions mapped to tasks via the split yamls).
"""
import csv, sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

run = Path(sys.argv[1]); base = sys.argv[2] if len(sys.argv) > 2 else "LRU"
B = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # categorical slots 1-5, fixed order
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e6e5df"
splits = run / "internal" / "splits"
data = {}
for split in ("tune", "eval"):
    cfg = yaml.safe_load((splits / f"{split}.yaml").read_text())
    sid2task = {sid: t["name"] for t in cfg["tasks"] for sid in t["frozen_arrivals"]}
    tasks = [t["name"] for t in cfg["tasks"]]
    f = next((run / "internal" / "baselines" / base / split).rglob("latency_requests.csv"))
    load = defaultdict(lambda: defaultdict(float)); q = defaultdict(list)
    for r in csv.DictReader(open(f)):
        sid = r["request_id"][len("id_"):].rsplit("_turn_", 1)[0]
        b = int(float(r["arrival_s"]) // B)
        load[sid2task[sid]][b] += int(r["prompt_tokens"]) / B
        q[b].append(float(r["ttft_s"]))
    data[split] = (tasks, load, q)

nb = max(max(q) for _, _, q in data.values()) + 1
fig, ax = plt.subplots(2, 2, figsize=(12, 6.5), sharex=True, sharey="row")
for c, split in enumerate(("tune", "eval")):
    tasks, load, q = data[split]
    x = [i * B / 60 for i in range(nb)]
    bottom = [0.0] * nb
    for k, t in enumerate(tasks):
        y = [load[t].get(i, 0.0) / 1000 for i in range(nb)]
        ax[0, c].fill_between(x, bottom, [b + v for b, v in zip(bottom, y)], step="post",
                              color=COLORS[k], lw=0, label=t)
        bottom = [b + v for b, v in zip(bottom, y)]
    mean_q = [sum(q[i]) / len(q[i]) if q.get(i) else float("nan") for i in range(nb)]
    ax[1, c].step(x, mean_q, where="post", color=COLORS[0], lw=2)
    ax[0, c].set_title(f"{split} split", color=INK, loc="left", fontsize=12)
    ax[1, c].set_xlabel("simulated time (min)", color=MUTED)
for a in ax.flat:
    a.grid(axis="y", color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    for s in ("left", "bottom"): a.spines[s].set_color(GRID)
    a.tick_params(colors=MUTED)
ax[0, 0].set_ylabel(f"prompt k-tokens/s arriving\n({B:.0f} s buckets)", color=MUTED)
ax[1, 0].set_ylabel(f"mean QTTFT under {base} (s)", color=MUTED)
ax[0, 1].legend(frameon=False, fontsize=9, loc="upper right")
fig.suptitle(f"{run.name}: offered load and QTTFT over time", color=INK, x=0.01, ha="left")
fig.tight_layout()
out = run / f"split-load-{base}.png"; fig.savefig(out, dpi=140, facecolor="white"); print(out)

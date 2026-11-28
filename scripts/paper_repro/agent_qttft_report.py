#!/usr/bin/env python3
"""Tables and figures for the QTTFT agent experiment (docs/qttft-agent-experiment.md).

Reads only run artifacts: each run folder's run.json, baseline-results.json, submissions.jsonl,
selection.json, stop.json and the replays' latency_summary.json files. OPT and NONE come from the
load sweep (result/paper-repro/load-sweep/load-sweep.csv, config a100-3b/seqs32).

    .venv-sim312/bin/python scripts/paper_repro/agent_qttft_report.py RUN_T1 RUN_T2 RUN_T3

Writes result/paper-repro/agent-qttft/{results.csv,summary.csv,submissions.csv,
hit-ratio-vs-qttft.csv,figures/}.
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT/'result/paper-repro/load-sweep/load-sweep.csv'
OUT = ROOT/'result/paper-repro/agent-qttft'
TRACES = {'hybrid-t1': 'T1', 'hybrid-t2': 'T2', 'hybrid-t3': 'T3'}
HEURISTICS = ['LRU', 'UniCache', 'LFU', 'FIFO', 'LeCaR', 'ARC', 'WA']
SPLITS = ['tune', 'eval']
# Colourblind-safe categorical slots (same LRU / UniCache / OPT colours as load_sweep_plot.py).
COLOR = {'LRU': '#2a78d6', 'UniCache': '#eb6834', 'Agent': '#6250d6', 'OPT': '#1baf7a'}
OTHER, INK, MUTED, GRID = '#9a9993', '#0b0b0b', '#52514e', '#e4e3df'
PLOT_ORDER = ['LRU', 'LFU', 'FIFO', 'LeCaR', 'ARC', 'WA', 'UniCache', 'Agent', 'OPT']  # NONE left out


def load_json(path):
    return json.loads(Path(path).read_text())


def one(paths, what):
    paths = list(paths)
    if len(paths) != 1:
        raise SystemExit(f'Expected one {what}, found {len(paths)}')
    return paths[0]


def latency(folder):
    """latency_summary.json of the single replay under folder."""
    return load_json(one(Path(folder).glob('**/latency_summary.json'), f'latency_summary.json in {folder}'))


def sweep_rows():
    rows = {}
    with SWEEP.open() as f:
        for r in csv.DictReader(f):
            if r['config'] == 'a100-3b/seqs32':
                rows[(r['trace'], r['split'], float(r['load']), r['policy'])] = r
    return rows


def pct(a, b):
    return 100*(a/b - 1)


def read_run(run, sweep):
    run = Path(run)
    meta = load_json(run/'run.json')['args']
    trace_flag = meta['trace']
    trace, load = TRACES[trace_flag], float(meta['load'])
    base = load_json(run/'baseline-results.json')
    subs = [json.loads(line) for line in (run/'submissions.jsonl').read_text().splitlines() if line.strip()]
    selection = load_json(run/'selection.json')['submission']
    stop = load_json(run/'stop.json') if (run/'stop.json').exists() else {'reason': 'missing'}

    # Recompute selection: the ok row with the lowest tune mean QTTFT, earliest on ties.
    ok = [s for s in subs if s['status'] == 'ok']
    best = min(ok, key=lambda s: (s['tune']['ttft_mean_s'], s['submission'])) if ok else None
    if (best['submission'] if best else None) != selection:
        raise SystemExit(f'{run.name}: selection.json says {selection}, recomputed {best and best["submission"]}')

    rows = []
    for name in ['NONE', *HEURISTICS, 'Agent', 'OPT']:
        for split in SPLITS:
            row = {'trace': trace, 'trace_flag': trace_flag, 'load': load, 'split': split, 'policy': name,
                   'source': '', 'submission': ''}
            if name in ('NONE', 'OPT'):
                r = sweep[(trace, split, load, name)]
                row.update(source='load-sweep', qttft_mean_s=float(r['qttft_mean_s']),
                           qttft_p90_s=float(r['qttft_p90_s']), qttft_p99_s=float(r['qttft_p99_s']),
                           hit_ratio=float(r['hit_ratio']), requests=int(r['requests']))
            elif name == 'Agent':
                if best is None or split not in best:
                    continue
                s = best[split]
                lat = latency(run/'internal'/f'submission-{best["submission"]:04d}'/split)
                row.update(source='run', submission=best['submission'], qttft_mean_s=s['ttft_mean_s'],
                           qttft_p90_s=s['ttft_p90_s'], qttft_p99_s=lat['ttft_s']['p99'],
                           hit_ratio=s['token_weighted_hit_ratio'], requests=s['requests'])
            else:
                s = base.get(name, {}).get(split)
                if s is None:
                    continue
                lat = latency(run/'internal'/'baselines'/name/split/'replay')
                row.update(source='run', qttft_mean_s=s['ttft_mean_s'], qttft_p90_s=s['ttft_p90_s'],
                           qttft_p99_s=lat['ttft_s']['p99'], hit_ratio=s['token_weighted_hit_ratio'],
                           requests=s['requests'])
            if row['source'] == 'run' and abs(row['qttft_mean_s'] - lat['ttft_s']['mean']) > 1e-12:
                raise SystemExit(f'{run.name}: {name}/{split} mean differs from its latency summary')
            rows.append(row)

    get = {(r['policy'], r['split']): r for r in rows}
    heur = [h for h in HEURISTICS if (h, 'tune') in get and (h, 'eval') in get]
    best_h = min(heur, key=lambda h: get[(h, 'tune')]['qttft_mean_s'])
    for r in rows:
        r['best_heuristic'] = int(r['policy'] == best_h)

    per_sub = []
    for s in subs:
        entry = {'trace': trace, 'submission': s['submission'], 'status': s['status'],
                 'selected': int(s['submission'] == selection)}
        for split in SPLITS:
            if split in s:
                entry[f'{split}_qttft_mean_s'] = s[split]['ttft_mean_s']
                entry[f'{split}_hit_ratio'] = s[split]['token_weighted_hit_ratio']
        entry['eval_error'] = s.get('eval_error', '')
        per_sub.append(entry)

    lru_e = get[('LRU', 'eval')]['qttft_mean_s']
    summary = {'trace': trace, 'trace_flag': trace_flag, 'load': load, 'run': run.name,
               'stop_reason': stop.get('reason'),
               'agent_submissions': sum(1 for s in subs if s['submission'] > 0),
               'failed_submissions': sum(1 for s in subs if s['submission'] > 0 and s['status'] != 'ok'),
               'correctness_failed': sum(1 for s in subs if s['status'] == 'correctness_failed'),
               'validity_failed': sum(1 for s in subs if s['status'] == 'validity_failed'),
               'eval_errors': sum(1 for s in subs if s.get('eval_error')),
               'selected_submission': selection, 'best_heuristic': best_h,
               'unicache_vs_lru_eval_pct': pct(get[('UniCache', 'eval')]['qttft_mean_s'], lru_e),
               'opt_vs_lru_eval_pct': pct(get[('OPT', 'eval')]['qttft_mean_s'], lru_e)}
    if ('Agent', 'eval') in get:
        a = get[('Agent', 'eval')]['qttft_mean_s']
        summary['agent_vs_lru_eval_pct'] = pct(a, lru_e)
        summary['agent_vs_best_heuristic_eval_pct'] = pct(a, get[(best_h, 'eval')]['qttft_mean_s'])
        summary['agent_vs_lru_tune_pct'] = pct(get[('Agent', 'tune')]['qttft_mean_s'], get[('LRU', 'tune')]['qttft_mean_s'])
        summary['agent_vs_best_heuristic_tune_pct'] = pct(get[('Agent', 'tune')]['qttft_mean_s'],
                                                          get[(best_h, 'tune')]['qttft_mean_s'])
    return rows, per_sub, summary, get


def figure(trace, per_sub, get, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    ink, muted, grid = '#0b0b0b', '#52514e', '#e4e3df'
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ok = [s for s in per_sub if s['status'] == 'ok']
    ax.plot([s['submission'] for s in ok], [s['tune_qttft_mean_s'] for s in ok], '-o', color='#2a78d6',
            lw=2, ms=6, label='Agent submission (ok)', zorder=3)
    failed = [s['submission'] for s in per_sub if s['status'] != 'ok']
    for name, color, style in [('LRU', '#eb6834', '--'), ('UniCache', '#1baf7a', '--'), ('OPT', muted, ':')]:
        y = get[(name, 'tune')]['qttft_mean_s']
        ax.axhline(y, color=color, ls=style, lw=1.5, zorder=2)
        ax.annotate(f'{name} {y:.2f} s', xy=(1, y), xycoords=('axes fraction', 'data'), xytext=(4, 0),
                    textcoords='offset points', va='center', fontsize=8, color=ink)
    sel = [s for s in per_sub if s['selected']]
    if sel:
        ax.plot(sel[0]['submission'], sel[0]['tune_qttft_mean_s'], '*', ms=15, color=ink, zorder=4,
                label=f'Selected (submission {sel[0]["submission"]})')
    lo, hi = ax.get_ylim()
    if failed:
        ax.plot(failed, [lo + 0.02*(hi-lo)]*len(failed), 'x', color='#e34948', ms=7, mew=2,
                label='Failed submission (no score)', zorder=3)
    ax.set_ylim(lo, hi)
    ax.set(xlabel='Submission (0 = unchanged LRU)', ylabel='Tune mean QTTFT (s)',
           title=f'{trace}: tune mean QTTFT by submission')
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis='y', color=grid, lw=0.8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc='best')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cells(rows):
    """(split, trace, load, {policy: row}) for every panel, tune row first."""
    traces = sorted({r['trace'] for r in rows})
    for split in SPLITS:
        for t in traces:
            cell = {r['policy']: r for r in rows if r['trace'] == t and r['split'] == split}
            yield split, t, next(iter(cell.values()))['load'], cell


def panel_grid(rows, width, height):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len({r['trace'] for r in rows})
    fig, axes = plt.subplots(len(SPLITS), n, figsize=(width*n, height*len(SPLITS)), squeeze=False)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    return plt, fig, axes.flat


def policy_figure(rows, path):
    """Mean QTTFT of every policy on each half, with its hit ratio written next to the bar."""
    plt, fig, axes = panel_grid(rows, 4.7, 3.3)
    for ax, (split, t, load, cell) in zip(axes, cells(rows)):
        names = [n for n in PLOT_ORDER if n in cell]
        vals = [cell[n]['qttft_mean_s'] for n in names]
        ax.barh(range(len(names)), vals, height=0.72, color=[COLOR.get(n, OTHER) for n in names])
        for y, (n, v) in enumerate(zip(names, vals)):
            ax.text(v, y, f' {v:.2f} s · {100*cell[n]["hit_ratio"]:.1f} %', va='center', fontsize=8, color=INK)
        ax.set_yticks(range(len(names)), names, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals)*1.45)
        ax.grid(axis='x', color=GRID, lw=0.8)
        ax.set_title(f'T#{t[1:]} ×{load:g}, {split}', fontsize=10)
        if split == SPLITS[-1]:
            ax.set_xlabel('Mean QTTFT (s)')
    fig.suptitle('Mean QTTFT by policy (lower is better). Next to each bar: mean QTTFT · token-weighted hit ratio',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def place_labels(ax, points, fontsize=8):
    """Label each (name, x, y) point at the nearby spot that overlaps the fewest points and labels."""
    from matplotlib.transforms import Bbox
    px = ax.figure.dpi/72
    data = {n: (x, y) for n, x, y in points}
    xy = {n: ax.transData.transform(d) for n, d in data.items()}   # pixels, for overlap tests only
    taken = [Bbox.from_extents(u - 5*px, v - 5*px, u + 5*px, v + 5*px) for u, v in xy.values()]
    spots = [(dx*r, dy*r) for r in (9, 16, 24) for dx, dy in
             [(1, 0.8), (-1, 0.8), (1, -0.8), (-1, -0.8), (0, 1.2), (0, -1.2), (1.2, 0), (-1.2, 0)]]
    for n, _, _ in sorted(points, key=lambda q: q[0] not in COLOR):   # coloured policies first
        w, h = (0.7*len(n) + 0.8)*fontsize*px, 1.4*fontsize*px
        best = None
        for dx, dy in spots:
            cx = xy[n][0] + dx*px + (w/2 if dx > 0 else -w/2 if dx < 0 else 0)
            cy = xy[n][1] + dy*px
            box = Bbox.from_extents(cx - w/2, cy - h/2, cx + w/2, cy + h/2)
            cost = sum(box.overlaps(t) for t in taken) + 3*(not ax.bbox.contains(cx - w/2, cy - h/2)
                                                            or not ax.bbox.contains(cx + w/2, cy + h/2))
            if best is None or cost < best[0]:
                best = (cost, dx, dy, box)
        _, dx, dy, box = best
        taken.append(box)
        ax.annotate(n, data[n], xytext=(dx, dy), textcoords='offset points',
                    fontsize=fontsize, ha='left' if dx > 0 else 'right' if dx < 0 else 'center', va='center',
                    color=INK if n in COLOR else MUTED,
                    arrowprops={'arrowstyle': '-', 'color': MUTED, 'lw': 0.6, 'shrinkA': 1, 'shrinkB': 4})


def hit_figure(rows, per_sub, path):
    """Mean QTTFT against hit ratio, one point per policy; returns the rank correlations."""
    from scipy.stats import spearmanr
    plt, fig, axes = panel_grid(rows, 4.7, 3.6)
    stats, labels = [], []
    for ax, (split, t, load, cell) in zip(axes, cells(rows)):
        names = [n for n in PLOT_ORDER if n in cell]
        hit = [100*cell[n]['hit_ratio'] for n in names]
        q = [cell[n]['qttft_mean_s'] for n in names]
        for n, x, y in zip(names, hit, q):
            ax.plot(x, y, 'o', ms=8, color=COLOR.get(n, OTHER), mec='white', mew=1.5, zorder=3 if n in COLOR else 2)
        labels.append((ax, list(zip(names, hit, q))))
        rho = spearmanr(hit, q).statistic
        stats.append({'trace': t, 'split': split, 'points': 'policies', 'n': len(names), 'spearman_rho': rho})
        ax.text(0.03, 0.05, f'Spearman ρ = {rho:.2f} (n = {len(names)})', transform=ax.transAxes, ha='left',
                va='bottom', fontsize=8, color=MUTED)
        ax.margins(x=0.14, y=0.16)
        ax.grid(color=GRID, lw=0.8)
        ax.set_title(f'T#{t[1:]} ×{load:g}, {split}', fontsize=10)
        ax.set_ylabel('Mean QTTFT (s)')
        if split == SPLITS[-1]:
            ax.set_xlabel('Token-weighted hit ratio (%)')
    fig.suptitle('Mean QTTFT against hit ratio, one point per policy (NONE left out)', fontsize=11)
    fig.tight_layout()
    fig.canvas.draw()   # fix the layout before placing labels in pixel coordinates
    for ax, points in labels:
        place_labels(ax, points)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    # Same question inside each agent run, on tune only (eval is scored for selection, not for analysis).
    for t in sorted({s['trace'] for s in per_sub}):
        ok = [s for s in per_sub if s['trace'] == t and s['status'] == 'ok']
        rho = spearmanr([s['tune_hit_ratio'] for s in ok], [s['tune_qttft_mean_s'] for s in ok]).statistic
        stats.append({'trace': t, 'split': 'tune', 'points': 'agent submissions', 'n': len(ok), 'spearman_rho': rho})
    return stats


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', help='policy-agent run folders')
    p.add_argument('--out', type=Path, default=OUT)
    args = p.parse_args()
    sweep = sweep_rows()
    (args.out/'figures').mkdir(parents=True, exist_ok=True)
    all_rows, all_subs, summaries = [], [], []
    for run in args.runs:
        rows, per_sub, summary, get = read_run(run, sweep)
        all_rows += rows
        all_subs += per_sub
        summaries.append(summary)
        figure(summary['trace'], per_sub, get, args.out/'figures'/f'{summary["trace_flag"]}-tune-by-submission.png')
    order = {'T1': 0, 'T2': 1, 'T3': 2}
    all_rows.sort(key=lambda r: (order[r['trace']], SPLITS.index(r['split'])))
    write_csv(args.out/'results.csv', all_rows)
    write_csv(args.out/'submissions.csv', sorted(all_subs, key=lambda r: (order[r['trace']], r['submission'])))
    write_csv(args.out/'summary.csv', sorted(summaries, key=lambda r: order[r['trace']]))
    policy_figure(all_rows, args.out/'figures'/'qttft-by-policy.png')
    stats = hit_figure(all_rows, all_subs, args.out/'figures'/'hit-ratio-vs-qttft.png')
    write_csv(args.out/'hit-ratio-vs-qttft.csv', stats)
    for r in stats:
        print(f'{r["trace"]} {r["split"]} {r["points"]}: Spearman rho {r["spearman_rho"]:.3f} (n={r["n"]})')

    # Markdown rows for the doc, generated from the same numbers.
    for s in sorted(summaries, key=lambda r: order[r['trace']]):
        t = s['trace']
        rows = {(r['policy'], r['split']): r for r in all_rows if r['trace'] == t}
        print(f'\n{t} x{s["load"]:g}: {s}')
        for split in SPLITS:
            cells = [f'{rows[(n, split)]["qttft_mean_s"]:.2f}' if (n, split) in rows else ''
                     for n in ['NONE', 'LRU', 'UniCache', 'LFU', 'FIFO', 'LeCaR', 'ARC', 'WA', 'Agent', 'OPT']]
            print(f'| {t} | {split} | ' + ' | '.join(cells) + ' |')
        for split in SPLITS:
            cells = [f'{rows[(n, split)]["qttft_p99_s"]:.2f}' if (n, split) in rows else '' for n in ['LRU', 'UniCache', 'Agent', 'OPT']]
            cells += [f'{100*rows[(n, split)]["hit_ratio"]:.1f}' if (n, split) in rows else '' for n in ['LRU', 'UniCache', 'Agent', 'OPT']]
            print(f'| {t} | {split} p99/hit | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()

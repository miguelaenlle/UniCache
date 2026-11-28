#!/usr/bin/env python3
"""Build result/paper-repro/load-sweep/report.html: one self-contained page.

Reads the prose from report-text.md-like sections in report-text.html (written by hand
after looking at the results), the five figures (embedded as base64) and capacity.csv.

    .venv-sim312/bin/python scripts/paper_repro/load_sweep_report.py

report-text.html holds HTML fragments separated by lines '<!-- section: NAME -->';
sections: conclusion, fig:<png name> (one sentence per figure), caveats, extra.
"""
import base64
import csv
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "result/paper-repro/load-sweep"
FIGS = [("qttft-vs-load.png", "Mean QTTFT vs load"),
        ("ratio-vs-load.png", "QTTFT relative to LRU"),
        ("hit-ratio-vs-load.png", "Hit ratio vs load"),
        ("capacity.png", "Capacity at 0.5 s"),
        ("p90-vs-load.png", "p90 QTTFT vs load")]


def sections(path: Path):
    out, name = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("<!-- section:"):
            name = line.split(":", 1)[1].strip(" ->")
            out[name] = []
        elif name:
            out[name].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def capacity_table(config="a100-3b/seqs32"):
    rows = [r for r in csv.DictReader(open(OUT / "capacity.csv")) if r["config"] == config]
    units = []
    for r in rows:
        if (r["trace"], r["split"]) not in units:
            units.append((r["trace"], r["split"]))
    pols = ["NONE", "LRU", "UniCache", "OPT"]
    head = "".join(f"<th>{p}</th>" for p in pols)
    body = []
    for t, s in units:
        cells = []
        for p in pols:
            r = next((r for r in rows if r["trace"] == t and r["split"] == s and r["policy"] == p), None)
            if r is None:
                cells.append("<td>—</td>")
                continue
            v = r["capacity_at_0p5s"]
            mark = {"lower_bound": "≥", "upper_bound": "≤"}.get(r["capacity_bound"], "")
            cells.append(f"<td>{mark}{float(v):.2f}<br><small>knee {r['knee_load'] or '—'}</small></td>")
        body.append(f"<tr><th>T#{t[1:]} {s}</th>{''.join(cells)}</tr>")
    return (f"<table><tr><th>Half</th>{head}</tr>{''.join(body)}</table>"
            "<p><small>Capacity = load (× trace arrival rate) at which mean QTTFT crosses 0.5 s, "
            "interpolated on log QTTFT; knee = smallest swept load above 0.5 s; ≥ = never crossed "
            "within the swept loads.</small></p>")


def main():
    text = sections(OUT / "report-text.html")
    parts = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>",
             "<meta name='viewport' content='width=device-width,initial-scale=1'>",
             "<title>QTTFT load sweep</title><style>",
             "body{font-family:-apple-system,system-ui,sans-serif;max-width:900px;margin:0 auto;"
             "padding:16px;line-height:1.45;color:#1b1b1a;background:#fcfcfb}",
             "img{width:100%;height:auto;border:1px solid #e4e3df}",
             "table{border-collapse:collapse;font-size:14px;width:100%;overflow-x:auto;display:block}",
             "td,th{border:1px solid #d8d7d2;padding:4px 8px;text-align:right}th{background:#f2f1ed}",
             "h1{font-size:22px}h2{font-size:18px;margin-top:28px}.lead{background:#eef4fc;"
             "padding:12px 16px;border-left:4px solid #2a78d6}",
             "</style></head><body>",
             "<h1>QTTFT vs load on the Hybrid trace halves (simulator, A100-3B, batch cap 32)</h1>",
             f"<div class='lead'>{text.get('conclusion', '')}</div>"]
    for png, title in FIGS:
        f = OUT / "figures" / png
        if not f.is_file():
            continue
        b64 = base64.b64encode(f.read_bytes()).decode()
        parts += [f"<h2>{html.escape(title)}</h2>", f"<p>{text.get('fig:' + png, '')}</p>",
                  f"<img alt='{html.escape(title)}' src='data:image/png;base64,{b64}'>"]
    parts += ["<h2>Capacity table</h2>", capacity_table()]
    if text.get("extra"):
        parts += [text["extra"]]
    parts += ["<h2>Caveats</h2>", text.get("caveats", ""), "</body></html>"]
    (OUT / "report.html").write_text("\n".join(parts))
    print(f"wrote {OUT / 'report.html'}")


if __name__ == "__main__":
    main()

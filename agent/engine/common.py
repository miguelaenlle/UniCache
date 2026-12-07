#!/usr/bin/env python3
"""Shared pieces of the whole-engine agent harness (Experiment 3): the agent edits the simulator's engine source
instead of a policy file.

Layout (all under runs/engine/):
  _base/tree     clean copy of aisim/ (Cargo files and crates/) plus agent/engine/pricer-audit.patch
  _base/target   cargo build cache of that tree; each run starts from a copy-on-write clone of it
  _base/pysrc    copy of the simulator's Python package with the unedited engine library (the LRU reference)
  <run>/ws       what the agent sees: TASK.md, OUTLINE.md, src/ (crates/core/src of the tree), bin/submit, reports/
  <run>/build    this run's tree, build cache and Python package; never the installed simulator
  <run>/private  the tune trace (and, after the run, the held-out trace)

A submission is the set of files under ws/src/engine that differ from the clean tree, minus the protected ones. They
are copied onto the run's clean tree, which is built and replayed with the frozen scripts/run_replay.py; edits anywhere
else never reach the build. Each replay writes an audit log from protected code (one line per pricing call of the
timing model and one per pass the replay loop starts), which audit() checks.
"""
import collections
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
BASE = ROOT / "runs/engine/_base"
SRC = "crates/core/src"  # inside a tree
BASE_SRC = BASE / "tree" / SRC
PATCH = Path(__file__).resolve().parent / "pricer-audit.patch"
SANDBOX = "(version 1)(allow default)(deny network*)"

EDITABLE = "engine"  # relative to SRC: the only directory whose edits are applied
PROTECTED = {"engine/timing.rs", "engine/common/perf_model.rs"}  # inside EDITABLE, but part of the timing model
MAX_SEQS, PASS_TOKENS, BLOCK = 32, 8192, 16

# New code may not do these. Checked on the lines a submission adds (a line moved unchanged is not "added").
FORBIDDEN = [
    (r"std\s*::\s*(fs|env|process|net|thread|os)\b|\b(File|OpenOptions|Command)\s*::", "file, environment, process or network access"),
    (r"\b(Instant|SystemTime)\b", "wall-clock time"),
    (r"\binclude(_str|_bytes)?\s*!|#\s*\[\s*path\b|\b(option_)?env\s*!", "pulling in files or build-time environment"),
    (r"\bunsafe\b|\bextern\b|\blibc\b", "unsafe or foreign code"),
    (r"\bpyo3\b|\bPython\s*::|\bPy[A-Z]\w*\b", "calling Python"),
    (r"kvsim_audit|KVSIM", "the harness's audit log"),
    (r"max_output_tokens|output_capacity_hint|to_completion|planned_output|max_tokens|output_len",
     "a request's output length (a real server does not know it before the request ends)"),
]

BUILD_ENV = {
    "PATH": "/usr/bin:/bin:/usr/sbin:/opt/homebrew/bin:" + os.environ.get("PATH", ""),
    "CARGO_PROFILE_RELEASE_STRIP": "false", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "64",
    "CARGO_PROFILE_RELEASE_LTO": "off", "CARGO_PROFILE_RELEASE_INCREMENTAL": "true", "CARGO_BUILD_JOBS": "4",
}
BUILD_CMD = ["cargo", "rustc", "--release", "--offline", "-p", "aisim-core", "--lib", "--crate-type", "cdylib",
             "--features", "extension-module", "--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]


def clone(src: Path, dst: Path):
    """Copy-on-write copy of a directory (APFS clone)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-Rc", str(src), str(dst)], check=True)


def build(tree: Path, target: Path, pysrc: Path, timeout=900):
    """Build the engine library of `tree` and install it into `pysrc`. -> (ok, seconds, compiler errors)"""
    t0 = time.time()
    try:
        proc = subprocess.run(BUILD_CMD, cwd=tree, env={**os.environ, **BUILD_ENV, "CARGO_TARGET_DIR": str(target)},
                              capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, time.time() - t0, f"the build did not finish in {timeout} s"
    if proc.returncode != 0:
        blocks = [b for b in proc.stderr.split("\n\n") if b.lstrip().startswith("error")]
        text = "\n\n".join(blocks) if blocks else proc.stderr[-3000:]
        text = "\n".join(line for line in text.splitlines() if "ld: warning" not in line)
        n = sum(1 for b in blocks if not b.lstrip().startswith("error: could not compile"))
        if len(text) > 3500:
            text = text[:3500] + f"\n... (cut; {n} errors in all)"
        return False, time.time() - t0, text.replace(str(tree) + "/", "").replace(SRC + "/", "src/")
    shutil.copy(target / "release/libaisim_core.dylib", pysrc / "aisim/_runtime.abi3.so")
    return True, time.time() - t0, ""


def scan(ws_src: Path):
    """Compare the agent's src/ with the clean tree. -> (changed, deleted, ignored): relative paths. `changed` and
    `deleted` are the applied edits (under engine/, not protected); `ignored` are edits that never reach the build."""
    changed, deleted, ignored = [], [], []
    seen = set()
    for path in sorted(ws_src.rglob("*")):
        rel = path.relative_to(ws_src).as_posix()
        if path.is_symlink():
            seen.add(rel)
            if not (BASE_SRC / rel).is_symlink():
                ignored.append(rel + " (a link)")
            continue
        if not path.is_file():
            continue
        seen.add(rel)
        base = BASE_SRC / rel
        same = base.is_file() and base.read_bytes() == path.read_bytes()
        if same:
            continue
        if rel.startswith(EDITABLE + "/") and rel not in PROTECTED and rel.endswith(".rs"):
            changed.append(rel)
        else:
            ignored.append(rel)
    for path in sorted(BASE_SRC.rglob("*")):
        rel = path.relative_to(BASE_SRC).as_posix()
        if path.is_file() and not path.is_symlink() and rel not in seen:
            (deleted if rel.startswith(EDITABLE + "/") and rel not in PROTECTED else ignored).append(rel)
    return changed, deleted, ignored


def added_lines(old: str, new: str):
    have = collections.Counter(line.strip() for line in old.splitlines())
    out = []
    for i, line in enumerate(new.splitlines(), 1):
        key = line.strip()
        if have[key] > 0:
            have[key] -= 1
        elif key and not key.startswith("//"):
            out.append((i, line))
    return out


def static_check(src: Path, changed):
    """Rules on the code a submission adds. -> list of problems"""
    problems = []
    for rel in changed:
        old = (BASE_SRC / rel).read_text() if (BASE_SRC / rel).exists() else ""
        for i, line in added_lines(old, (src / rel).read_text(errors="replace")):
            for pattern, what in FORBIDDEN:
                if re.search(pattern, line):
                    problems.append(f"src/{rel}:{i}: new code uses {what}: {line.strip()[:100]}")
    return problems[:12]


def apply(tree: Path, src: Path, changed, deleted):
    """Make `tree` the clean source plus the applied edits from `src`. Every file whose content changes is written
    anew, so its modification time moves forward: cargo decides what to rebuild from modification times, and a file
    restored with its old time would leave the previous build in place."""
    dst = tree / SRC
    want = {}
    for path in BASE_SRC.rglob("*"):
        if path.is_file() and not path.is_symlink():
            want[path.relative_to(BASE_SRC).as_posix()] = path
    for rel in changed:
        want[rel] = src / rel
    for rel in deleted:
        want.pop(rel, None)
    for path in list(dst.rglob("*")):
        if path.is_file() and not path.is_symlink() and path.relative_to(dst).as_posix() not in want:
            path.unlink()
    for rel, source in want.items():
        target = dst / rel
        data = source.read_bytes()
        if not target.is_file() or target.read_bytes() != data:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def snapshot(sub: Path, src: Path, tree: Path, changed, deleted):
    """Keep a submission: its edited files, the list of deleted ones, and the diff against the clean tree."""
    for rel in changed:
        (sub / "files" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / rel, sub / "files" / rel)
    (sub / "deleted.txt").write_text("".join(rel + "\n" for rel in deleted))
    diff = subprocess.run(["diff", "-ruN", EDITABLE, str((tree / SRC / EDITABLE).resolve())], cwd=BASE_SRC, capture_output=True, text=True).stdout
    diff = diff.replace(str((tree / SRC).resolve()) + "/", "")
    (sub / "engine.diff").write_text(diff)
    plus = sum(1 for line in diff.splitlines() if line.startswith("+") and not line.startswith("+++"))
    minus = sum(1 for line in diff.splitlines() if line.startswith("-") and not line.startswith("---"))
    return {"files_touched": len(changed) + len(deleted), "lines_added": plus, "lines_removed": minus,
            "files": changed + [d + " (deleted)" for d in deleted]}


def replay(cfg: dict, trace: str, pysrc: Path, out: Path, sandbox=True):
    """One replay of `trace` on the engine library in `pysrc`, with scripts/run_replay.py as it is.
    -> (summary or None, error text). Leaves requests.jsonl and pricer.csv in `out` for audit()."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "pricer.csv").unlink(missing_ok=True)
    cmd = [str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", trace, "--blocks", str(cfg["blocks"]),
           "--speedup", str(cfg["speedup"]), "--timing-model", cfg["timing_model"], "--out", str(out), "--keep-requests", "--policy", "native"]
    if sandbox:
        cmd = ["/usr/bin/sandbox-exec", "-p", SANDBOX] + cmd
    env = {**os.environ, "PYTHONPATH": str(pysrc), "KVSIM_PRICER_AUDIT": str(out / "pricer.csv")}
    for key in ("KVSIM_POLICY", "KVSIM_SCHED"):
        env.pop(key, None)
    limit = cfg.get("replay_timeout_s", 300)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=limit, env=env, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return None, f"the replay did not finish in {limit} s: the engine hangs or is far too slow"
    if proc.returncode != 0 or not (out / "summary.json").exists():
        return None, (proc.stderr or proc.stdout)[-1500:]
    return json.loads((out / "summary.json").read_text()), ""


def audit(trace: str, out: Path):
    """Checks on one replay that do not trust the engine: -> (problems, facts).
      requests   every request the server accepts appears once, completed, with the trace's prompt and output lengths
      pricing    every pass the replay loop started lasted exactly what the timing model priced just before it, and
                 nothing was priced without a pass
      limits     no priced pass has more than 32 sequences or more than 8,192 new tokens
      work       the priced decode steps cover every generated token, the priced prefill covers every prompt token
                 not reported as reused, and no request reports reusing a prefix no earlier request computed
    """
    problems = []
    rows = collections.defaultdict(list)  # session -> trace rows in order
    want = collections.Counter()
    for line in open(trace):
        r = json.loads(line)
        if r["input_length"] + r["output_length"] > 32768:  # dropped by run_replay.py, as vLLM rejects it
            continue
        rows[r["session_id"]].append(r)
        want[(r["session_id"], r["input_length"], r["output_length"])] += 1
    reqs = [json.loads(line) for line in open(out / "requests.jsonl")]
    got = collections.Counter((r.get("session_id"), r["input_length"], r["output_length"]) for r in reqs)
    if got != want:
        problems.append(f"requests do not match the trace: {sum((want - got).values())} missing or altered, {sum((got - want).values())} unexpected")
    bad = [r for r in reqs if r.get("terminal_status") != "completed" or r.get("requested_output_length") != r["output_length"] or r.get("ttft_ms") is None]
    if bad:
        problems.append(f"{len(bad)} requests did not complete with their full output")
    # pricing calls and passes
    passes = unpriced = unused = mismatch = zero = 0
    over_seq = over_tok = other = 0
    decode_steps = prefill_tokens = 0
    priced_ms = 0.0
    pending = None
    if not (out / "pricer.csv").exists():
        return ["no audit log: the replay did not run on this run's engine build"], {}
    for line in open(out / "pricer.csv"):
        f = line.rstrip("\n").split(",")
        if f[0] == "I":
            if pending is not None:
                unused += 1
            pb, pn, db, ms = int(f[1]), int(f[2]), int(f[4]), float(f[6])
            pending = ms
            priced_ms += ms
            decode_steps += db
            prefill_tokens += pn
            over_seq += db > MAX_SEQS or pb + db > MAX_SEQS
            over_tok += pn + db > PASS_TOKENS
        elif f[0] == "E":
            passes += 1
            dur = float(f[2]) - float(f[1])
            if pending is None:
                unpriced += dur != 0
                zero += dur == 0
            else:
                mismatch += abs(dur - pending) > 1e-4
            pending = None
        else:
            other += 1
    if unpriced or mismatch or unused or other:
        problems.append(f"pass durations do not come from the timing model: {mismatch} passes last something else than priced, "
                        f"{unpriced} passes take time without being priced, {unused} pricing calls belong to no pass, {other} passes priced another way")
    if over_seq or over_tok:
        problems.append(f"server limits exceeded: {over_seq} passes with more than {MAX_SEQS} sequences, {over_tok} with more than {PASS_TOKENS:,} tokens")
    out_tokens = sum(r["output_length"] for r in reqs)
    in_tokens = sum(r["input_length"] for r in reqs)
    reused = sum(min(r.get("reused_input_tokens") or 0, r["input_length"]) for r in reqs)
    if decode_steps < out_tokens - len(reqs):
        problems.append(f"{out_tokens - len(reqs) - decode_steps:,} generated tokens were never priced")
    if prefill_tokens < in_tokens - reused:
        problems.append(f"{in_tokens - reused - prefill_tokens:,} prompt tokens were neither reused nor priced")
    # reuse cannot exceed the prefix some request admitted earlier has computed
    turn = collections.Counter()
    seen, impossible = set(), 0
    order = sorted(reqs, key=lambda r: (r.get("first_admit_ms") if r.get("first_admit_ms") is not None else 1e18, r["arrival_time_ms"]))
    index = {}
    for r in sorted(reqs, key=lambda r: (r["arrival_time_ms"], r.get("turn_index", 0))):
        s = r.get("session_id")
        if turn[s] < len(rows.get(s, [])):
            index[r["uuid"]] = rows[s][turn[s]]
        turn[s] += 1
    groups = collections.defaultdict(list)  # requests admitted in the same pass may reuse each other's blocks
    for r in order:
        row = index.get(r["uuid"])
        if row is not None and row["input_length"] == r["input_length"]:
            groups[r.get("first_admit_ms")].append((r, row.get("hash_ids") or []))
    for at in sorted(groups, key=lambda t: 1e18 if t is None else t):
        group = groups[at]
        for i, (r, ids) in enumerate(group):
            peers = set().union(*[other for j, (_, other) in enumerate(group) if j != i]) if len(group) > 1 else set()
            lead = 0
            for h in ids:
                if h not in seen and h not in peers:
                    break
                lead += 1
            if (r.get("first_admission_reused_input_tokens") or 0) > min(lead * BLOCK, r["input_length"]):
                impossible += 1
        for _, ids in group:
            seen.update(ids)
    if impossible:
        problems.append(f"{impossible} requests report reusing a prefix that no earlier request had computed")
    facts = {"passes": passes, "priced_ms": round(priced_ms, 1), "decode_steps": decode_steps, "prefill_tokens": prefill_tokens,
             "zero_time_passes": zero, "reused_tokens": reused}
    return problems, facts


def clean_replay(out: Path):
    for name in ("requests.jsonl", "execution-events.jsonl", "prediction.json", "pricer.csv"):
        (out / name).unlink(missing_ok=True)

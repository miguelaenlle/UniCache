"""Run the policy agent with one converted window as its tune set and another as the deploy window.

The agent runner is used unchanged: this wrapper swaps its 50/50 trace split for two windows
written by convert_window.py, and adds three optional things. The runner's "tune" split is the
window the agent tunes on, and its "eval" split is the later window the chosen policy is deployed on
(scored once, never shown to the agent).

Usage:
  python scripts/online_serving/run_window_agent.py <label> <tune window dir> <deploy window dir> \\
      [--time-limit-min T [--tolerance-min G]] [--experience <run dir>[,<run dir>...]] \\
      [--also-tune-on <window dir>[,<window dir>...]] [--replay-cache <dir>] [any ./policy-agent run flags ...]

Time limit. The clock starts when the agent starts (after the baseline and parity replays). At T
minutes the run stops accepting submissions and the agent is stopped. A submission already being
replayed then still counts if its replay finishes within G more minutes; otherwise that replay is
killed and the submission is discarded. time_limit.json in the run folder records the clock.

Experience (the experiential loop). The earlier runs listed, oldest first, are summarised into an
experience/ folder in the agent's workspace: experience.json (every earlier submission: its idea,
tune score, hit ratio, status, and which one was deployed), previous_policy.py (the policy the last
run deployed) and notes.md (what the last agent wrote). Only tune-side information from past windows
goes in: no deploy scores, no OPT. The agent decides what is deployed next by writing
experience_out/decision.json with {"deploy_submission": N, "reason": "..."}; N must be one of its
own completed submissions (to keep the deployed policy it resubmits previous_policy.py). Without a
valid decision the best tune submission is deployed, as in a normal run.

Several tune windows (--also-tune-on). Every tune replay then covers the tune window and the earlier
windows listed, each from a cold cache, in parallel. The score the agent sees, and the one used to
pick its best submission, weighs windows equally: the average over windows of mean TTFT relative to
LRU on that window, shown in seconds by scaling with LRU's average mean TTFT. The feedback JSON
lists every window. Hit ratio and token counts are pooled over the windows.

Replay cache. Built-in baseline replays and the unchanged starting policy's replays are identical
for every run on the same window, so their scores are reused from <dir> when present.

Results go to result/policy-agent/<date>/<time>-<label>/ as for any agent run.
"""
import hashlib, json, os, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from policy_agent import runner  # noqa: E402

label, tune, deploy, rest = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), sys.argv[4:]


def pop(flag, default=None, cast=float):
    if flag in rest:
        i = rest.index(flag)
        value = cast(rest[i + 1])
        del rest[i:i + 2]
        return value
    return default


limit = pop("--time-limit-min")
tolerance = pop("--tolerance-min", 0.1 * limit if limit else None)
experience = [Path(x).resolve() for x in (pop("--experience", "", str) or "").split(",") if x]
also = [Path(x).resolve() for x in (pop("--also-tune-on", "", str) or "").split(",") if x]
cache_dir = pop("--replay-cache", None, lambda x: Path(x).resolve())
EXTRA = {f"tune_{w.name}": w for w in also}          # extra tune splits, e.g. tune_w1
held = {}


def expected(window):
    """request id -> (prompt tokens, response tokens), as the runner's correctness check needs."""
    out = {}
    with open(window / "sessions.jsonl") as f:
        for line in f:
            for sid, d in json.loads(line).items():
                for t in range(1, d["num_turns"] + 1):
                    out[f"id_{sid}_turn_{t}"] = (len(d[f"turn_{t}"]["input_ids"]), len(d[f"turn_{t}"]["response_ids"]))
    return out


def prepare(args):
    configs = {"tune": tune / "tasks_config.yaml", "eval": deploy / "tasks_config.yaml",
               **{k: w / "tasks_config.yaml" for k, w in EXTRA.items()}}
    exp = {"tune": expected(tune), "eval": expected(deploy), **{k: expected(w) for k, w in EXTRA.items()}}
    manifest = {"trace": label, "tune_window": json.loads((tune / "manifest.json").read_text()),
                "deploy_window": json.loads((deploy / "manifest.json").read_text()),
                "source_session_limit": len(exp["tune"]) + len(exp["eval"]),
                "split": "tune = one time window of the trace; eval = a later window; cold caches",
                "time_limit_min": limit, "tolerance_min": tolerance, "experience_from": [str(x) for x in experience],
                "tune_windows": [w.name for w in also] + [tune.name],
                "configs": {s: {"path": str(p), "sha256": runner.digest(p)} for s, p in configs.items()}}
    return configs, exp, manifest


def write_experience(sandbox):
    """Summarise earlier runs into the agent's workspace. Tune-side, past windows only."""
    folder = sandbox / "experience"
    folder.mkdir(exist_ok=True)
    (sandbox / "experience_out").mkdir(exist_ok=True)
    entries = []
    for run in experience:
        meta = json.loads((run / "run.json").read_text())
        lru = json.loads((run / "baseline-results.json").read_text())["LRU"]["tune"]
        rows = [json.loads(x) for x in (run / "submissions.jsonl").read_text().splitlines()]
        decision = run / "sandbox/experience_out/decision.json"
        entries.append({
            "window": Path(meta["trace"]["configs"]["tune"]["path"]).parent.name,
            "lru_tune_ttft_mean_s": lru["ttft_mean_s"], "lru_tune_hit_ratio": lru["token_weighted_hit_ratio"],
            "deployed_submission": json.loads((run / "selection.json").read_text())["submission"],
            "deploy_decision": json.loads(decision.read_text()) if decision.is_file() else "best tune submission (no decision file)",
            "submissions": [{"submission": r["submission"], "status": r["status"], "idea": r["rationale"][:700],
                             **({"tune_ttft_mean_s": r["tune"]["ttft_mean_s"], "tune_ttft_p90_s": r["tune"].get("ttft_p90_s"),
                                 "tune_hit_ratio": r["tune"]["token_weighted_hit_ratio"],
                                 **({"tune_windows": r["tune"]["windows"]} if "windows" in r["tune"] else {})}
                                if "tune" in r else {})}
                            for r in rows]})
    _write(folder / "experience.json", entries)
    last = experience[-1]
    shutil.copyfile(last / "policy.py", folder / "previous_policy.py")
    notes = last / "sandbox/experience_out/notes.md"
    (folder / "notes.md").write_text(notes.read_text() if notes.is_file() else
                                     "No notes yet: the earlier agent tuned from scratch. See experience.json for what it tried.\n")


_write = runner.write


def write(path, data):
    path = Path(path)
    if path.name == "run_context.json":
        # The agent's run_context.json describes the split; say what it is here.
        data = dict(data, split="one time window of a production trace; the chosen policy is deployed on a later, unseen window; cold caches")
        if limit:
            data["time_limit_min"] = limit
        if also:
            data["tune_windows"] = [w.name for w in also] + [tune.name]
            data["tune_score"] = ("average over the tune windows of mean TTFT relative to LRU on that window, "
                                  "scaled to seconds by LRU's average; feedback JSON lists every window")
        if experience:
            data["experience"] = "experience/ holds earlier windows' submissions, the deployed policy and notes"
            write_experience(path.parent)
    # Every reply the agent reads (submission feedback, local test output) carries the clock.
    if limit and path.parent.name == "feedback" and isinstance(data, dict) and "output" in data and "t0" in held:
        left = limit - (time.time() - held["t0"]) / 60
        data = dict(data, output=data["output"] + (f"\nTime left: {left:.0f} of {limit:g} minutes." if left > 0
                                                   else "\nTime limit reached. The run is closed."))
    _write(path, data)


class Evaluator(runner.Evaluator):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        held["ev"] = self

    def replay_one(self, policy, split, folder, candidate=None, use_map=None):
        # Reuse scores that are the same for every run on this window: built-in baselines and the
        # unchanged starting policy (submission 0). Agent submissions are always replayed.
        key = None
        if cache_dir and use_map is None and (candidate is None or "submission-0000" in str(folder)):
            a = self.args
            parts = [policy, Path(candidate).read_text() if candidate else "", Path(self.configs[split]).read_text(),
                     json.dumps([a.gpu_blocks, a.block_size, a.max_num_seqs, a.timing, a.aic_system, a.serving_model,
                                 a.policy_interface, a.timing_calibration])]
            key = cache_dir / (hashlib.sha256("\x00".join(parts).encode()).hexdigest() + ".json")
            if key.is_file():
                hit = json.loads(key.read_text())
                print(f"Replay {policy}/{split}: reused from {hit['parent']}", flush=True)
                return hit["score"], Path(hit["parent"])
        score, parent = super().replay(policy, split, folder, candidate, use_map)
        if key:
            cache_dir.mkdir(parents=True, exist_ok=True)
            _write(key, {"score": score, "parent": str(parent)})
        return score, parent

    def replay(self, policy, split, folder, candidate=None, use_map=None):
        if split != "tune" or not EXTRA:
            return self.replay_one(policy, split, folder, candidate, use_map)
        # All tune windows in parallel, each from a cold cache.
        splits = list(EXTRA) + ["tune"]
        folders = {sp: (folder if sp == "tune" else folder.with_name(f"{folder.name}-{sp}")) for sp in splits}
        with ThreadPoolExecutor(len(splits)) as pool:
            futures = {sp: pool.submit(self.replay_one, policy, sp, folders[sp], candidate, use_map) for sp in splits}
            results = {sp: f.result() for sp, f in futures.items()}       # raises if any window failed
        per = {("tune" if sp == "tune" else sp[len("tune_"):]): results[sp][0] for sp in splits}
        per[tune.name] = per.pop("tune")
        if candidate is None and policy == self.args.start_policy:
            self.lru_ref = {w: sc["ttft_mean_s"] for w, sc in per.items()}   # baseline runs before any submission
        ref = getattr(self, "lru_ref", None) or {w: sc["ttft_mean_s"] for w, sc in per.items()}
        rel = sum(sc["ttft_mean_s"] / ref[w] for w, sc in per.items()) / len(per)
        scale = sum(ref.values()) / len(ref)
        hit, prompt = sum(sc["hit_tokens"] for sc in per.values()), sum(sc["prompt_tokens"] for sc in per.values())
        score = {"token_weighted_hit_ratio": hit / prompt, "hit_tokens": hit, "prompt_tokens": prompt,
                 "requests": sum(sc["requests"] for sc in per.values()),
                 "ttft_mean_s": rel * scale, "ttft_relative_to_lru": rel}
        for k in ("ttft_p90_s", "itl_mean_s", "itl_p90_s", "e2e_mean_s", "e2e_p90_s"):
            if all(k in sc for sc in per.values()):
                score[k] = sum(sc[k] for sc in per.values()) / len(per)
        score["windows"] = {w: {"ttft_mean_s": sc["ttft_mean_s"], "ttft_p90_s": sc.get("ttft_p90_s"),
                                "hit_ratio": sc["token_weighted_hit_ratio"], "lru_ttft_mean_s": ref[w],
                                "ttft_relative_to_lru": sc["ttft_mean_s"] / ref[w]} for w, sc in per.items()}
        return score, results["tune"][1]

    def selected(self):
        best = super().selected()
        f = self.out / "sandbox/experience_out/decision.json"
        if experience and f.is_file():
            try:
                n = int(json.loads(f.read_text())["deploy_submission"])
                return next(r for r in self.rows if r["submission"] == n and r["status"] == "ok")
            except (ValueError, KeyError, TypeError, StopIteration):
                pass                          # no valid decision: the best tune submission, as usual
        return best


def watch():
    ev = held["ev"]
    _write(ev.out / "time_limit.json", {"agent_started_unix": held["t0"], "time_limit_min": limit, "tolerance_min": tolerance})
    time.sleep(max(0, held["t0"] + limit * 60 - time.time()))
    if not (ev.out / "stop.json").exists():
        _write(ev.out / "stop.json", {"reason": f"time limit ({limit:g} min)"})
    ev.closed = True                       # no new submissions; the runner then stops the agent
    print(f"Time limit reached ({limit:g} min); waiting up to {tolerance:g} min for a replay in flight", flush=True)
    time.sleep(max(0, held["t0"] + (limit + tolerance) * 60 - time.time()))
    # A tune replay still running past the tolerance is discarded (its submission fails).
    subprocess.run(["pkill", "-f", f"{ev.out}/internal/submission-[0-9]*/tune"], check=False)


_claude_command = runner.claude_command


def claude_command(sandbox, coding_model):
    held["t0"] = time.time()
    if limit:
        threading.Thread(target=watch, daemon=True).start()
    cmd, env = _claude_command(sandbox, coding_model)
    if os.environ.get("ONLINE_SERVING_FAKE_AGENT"):
        # Harness test only: an "agent" that ignores the limit and resubmits the starting policy
        # forever, to exercise the forced stop (rejection after the limit, kill after the tolerance).
        cmd = ["/bin/bash", "-c", "echo fake agent started; while true; do python submit.py --rationale-file rationale.md; sleep 1; done"]
    return cmd, env


runner.TRACE_CONFIGS[label] = None
runner.prepare = prepare
runner.write = write
runner.Evaluator = Evaluator
runner.claude_command = claude_command

if limit:
    old = "You get {budget} attempts;"
    assert old in runner.PROMPT
    runner.PROMPT = runner.PROMPT.replace(old, (
        f"You have a hard time limit of {limit:g} minutes of wall-clock time from the start of this session "
        f"(and at most {{budget}} attempts). A replay takes several minutes, so plan how many attempts fit. "
        f"A submission must be sent before the limit; one still being evaluated at the limit counts only if it "
        f"finishes within {tolerance:g} more minutes. Every reply from submit.py shows the time left. Be thorough: use "
        f"the time and attempts you have. Try structurally different ideas as well as tuning, and keep going while "
        f"another replay still fits in the time left; flat recent results are not a reason to stop. After the limit "
        f"the run is closed;"))
if also:
    names = ", ".join(w.name for w in also) + f" and {tune.name}"
    runner.PROMPT += (
        f"Tune windows: every submission is replayed on {len(also) + 1} windows of this service ({names}; the last is "
        "the most recent), each from a cold cache. The score is the average over those windows of mean TTFT relative "
        "to LRU on the same window, so each window counts equally; 'Tune mean TTFT' shows it in seconds, and the "
        "feedback JSON lists every window under tune.windows. Your best submission by this score is kept.\n")
if experience:
    runner.PROMPT += (
        "Experience from earlier windows: this service is re-tuned every window, and experience/ holds what the agents "
        "before you left. experience.json lists every earlier submission with its idea and tune score, "
        "previous_policy.py is the policy deployed now, and notes.md is their advice. Read them first. You may start "
        "from previous_policy.py or ignore it: the workload changes from window to window, and a policy that wins on "
        "one window can lose on the next, so judge whether a change is a real improvement or a fit to this window.\n"
        "You decide what is deployed next. Before you finish, write experience_out/decision.json as "
        '{{"deploy_submission": <number of one of your completed submissions>, "reason": "<why>"}}. '
        "To keep the deployed policy, submit previous_policy.py unchanged and name that submission. Without a valid "
        "decision file your best tune submission is deployed.\n"
        "Also write experience_out/notes.md (at most 60 lines) for the next window's agent: what helped, what hurt, "
        "what you would try next.\n")

sys.argv = ["policy-agent", "run", "--trace", label, *rest]
runner.main()

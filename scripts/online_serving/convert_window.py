"""Convert one time window of a hash-id trace into UniCache simulator inputs.

Input rows (JSONL): timestamp (ms), input_length, output_length, hash_ids (prefix-chained block
ids), and optionally chat_id / parent_chat_id. Output, under <out>:

  sessions.jsonl     one single-turn session per request, in the simulator's session format
  tasks_config.yaml  one task whose frozen_arrivals are the recorded arrival times (s, from 0)
  manifest.json      counts, token totals, what was dropped, and the conversion rules

How a request becomes tokens. The simulator tokenizes `input_text`, so prompts are built from a
vocabulary of single-token words that round-trips through the model's tokenizer.
  * Block k of the prompt gets block_size tokens drawn deterministically from its block id, so
    two requests share tokens exactly where they share block ids.
  * Follow-up turns: when a request's first child (parent_chat_id) is in the window and extends
    its prompt, the request's last partial block and its response take the child's tokens at the
    same positions. The child's prompt therefore continues the parent's prompt plus answer, and
    the answer's KV blocks are reusable, as on a real server.
  * Otherwise the tail and the response are tokens unique to the request.
Requests whose input plus output exceed --max-len are dropped (counted in the manifest).

Usage: python convert_window.py <trace.jsonl> <block_size> <t0_s> <t1_s> <out dir> <session prefix>
           [--model models/Llama-3.2-3B-Instruct] [--max-len 131072] [--verify 300]
"""
import argparse, json, random, re
from pathlib import Path
import numpy as np
import yaml
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("trace"); p.add_argument("block_size", type=int)
p.add_argument("t0", type=float); p.add_argument("t1", type=float)
p.add_argument("out"); p.add_argument("prefix")
p.add_argument("--model", default="models/Llama-3.2-3B-Instruct")
p.add_argument("--max-len", type=int, default=131072)
p.add_argument("--verify", type=int, default=300, help="requests whose text is re-tokenized and compared")
a = p.parse_args()
bs, out = a.block_size, Path(a.out)
out.mkdir(parents=True, exist_ok=True)

tok = AutoTokenizer.from_pretrained(a.model)
BOS = tok.bos_token_id
safe = np.array(sorted(i for s, i in tok.get_vocab().items() if re.fullmatch(r"Ġ[a-z]{3,10}", s)), dtype=np.int64)
word = {int(i): tok.decode([int(i)]) for i in safe}


def mix(x):
    """splitmix64 on a uint64 array."""
    x = (x + np.uint64(0x9E3779B97F4A7C15))
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


OFFS = np.arange(bs, dtype=np.uint64)


def block_tokens(ids):
    """Token ids for a list of block ids: len(ids) * bs tokens."""
    if not len(ids):
        return np.empty(0, dtype=np.int64)
    with np.errstate(over="ignore"):
        keys = mix(np.asarray(ids, dtype=np.uint64)[:, None] * np.uint64(1 << 12) + OFFS[None, :])
    return safe[(keys % np.uint64(len(safe))).astype(np.int64)].ravel()


def unique_tokens(uid, start, n):
    """n tokens private to request uid, for positions start..start+n."""
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    with np.errstate(over="ignore"):
        keys = mix(mix(np.full(n, uid, dtype=np.uint64) + np.uint64(0xABCDEF0123456789)) + np.arange(start, start + n, dtype=np.uint64))
    return safe[(keys % np.uint64(len(safe))).astype(np.int64)]


rows, dropped_len = [], 0
with open(a.trace) as f:
    for line in f:
        r = json.loads(line)
        t = r["timestamp"] / 1000.0
        if not (a.t0 <= t < a.t1):
            continue
        if r["input_length"] < 2 or r["input_length"] + max(r["output_length"], 1) > a.max_len:
            dropped_len += 1
            continue
        rows.append(r)
rows.sort(key=lambda r: r["timestamp"])

first_child = {}
by_chat = {r["chat_id"]: i for i, r in enumerate(rows) if r.get("chat_id", -1) not in (-1, None)}
for i, r in enumerate(rows):
    par = by_chat.get(r.get("parent_chat_id", -1))
    if par is not None and par != i and par not in first_child:
        first_child[par] = i

arrivals, linked, stats = {}, 0, dict(prompt_tokens=0, output_tokens=0)
check = set(random.Random(0).sample(range(len(rows)), min(a.verify, len(rows))))
with open(out / "sessions.jsonl", "w") as f:
    for i, r in enumerate(rows):
        L, O, ids = r["input_length"], max(r["output_length"], 1), r["hash_ids"]
        full = min(L // bs, len(ids))                       # whole prompt blocks we have ids for
        F = full * bs
        stream = block_tokens(ids[:full])
        need = L + O - F                                    # partial block + response
        tail = None
        c = first_child.get(i)
        if c is not None:
            cids = rows[c]["hash_ids"]
            if cids[:full] == ids[:full] and len(cids) > full:
                more = block_tokens(cids[full: full + (need + bs - 1) // bs])[:need]
                tail = np.concatenate([more, unique_tokens(i, F + len(more), need - len(more))])
                linked += 1
        if tail is None:
            own = block_tokens(ids[full: full + 1])[: max(0, L - F)] if len(ids) > full else np.empty(0, dtype=np.int64)
            tail = np.concatenate([own, unique_tokens(i, F + len(own), need - len(own))])
        seq = np.concatenate([stream, tail])
        prompt, resp = seq[:L].tolist(), seq[L:L + O].tolist()
        # The engine prepends BOS and the text carries a literal BOS, as in the repo's own session
        # files, so the first two prompt tokens are BOS and the prompt is exactly L tokens.
        prompt[:2] = [BOS] * min(2, L)
        text = tok.bos_token + "".join(word[t] for t in prompt[2:])
        if i in check:
            back = tok.encode(text, add_special_tokens=True)
            if back != prompt:
                raise SystemExit(f"round-trip failed for request {i}")
        sid = f"{a.prefix}-{i:07d}"
        f.write(json.dumps({sid: {"id": sid, "num_turns": 1, "turn_1": {
            "input_text": text, "input_ids": prompt,
            "response_text": "".join(word[t] for t in resp), "response_ids": resp}}}) + "\n")
        arrivals[sid] = r["timestamp"] / 1000.0 - a.t0
        stats["prompt_tokens"] += L; stats["output_tokens"] += O

task = dict(name=a.prefix, task_id=0, data_path=str((out / "sessions.jsonl").resolve()), lambda_rate=1, mu=0, sigma=0,
            max_trace_duration=-1, seed=42, max_record=len(rows), frozen_arrivals=arrivals)
(out / "tasks_config.yaml").write_text(yaml.safe_dump({"tasks": [task]}, sort_keys=False))
manifest = dict(source=Path(a.trace).name, window_s=[a.t0, a.t1], block_size_tokens=bs, requests=len(rows),
                dropped_over_max_len=dropped_len, max_len=a.max_len, with_child_linked=linked,
                verified_round_trip=len(check), vocabulary_words=len(safe), **stats)
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest))

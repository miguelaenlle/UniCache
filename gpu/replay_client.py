#!/usr/bin/env python3
"""Replay a Mooncake-format trace against a real vLLM server, in real time.

The same trace file the simulator reads. Each row's `hash_ids` name the prompt's
16-token blocks by prefix, so the prompt is rebuilt by expanding every id into
16 fixed pseudo-random tokens: two prompts share a block exactly when they
share its id, which gives the server the same prefix structure the simulator
sees. Output length is forced to the trace's value.

Timing follows the simulator's rules: a session's first turn is sent at its
`timestamp`, each later turn `delay` after the previous turn completes, and
`--speedup` divides both.

Writes one JSON line per request with the simulator's field names
(arrival_time_ms, ttft_ms, itl_ms, e2e_latency_ms, input_length,
output_length, reused_input_tokens, session_id, turn_index).
"""
import argparse
import asyncio
import json
import random
import time

import aiohttp

BLOCK = 16
VOCAB_LO, VOCAB_HI = 1000, 150000


def block_tokens(hash_id: int, n: int = BLOCK) -> list[int]:
    rng = random.Random(hash_id * 2654435761 + 12345)
    return [rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(n)]


def prompt_tokens(row) -> list[int]:
    n = row["input_length"]
    out = []
    for hash_id in row["hash_ids"]:
        out.extend(block_tokens(hash_id, min(BLOCK, n - len(out))))
        if len(out) >= n:
            break
    return out


async def send(session, url, model, row, turn, t_zero, out):
    prompt = prompt_tokens(row)
    max_tokens = int(row["output_length"])
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "min_tokens": max_tokens,
            "ignore_eos": True, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time()
    first = last = None
    chunks, cached, status = 0, None, "completed"
    try:
        # vLLM names the request "cmpl-<request_id>-..."; gpu/kv_hook.py reads the session back
        # from it. (The X-Request-Id header is ignored unless the server enables it.)
        body["request_id"] = f"{row.get('session_id') or 'none'}~{turn}~{random.getrandbits(32):08x}"
        async with session.post(url, json=body) as resp:
            resp.raise_for_status()
            async for raw in resp.content:
                line = raw.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                chunk = json.loads(line[5:])
                usage = chunk.get("usage")
                if usage:
                    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if chunk.get("choices") and chunk["choices"][0].get("text"):
                    last = time.time()
                    first = first or last
                    chunks += 1
    except Exception as exc:
        status = f"error: {exc!r}"[:200]
    end = time.time()
    out.write(json.dumps({
        "session_id": row.get("session_id"), "turn_index": turn,
        "arrival_time_ms": (t0 - t_zero) * 1e3,
        "ttft_ms": (first - t0) * 1e3 if first else None,
        "itl_ms": (last - first) / (chunks - 1) * 1e3 if chunks > 1 else None,
        "e2e_latency_ms": (end - t0) * 1e3,
        "input_length": len(prompt), "output_length": max_tokens, "chunks": chunks,
        "reused_input_tokens": cached, "first_admission_reused_input_tokens": cached,
        "terminal_status": status,
    }) + "\n")
    return end


async def run_session(session, url, model, rows, t_zero, speedup, out, deadline):
    start = t_zero + rows[0]["timestamp"] / 1000.0 / speedup
    await asyncio.sleep(max(0.0, start - time.time()))
    for turn, row in enumerate(rows):
        if turn:
            await asyncio.sleep(row.get("delay", 0.0) / 1000.0 / speedup)
        if time.time() > deadline:
            return
        await send(session, url, model, row, turn, t_zero, out)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--window-s", type=float, default=0.0, help="only sessions that start in the first N trace seconds")
    ap.add_argument("--max-s", type=float, default=600.0, help="stop sending new turns after this much wall time")
    args = ap.parse_args()

    sessions, order = {}, []
    for i, line in enumerate(open(args.trace)):
        row = json.loads(line)
        sid = row.get("session_id") or f"request_{i}"
        if sid not in sessions:
            sessions[sid] = []
            order.append(sid)
        sessions[sid].append(row)
    if args.window_s > 0:
        order = [s for s in order if sessions[s][0]["timestamp"] / 1000.0 <= args.window_s]
    print(f"[replay] {len(order)} sessions, {sum(len(sessions[s]) for s in order)} requests, speedup {args.speedup}", flush=True)

    timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        with open(args.out, "w", buffering=1) as out:
            t_zero = time.time() + 1.0
            deadline = t_zero + args.max_s
            out_meta = {"meta": True, "t_zero_wall": t_zero, "speedup": args.speedup, "sessions": len(order)}
            open(args.out + ".meta.json", "w").write(json.dumps(out_meta))
            await asyncio.gather(*[run_session(session, args.url, args.model, sessions[s], t_zero, args.speedup, out, deadline)
                                   for s in order])
    print(f"[replay] done in {time.time() - t_zero:.0f} s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

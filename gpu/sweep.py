#!/usr/bin/env python3
"""Synthetic sweep for fitting the simulator's timing to a real vLLM server.

Runs short controlled cases against a local server and writes one line per case
to --out with its wall-clock window. The server's step log (gpu/steplog.py)
holds the per-pass timings; passes are matched to cases by time afterwards.

Case kinds
  prefill  b concurrent prompts of L tokens, a share c of each already cached,
           1 output token: passes that are (almost) pure prefill
  decode   b concurrent streams at context L generating T tokens: pure decode
           passes at a known batch size and context
  mixed    b decode streams running while prefills of Lp tokens arrive
  evict    sequential unique prompts into a full cache: every prefill evicts

Cases run in rounds (every case once, then again) until --budget-s is spent, so
a job that runs out of time still covers the whole grid at least once.
"""
import argparse
import asyncio
import json
import random
import time

import aiohttp

BLOCK = 16
VOCAB_LO, VOCAB_HI = 1000, 150000  # plain tokens of the Qwen3 vocabulary


class Client:
    def __init__(self, session, url, model, rng):
        self.session, self.url, self.model, self.rng = session, url, model, rng

    def tokens(self, n):
        return [self.rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(n)]

    async def request(self, prompt, max_tokens):
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "min_tokens": max_tokens,
                "ignore_eos": True, "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
        t0 = time.time()
        first = last = None
        chunks, cached = 0, None
        async with self.session.post(self.url, json=body) as resp:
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
        return {"t0": t0, "ttft_ms": (first - t0) * 1e3 if first else None,
                "itl_ms": (last - first) / (chunks - 1) * 1e3 if chunks > 1 else None,
                "end": last or time.time(), "prompt": len(prompt), "cached": cached}


async def run_prefill(c: Client, b, L, share):
    shared = int(L * share) // BLOCK * BLOCK
    prefix = c.tokens(shared)
    if shared:
        await c.request(prefix, 1)  # warm the shared prefix
    t = time.time()
    results = await asyncio.gather(*[c.request(prefix + c.tokens(L - shared), 1) for _ in range(b)])
    return t, results


async def run_decode(c: Client, b, L, T):
    prefix = c.tokens(L - BLOCK)
    await c.request(prefix, 1)  # cache the context once; streams then share it
    t = time.time()
    results = await asyncio.gather(*[c.request(prefix + c.tokens(BLOCK), T) for _ in range(b)])
    return t, results


async def run_mixed(c: Client, b, L, T, Lp, gap_s, n_prefill):
    prefix = c.tokens(L - BLOCK)
    await c.request(prefix, 1)
    t = time.time()
    streams = [asyncio.create_task(c.request(prefix + c.tokens(BLOCK), T)) for _ in range(b)]
    prefills = []
    for _ in range(n_prefill):
        await asyncio.sleep(gap_s)
        prefills.append(asyncio.create_task(c.request(c.tokens(Lp), 1)))
    results = await asyncio.gather(*streams, *prefills)
    return t, results


async def run_mixrand(c: Client, b, L, T, prefills, gap_s):
    """b decode streams at context L while prefills of varied size and cached share arrive."""
    prefix = c.tokens(L - BLOCK)
    await c.request(prefix, 1)
    t = time.time()
    streams = [asyncio.create_task(c.request(prefix + c.tokens(BLOCK), T)) for _ in range(b)]
    tasks = []
    for Lp, share in prefills:
        await asyncio.sleep(gap_s)
        shared = min(int(Lp * share) // BLOCK * BLOCK, len(prefix) // BLOCK * BLOCK)
        tasks.append(asyncio.create_task(c.request(prefix[:shared] + c.tokens(Lp - shared), 1)))
    results = await asyncio.gather(*streams, *tasks)
    return t, results


async def run_evict(c: Client, n, L):
    t = time.time()
    results = [await c.request(c.tokens(L), 1) for _ in range(n)]
    return t, results


def build_mixed_cases(seed, count):
    """Randomized mixed passes: what real traffic mostly consists of."""
    rng = random.Random(seed * 7919)
    cases = []
    for _ in range(count):
        b = rng.choice([1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 31])
        L = rng.choice([256, 1024, 2048, 4096, 8192])
        prefills = [[int(2 ** rng.uniform(5, 13)) // BLOCK * BLOCK + BLOCK, rng.choice([0.0, 0.0, 0.5, 0.9])]
                    for _ in range(10)]
        cases.append(("mixrand", {"b": b, "L": L, "T": 110, "prefills": prefills,
                                  "gap_s": round(rng.uniform(0.08, 0.3), 3)}))
    return cases


def build_cases(max_tokens_in_flight):
    cases = []
    for L in (128, 512, 2048, 8192):
        for b in (1, 2, 4, 8, 16, 32):
            if b * L > max_tokens_in_flight:
                continue
            for share in (0.0, 0.5, 0.9):
                cases.append(("prefill", {"b": b, "L": L, "share": share}))
    for L in (256, 2048, 8192, 16384):
        for b in (1, 2, 4, 8, 16, 24, 32):
            cases.append(("decode", {"b": b, "L": L, "T": 32}))
    for b in (4, 16, 28):
        for Lp in (512, 2048, 6000):
            cases.append(("mixed", {"b": b, "L": 2048, "T": 160, "Lp": Lp, "gap_s": 0.25, "n_prefill": 8}))
    cases.append(("evict", {"n": 12, "L": 4096}))
    return cases


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=480.0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-tokens-in-flight", type=int, default=140000)
    ap.add_argument("--mixed", type=int, default=0, help="run this many randomized mixed cases instead of the grid")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    cases = build_mixed_cases(args.seed, args.mixed) if args.mixed else build_cases(args.max_tokens_in_flight)
    start = time.time()
    done = 0
    timeout = aiohttp.ClientTimeout(total=300)
    connector = aiohttp.TCPConnector(limit=128)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        client = Client(session, args.url, args.model, rng)
        await client.request(client.tokens(256), 8)  # first request pays one-off start-up costs
        with open(args.out, "a") as out:
            for rnd in range(args.rounds):
                order = list(range(len(cases)))
                random.Random(args.seed * 1000 + rnd).shuffle(order)
                for idx in order:
                    if time.time() - start > args.budget_s:
                        break
                    kind, params = cases[idx]
                    runner = {"prefill": run_prefill, "decode": run_decode, "mixed": run_mixed, "evict": run_evict,
                              "mixrand": run_mixrand}[kind]
                    t_case = time.time()
                    try:
                        t_main, results = await runner(client, **params)
                        error = None
                    except Exception as exc:  # keep going: one bad case must not end the sweep
                        t_main, results, error = t_case, [], repr(exc)
                    t_end = time.time()
                    ttft = [r["ttft_ms"] for r in results if r.get("ttft_ms") is not None]
                    itl = [r["itl_ms"] for r in results if r.get("itl_ms") is not None]
                    out.write(json.dumps({
                        "case": idx, "round": rnd, "seed": args.seed, "kind": kind, "params": params,
                        "t_setup": t_case, "t_start": t_main, "t_end": t_end, "error": error,
                        "requests": len(results),
                        "ttft_ms_mean": sum(ttft) / len(ttft) if ttft else None,
                        "ttft_ms_max": max(ttft) if ttft else None,
                        "itl_ms_mean": sum(itl) / len(itl) if itl else None,
                        "cached_tokens": [r.get("cached") for r in results][:4],
                    }) + "\n")
                    out.flush()
                    done += 1
                    await asyncio.sleep(0.15)  # let the engine go idle between cases
                else:
                    continue
                break
    print(f"[sweep] {done} case runs over {len(cases)} cases in {time.time() - start:.0f} s")


if __name__ == "__main__":
    asyncio.run(main())

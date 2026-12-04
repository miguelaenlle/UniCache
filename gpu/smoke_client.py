#!/usr/bin/env python3
"""Smoke-test client: a few streamed completions against a local vLLM server.

Prompts are raw token ids, so prompt length is exact and no chat template is
involved. Prints TTFT and mean inter-token time per request.
"""
import argparse
import asyncio
import json
import random
import time

import aiohttp


async def one(session, url, model, prompt_ids, max_tokens, label):
    body = {"model": model, "prompt": prompt_ids, "max_tokens": max_tokens, "min_tokens": max_tokens,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    stamps, usage = [], None
    async with session.post(url, json=body) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("choices") and chunk["choices"][0].get("text"):
                stamps.append(time.perf_counter())
    ttft = (stamps[0] - t0) * 1000 if stamps else None
    itl = (stamps[-1] - stamps[0]) / (len(stamps) - 1) * 1000 if len(stamps) > 1 else None
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    print(json.dumps({"label": label, "prompt_tokens": len(prompt_ids), "chunks": len(stamps),
                      "ttft_ms": round(ttft, 1) if ttft else None, "itl_ms": round(itl, 2) if itl else None,
                      "cached_tokens": cached, "usage": usage}), flush=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    rng = random.Random(0)
    prompt = lambda n: [rng.randrange(1000, 100000) for _ in range(n)]
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        base = prompt(2048)
        await one(session, args.url, args.model, base, 32, "cold 2048")
        await one(session, args.url, args.model, base, 32, "same prompt again (expect a cache hit)")
        await one(session, args.url, args.model, base[:1024] + prompt(1024), 32, "half shared prefix")
        await one(session, args.url, args.model, prompt(8192), 32, "cold 8192")
        await asyncio.gather(*[one(session, args.url, args.model, prompt(512), 64, f"batch of 16, #{i}") for i in range(16)])


if __name__ == "__main__":
    asyncio.run(main())

#!/usr/bin/env python3
"""Development cold-context spot checks on the scratch OpenAI API."""
import json
import random
import sys
import time
import urllib.request
from pathlib import Path


def check(base, length, trial):
    seed = 820000 + 100 * length + trial
    rng = random.Random(seed)
    prompt = [rng.randrange(1000, 199000) for _ in range(length)]
    payload = {"model": "inkling-g16-ab", "prompt": prompt, "seed": 616, "temperature": 0,
               "max_tokens": 128, "ignore_eos": True, "return_token_ids": True, "stream": True,
               "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    first = last = usage = None
    n = 0
    with urllib.request.urlopen(req, timeout=240) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            frame = json.loads(line[6:])
            usage = frame.get("usage") or usage
            for choice in frame.get("choices", ()):
                ids = choice.get("token_ids") or ()
                if ids:
                    last = time.monotonic() - start
                    if n == 0:
                        first = last
                    n += len(ids)
    assert usage and usage["prompt_tokens"] == length, usage
    assert usage["completion_tokens"] == n == 128, (usage, n)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    assert cached == 0
    assert first is not None and last is not None and last > first
    return {"depth": length, "seed": seed, "warmup": trial == 0, "cached_tokens": cached,
            "completion_tokens": n, "ttft_s": first, "decode_tok_s": (n - 1) / (last - first),
            "end_to_end_tok_s": n / last}


if __name__ == "__main__":
    base, out, maxlen = sys.argv[1:]
    lengths = [n for n in (512, 8192, 16384) if n + 128 <= int(maxlen)]
    with Path(out).open("w") as f:
        for n in lengths:
            for trial in range(4):
                f.write(json.dumps(check(base, n, trial)) + "\n")
                f.flush()

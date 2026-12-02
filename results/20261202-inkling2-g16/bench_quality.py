#!/usr/bin/env python3
"""Fixed, paired quality canaries through vLLM's public OpenAI API."""

import argparse
import concurrent.futures
import json
import math
import random
import re
import statistics
import urllib.request
from decimal import Decimal
from pathlib import Path

CANARIES = (
    "Explain in three sentences how caching differs from memoization.",
    "Translate this into French, preserving every detail: The meeting was moved from Tuesday to Thursday because the train was delayed.",
    "Write a Python function returning the index of the first True in a sorted Boolean list, or -1 if none. Explain the complexity.",
    "List exactly five ways to reduce electricity use at home, as a numbered list.",
    "In a town, 30% of 200 residents walk to work. Of those walkers, 25% wear boots. How many walkers wear boots? Show your calculation.",
    "Give a concrete example of Simpson's paradox and explain why it happens.",
    "Write an SQL query to find the three customers with the most orders; order ties by customer_id ascending.",
    "A red notebook is in box A and a blue notebook is in box B. Maria swaps the notebooks, then takes the red one out. Which box is empty?",
    "Write a short dialogue in which two coworkers disagree and then agree on a test that could settle the disagreement.",
    "Explain why a computer uses an MMU, using an analogy suitable for a high school student.",
    "A mixture contains 120 mL of water and 30 mL of alcohol. How much water must evaporate for the alcohol to become 30% of the remaining volume?",
    "Describe a simple experiment to distinguish vaporization from boiling without using a definition as the answer.",
)

NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"


def score_answer(text):
    labeled = re.findall(rf"####\s*\$?\s*({NUMBER})", text)
    nums = labeled or re.findall(NUMBER, text)
    return str(Decimal(nums[-1].replace(",", "")).normalize()) if nums else None


def post(base, route, body):
    req = urllib.request.Request(base + route, data=json.dumps({"model": "inkling-g16-ab", **body}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as result:
        response = json.load(result)
    if len(response.get("choices", [])) != 1:
        raise ValueError("expected one choice")
    return response


def probe(base, index, text):
    prompt = "User: " + text + "\nAssistant:"
    common = {"temperature": 0, "seed": 616, "logprobs": 1, "return_token_ids": True}
    res = post(base, "/v1/completions", {**common, "prompt": prompt, "max_tokens": 96, "ignore_eos": True})
    row = res["choices"][0]
    ids = row["token_ids"]
    if len(ids) != 96 or not all(isinstance(x, int) for x in ids):
        raise ValueError("expected 96 generated token IDs")
    if len(row["logprobs"]["token_logprobs"]) != 96 or not all(
        math.isfinite(x) for x in row["logprobs"]["token_logprobs"]
    ):
        raise ValueError("bad generated logprobs")
    echo = post(base, "/v1/completions", {**common, "prompt": prompt, "max_tokens": 1, "echo": True})
    n = echo["usage"]["prompt_tokens"]
    logps = echo["choices"][0]["logprobs"]["token_logprobs"][1:n]
    if len(logps) != n - 1 or not all(math.isfinite(x) for x in logps):
        raise ValueError("bad teacher-forced prompt logprobs")
    return {"id": index, "token_ids": ids, "prompt_logprobs": logps, "greedy": res, "echo": echo}


def math_case(base, index, data):
    prompt = data["question"] + "\nPut your final numeric answer on its own line after ####."
    expected = score_answer(data["answer"])
    res = post(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "seed": 616, "max_tokens": 1024, "reasoning_effort": "low"})
    choice = res["choices"][0]
    actual = score_answer(choice["message"].get("content") or "")
    return {"id": index, "expected": expected, "actual": actual, "correct": actual == expected, "response": res}


def compare(control, candidate):
    starts = []
    nll_delta = []
    control_nll = []
    candidate_nll = []
    for a, b in zip(control["probes"], candidate["probes"], strict=True):
        if a["id"] != b["id"]:
            raise ValueError("case mismatch")
        starts.append(next((k for k, (x, y) in enumerate(zip(a["token_ids"], b["token_ids"], strict=True), 1)
                            if x != y), None))
        for x, y in zip(a["prompt_logprobs"], b["prompt_logprobs"], strict=True):
            nll_delta.append(x - y)
            control_nll.append(-x)
            candidate_nll.append(-y)
    correct_a = correct_b = 0
    flips = []
    for a, b in zip(control["gsm8k"], candidate["gsm8k"], strict=True):
        if (a["id"], a["expected"]) != (b["id"], b["expected"]):
            raise ValueError("GSM8K manifest mismatch")
        correct_a += a["correct"]
        correct_b += b["correct"]
        if a["correct"] != b["correct"]:
            flips.append({"id": a["id"], "control_correct": a["correct"], "candidate_correct": b["correct"]})
    divergences = [p for p in starts if p is not None]
    return {"greedy_exact": starts.count(None), "probes": len(starts), "first_divergence_1_based": starts,
            "median_first_divergence": statistics.median(divergences) if divergences else None,
            "prompt_positions": len(nll_delta), "prompt_nll_delta_nats": statistics.fmean(nll_delta),
            "prompt_nll_control_nats": statistics.fmean(control_nll),
            "prompt_nll_candidate_nats": statistics.fmean(candidate_nll),
            "gsm8k": {"n": len(control["gsm8k"]), "control_correct": correct_a, "candidate_correct": correct_b,
                      "discordant": flips}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("run")
    run.add_argument("base")
    run.add_argument("gsm8k", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--gsm8k-size", type=int, default=24)
    comp = sub.add_parser("compare")
    comp.add_argument("control", type=Path)
    comp.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.mode == "compare":
        print(json.dumps(compare(json.loads(args.control.read_text()), json.loads(args.candidate.read_text())), indent=2))
        return
    rows = [json.loads(line) for line in args.gsm8k.read_text().splitlines()]
    sample = random.Random(616).sample(range(len(rows)), k=args.gsm8k_size)
    result = {"probes": [], "gsm8k": []}
    # Preserve each response even if a later request fails.
    for idx, text in enumerate(CANARIES):
        result["probes"].append(probe(args.base, idx, text))
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for case in pool.map(lambda i: math_case(args.base, i, rows[i]), sample):
            result["gsm8k"].append(case)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"greedy probes={len(result['probes'])}, GSM8K={sum(r['correct'] for r in result['gsm8k'])}/{len(sample)}")


if __name__ == "__main__":
    main()

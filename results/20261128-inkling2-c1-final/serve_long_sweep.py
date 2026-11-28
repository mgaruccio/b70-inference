"""BENCHMARKING_STANDARDS.md §7 cold long-context sweep for Inkling 2 Mini on B70.

Runs 1 warmup + 6 measured cold requests (128 output tokens, temperature=0,
ignore_eos=True, unique seeded prompts, cached_tokens==0 asserted) across all 8
required §7 prompt lengths: 512, 8K, 16K, 32K, 64K, 120K, 160K, 375K.
"""
import json
import statistics
import sys
import time
from pathlib import Path

from checks import MODEL, delta, fixture, metrics, post

LENGTHS = [512, 8192, 16384, 32768, 65536, 122880, 163840, 375000]
OUT_TOKENS = 128
WARMUP = 1
MEASURED = 6


def iqr(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    qs = statistics.quantiles(vals, n=4, method="inclusive")
    return qs[2] - qs[0]


def run_one(depth: int, seed: int) -> dict:
    body = dict(
        model=MODEL,
        prompt=fixture(depth, seed),
        max_tokens=OUT_TOKENS,
        temperature=0,
        ignore_eos=True,
        seed=42,
        return_token_ids=True,
        stream=True,
        stream_options={"include_usage": True},
    )
    before = metrics()
    conn, resp, start = post("/v1/completions", body, stream=True, timeout=600)
    ttft = None
    last_tok = None
    usage = None
    ids: list[int] = []
    try:
        while line := resp.readline():
            line = line.strip()
            if line == b"data: [DONE]":
                break
            if not line.startswith(b"data: "):
                continue
            frame = json.loads(line[6:])
            usage = frame.get("usage") or usage
            for ch in frame.get("choices", []):
                new = ch.get("token_ids") or []
                if new:
                    now = time.monotonic() - start
                    if ttft is None:
                        ttft = now
                    last_tok = now
                    ids.extend(new)
    finally:
        conn.close()
    assert ttft is not None and last_tok is not None and usage is not None
    assert usage["prompt_tokens"] == depth, (usage["prompt_tokens"], depth)
    assert usage["completion_tokens"] == len(ids) == OUT_TOKENS, (usage["completion_tokens"], len(ids))
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    assert cached == 0, f"Expected cold prompt, got cached_tokens={cached}"
    decode_s = last_tok - ttft
    total_s = last_tok
    decode_tok_s = (OUT_TOKENS - 1) / decode_s if decode_s > 0 else 0.0
    e2e_tok_s = OUT_TOKENS / total_s if total_s > 0 else 0.0
    spec = delta(before, metrics())
    dr = spec["num_drafts"]
    al = (spec["num_accepted_tokens"] + dr) / dr if dr > 0 else 0.0
    return dict(
        depth=depth,
        seed=seed,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        cached_tokens=cached,
        ttft_s=ttft,
        decode_s=decode_s,
        total_s=total_s,
        decode_tok_s=decode_tok_s,
        e2e_tok_s=e2e_tok_s,
        spec=spec,
        acceptance_length=al,
    )


def main() -> None:
    root = Path(sys.argv[1])
    out_dir = root / "long-context"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for li, depth in enumerate(LENGTHS):
        rows = []
        for r in range(WARMUP + MEASURED):
            seed = 700000 + li * 100 + r
            rec = run_one(depth, seed)
            rec["warmup"] = r < WARMUP
            rows.append(rec)
            print(
                f"len={depth:6d} r={r} ({'warm' if rec['warmup'] else 'meas'}) "
                f"ttft={rec['ttft_s']:6.2f}s dec={rec['decode_tok_s']:6.2f} tok/s "
                f"al={rec['acceptance_length']:.3f} pre={rec['spec']['num_preemptions']:.0f}",
                flush=True,
            )
        (out_dir / f"len-{depth}.json").write_text(json.dumps(rows, indent=2) + "\n")
        meas = [x for x in rows if not x["warmup"]]
        ttfts = [x["ttft_s"] for x in meas]
        decs = [x["decode_tok_s"] for x in meas]
        e2es = [x["e2e_tok_s"] for x in meas]
        dr_tot = sum(x["spec"]["num_drafts"] for x in meas)
        prop_tot = sum(x["spec"]["num_draft_tokens"] for x in meas)
        acc_tot = sum(x["spec"]["num_accepted_tokens"] for x in meas)
        pre_tot = sum(x["spec"]["num_preemptions"] for x in meas)
        srow = dict(
            depth=depth,
            n_measured=len(meas),
            median_ttft_s=statistics.median(ttfts),
            iqr_ttft_s=iqr(ttfts),
            median_decode_tok_s=statistics.median(decs),
            iqr_decode_tok_s=iqr(decs),
            median_e2e_tok_s=statistics.median(e2es),
            iqr_e2e_tok_s=iqr(e2es),
            num_drafts=dr_tot,
            num_draft_tokens=prop_tot,
            num_accepted_tokens=acc_tot,
            mean_acceptance_length=(acc_tot + dr_tot) / dr_tot if dr_tot > 0 else 0.0,
            accept_rate=acc_tot / prop_tot if prop_tot > 0 else 0.0,
            preemptions=pre_tot,
        )
        summary_rows.append(srow)
        print(
            f"SUMMARY len={depth:6d}: ttft={srow['median_ttft_s']:6.2f}s (IQR {srow['iqr_ttft_s']:.2f}) | "
            f"decode={srow['median_decode_tok_s']:6.2f} tok/s (IQR {srow['iqr_decode_tok_s']:.2f}) | "
            f"AL={srow['mean_acceptance_length']:.3f}",
            flush=True,
        )
    (out_dir / "summary.json").write_text(json.dumps(summary_rows, indent=2) + "\n")


if __name__ == "__main__":
    main()

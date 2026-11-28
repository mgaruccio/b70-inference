"""Capture a bounded CPU+XPU Kineto trace in graph mode at C1-128 for Step 0.2."""
import http.client
import json
import sys
import time
from pathlib import Path

from checks import HOST, PORT, MODEL, fixture, metrics, delta, post


def control(path, body=None):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=120)
    try:
        conn.request(
            "POST",
            path,
            json.dumps(body) if body is not None else None,
            {"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        text = resp.read()
        if resp.status != 200:
            raise RuntimeError((resp.status, text[:1024]))
    finally:
        conn.close()


def main(root: Path):
    prompt = fixture(128, 128)
    body = dict(
        model=MODEL,
        prompt=[prompt],
        max_tokens=16,
        ignore_eos=True,
        temperature=0,
        seed=42,
    )
    # Warmup
    warm, _ = post("/v1/completions", body)
    assert warm["usage"]["completion_tokens"] == 16

    # Measure steady-state wall time and spec metrics without profiler first
    before = metrics()
    t0 = time.monotonic()
    unprof, elapsed_unprof = post("/v1/completions", dict(body, max_tokens=256))
    wall_unprof = time.monotonic() - t0
    spec_unprof = delta(before, metrics())
    assert unprof["usage"]["completion_tokens"] == 256

    # Capture bounded CPU+XPU trace over 4 decode steps (delay 8)
    name = "c1-p128-graph-cpu-xpu"
    control("/start_profile", dict(profile_prefix=name, delay_iterations=8, max_iterations=4))
    try:
        before_p = metrics()
        prof, elapsed_prof = post("/v1/completions", dict(body, max_tokens=128))
        spec_prof = delta(before_p, metrics())
    finally:
        control("/stop_profile")
    assert prof["usage"]["completion_tokens"] == 128

    out = dict(
        unprof_usage=unprof["usage"],
        unprof_elapsed_s=elapsed_unprof,
        unprof_wall_s=wall_unprof,
        unprof_spec=spec_unprof,
        prof_usage=prof["usage"],
        prof_elapsed_s=elapsed_prof,
        prof_spec=spec_prof,
    )
    (root / f"{name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

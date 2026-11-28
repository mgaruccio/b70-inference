"""Step 1.1: Offline acceptance-length simulation for lossless drafter compression.

Loads Inkling 2 Mini target + DSpark drafter ONCE in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0,
enforce_eager=True) and evaluates exact vLLM rejection-sampling acceptance length AND
100% greedy token-ID identity across:
  1. Baseline (stock BF16 drafter, full-vocab Markov)
  2. Dynamic Top-K Markov Shortlist: K in {512, 1024, 2048, 4096}
  3. Simulated W8A16 (per-channel INT8 symmetric and FP8 E4M3) on:
     (a) drafter lm_head only, (b) 3 draft transformer layers, (c) fold_weight, (d) combined
  4. Simulated W4A16 (group-32 and group-16 symmetric INT4) on:
     (a) drafter lm_head only, (b) 3 draft transformer layers, (c) fold_weight, (d) combined
  5. Combined Dynamic Top-K + W8A16 / W4A16 drafter

Workloads (all temperature=0, ignore_eos=True):
  - Chat panel: exact 6 prompts from checks.py (chat-templated, 256 output tokens)
  - Random/Copy panel: 4 random 512-token prompts (fixture(512, seed)) + 2 exact-copy/ID
    prompts (128 output tokens)
"""
from __future__ import annotations

import json
import os
import random
import string
import sys
import time
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"
os.environ["INK2_CUTLASS_MOE"] = "1"
os.environ["INK2_HYBRID_PREFIX_SDPA"] = "1"
os.environ["INK2_SPARSE_CONV_HISTORY"] = "1"

import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.tokenizers import get_tokenizer

WEIGHTS = os.environ.get(
    "INK2_WEIGHTS",
    str(Path.home() / "inkling-vllm-xpu/weights-ed40e7da625f594fc9c4990f5f66be24873c22d7"),
)

CHAT_PROMPTS = [
    "Python coding exercise: merge overlapping intervals. Implement merge(intervals) with a doc comment and three unit tests.",
    "Go coding exercise: implement a bounded worker pool that honors context cancellation. Implement Process(ctx, jobs, workers).",
    "Rust coding exercise: parse timestamps from rows, keep good rows and report invalid lines. Implement parse_rows(input).",
    "Explain the difference between a mutex and a semaphore, with a short example of each in C.",
    "A train leaves at 09:40 and arrives at 13:05. It stops 3 times for 7 minutes each. What is its average speed in km/h "
    "over 260 km of track, counting only time in motion?",
    "Write a SQL query that returns the top 3 customers by total order value per country, and explain it.",
]


def make_random_fixture(n: int, seed: int) -> list[int]:
    rnd = random.Random(seed)
    return [rnd.randrange(1024, 30000) for _ in range(n)]


def render_chat(tok, tmpl: str, content: str) -> list[int]:
    res = tok.apply_chat_template(
        [{"role": "user", "content": content}],
        chat_template=tmpl,
        tokenize=True,
        add_generation_prompt=True,
    )
    if hasattr(res, "input_ids"):
        res = res.input_ids
    elif isinstance(res, dict) and "input_ids" in res:
        res = res["input_ids"]
    return [int(x) for x in res]


def make_copy_id_prompts(tok, tmpl: str) -> list[list[int]]:
    out = []
    for seed in (101, 202):
        rng = random.Random(seed)
        ids = [
            "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(10))
            for _ in range(48)
        ]
        body = (
            "Repeat the following ID list verbatim, one per line, in the exact order given:\n"
            + "\n".join(f"{i+1:02d}: {x}" for i, x in enumerate(ids))
            + "\n\nVerbatim copy:"
        )
        out.append(render_chat(tok, tmpl, body))
    return out


# ---- Fake quantization helpers (executed on XPU in chunks to avoid OOM) ----

@torch.no_grad()
def fake_quant_per_channel_int8(w_cpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    out = torch.empty(w_cpu.shape, dtype=torch.bfloat16, device=device)
    rows = w_cpu.shape[0]
    chunk = 8192
    for s in range(0, rows, chunk):
        x = w_cpu[s : s + chunk].to(device=device, dtype=torch.float32)
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
        q = torch.clamp(torch.round(x / scale), -127, 127)
        out[s : s + chunk].copy_((q * scale).to(torch.bfloat16))
    return out


@torch.no_grad()
def fake_quant_per_channel_fp8(w_cpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    out = torch.empty(w_cpu.shape, dtype=torch.bfloat16, device=device)
    rows = w_cpu.shape[0]
    chunk = 8192
    fp8_max = 448.0
    for s in range(0, rows, chunk):
        x = w_cpu[s : s + chunk].to(device=device, dtype=torch.float32)
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / fp8_max
        q = (x / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).to(torch.float32)
        out[s : s + chunk].copy_((q * scale).to(torch.bfloat16))
    return out


@torch.no_grad()
def fake_quant_group_int4(w_cpu: torch.Tensor, group_size: int, device: torch.device) -> torch.Tensor:
    out = torch.empty(w_cpu.shape, dtype=torch.bfloat16, device=device)
    rows, cols = w_cpu.shape
    assert cols % group_size == 0, f"cols={cols} not divisible by {group_size}"
    chunk = 8192
    for s in range(0, rows, chunk):
        x = w_cpu[s : s + chunk].to(device=device, dtype=torch.float32)
        r = x.shape[0]
        xg = x.view(r, cols // group_size, group_size)
        scale = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        q = torch.clamp(torch.round(xg / scale), -7, 7)
        out[s : s + chunk].copy_((q * scale).view(r, cols).to(torch.bfloat16))
    return out


def fake_quant(w_cpu: torch.Tensor, scheme: str, device: torch.device) -> torch.Tensor:
    if scheme == "bf16":
        return w_cpu.to(device=device, dtype=torch.bfloat16)
    if scheme == "w8_int8":
        return fake_quant_per_channel_int8(w_cpu, device)
    if scheme == "w8_fp8":
        return fake_quant_per_channel_fp8(w_cpu, device)
    if scheme == "w4_g32":
        return fake_quant_group_int4(w_cpu, 32, device)
    if scheme == "w4_g16":
        return fake_quant_group_int4(w_cpu, 16, device)
    raise ValueError(f"Unknown scheme: {scheme}")


def find_model_runner(llm: LLM):
    ec = llm.llm_engine.engine_core
    if hasattr(ec, "engine_core"):
        ec = ec.engine_core
    worker = ec.model_executor.driver_worker
    if hasattr(worker, "worker"):
        worker = worker.worker
    return worker.model_runner


def main():
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sim_drafter_compression.json")
    print(f"Loading tokenizer & model from {WEIGHTS}...", flush=True)
    tok = get_tokenizer(WEIGHTS, tokenizer_mode="inkling")
    tmpl = (Path(WEIGHTS) / "chat_template.jinja").read_text()

    chat_prompts = [render_chat(tok, tmpl, p) for p in CHAT_PROMPTS]
    rand_prompts = [make_random_fixture(512, 1000 + i) for i in range(4)]
    copy_prompts = make_copy_id_prompts(tok, tmpl)

    llm = LLM(
        model=WEIGHTS,
        language_model_only=True,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=4096,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.88,
        max_num_seqs=2,
        block_size=64,
        enable_prefix_caching=False,
        enforce_eager=True,
        speculative_config={
            "method": "dspark",
            "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic",
        },
    )

    runner = find_model_runner(llm)
    spec = runner.speculator
    draft_model = spec.model
    device = runner.device
    print(f"Loaded runner on {device}, speculator={type(spec).__name__}, draft={type(draft_model).__name__}", flush=True)

    # ---- Hook exact acceptance statistics via runner.postprocess_sampled ----
    # Note: we track per-step num_sampled & num_rejected on decode steps where drafts were verified.
    stats = {"draft_steps": 0, "accepted": 0, "proposed": 0}
    orig_postprocess = runner.postprocess_sampled
    orig_propose = spec.propose
    pending_drafts = {"count": 0}

    def wrapped_propose(*args, **kwargs):
        res = orig_propose(*args, **kwargs)
        # In C1, each decode/prefill step that calls propose with num_speculative_tokens > 0 produces k drafts
        num_spec = kwargs.get("num_speculative_tokens", spec.num_speculative_steps)
        if num_spec is None:
            num_spec = spec.num_speculative_steps
        pending_drafts["count"] = int(num_spec)
        return res

    def wrapped_postprocess(idx_mapping, sampled_token_ids, num_sampled, num_rejected, query_start_loc):
        # On a verification step for C1, pending_drafts['count'] > 0
        if pending_drafts["count"] > 0 and idx_mapping.shape[0] == 1:
            n_samp = int(num_sampled[0].item())
            n_rej = int(num_rejected[0].item())
            k = pending_drafts["count"]
            # Verification step: n_samp = 1 + accepted, n_rej = k - accepted
            accepted = max(0, n_samp - 1)
            stats["draft_steps"] += 1
            stats["accepted"] += accepted
            stats["proposed"] += k
        return orig_postprocess(idx_mapping, sampled_token_ids, num_sampled, num_rejected, query_start_loc)

    runner.postprocess_sampled = wrapped_postprocess
    spec.propose = wrapped_propose

    # ---- Snapshot original BF16 drafter weights on CPU ----
    # Separate drafter-only lm_head copy so target lm_head is NEVER mutated!
    orig_lm_head_cpu = draft_model.lm_head.weight.detach().to("cpu", copy=True)
    draft_lm_head_buf = orig_lm_head_cpu.to(device=device, dtype=torch.bfloat16)

    layer_params: list[tuple[str, torch.nn.Parameter, torch.Tensor]] = []
    for li, layer in enumerate(draft_model.model.layers):
        for name, mod in [
            (f"L{li}.qkv_proj", layer.self_attn.qkv_proj),
            (f"L{li}.kv_proj_ctx", layer.self_attn.kv_proj_ctx),
            (f"L{li}.o_proj", layer.self_attn.o_proj),
            (f"L{li}.gate_up_proj", layer.mlp.gate_up_proj),
            (f"L{li}.down_proj", layer.mlp.down_proj),
        ]:
            layer_params.append((name, mod.weight, mod.weight.detach().to("cpu", copy=True)))

    head = draft_model.model.markov_head
    orig_fold_weight_cpu = head.fold_weight.detach().to("cpu", copy=True)
    orig_fold_bias_cpu = head.fold_bias.detach().to("cpu", copy=True)

    from vllm_inkling2_xpu.ops.dspark import add_softcap, markov_gate
    from vllm_inkling2_xpu.ops.linear import linear

    # State controlling dynamic top-k and draft lm_head override
    sim_state = {"topk": None}

    def custom_compute_base_logits(hidden_states: torch.Tensor) -> torch.Tensor:
        return linear(hidden_states, draft_lm_head_buf)

    draft_model.compute_base_logits = custom_compute_base_logits

    orig_sample_sequential = spec._sample_sequential

    def custom_sample_sequential(num_reqs: int, head_hidden: torch.Tensor) -> None:
        k_short = sim_state["topk"]
        if k_short is None:
            return orig_sample_sequential(num_reqs, head_hidden)

        n_spec = spec.num_speculative_steps
        num_sample = num_reqs * n_spec
        hidden = head_hidden[spec.sample_indices[:num_sample]]
        base_logits = draft_model.compute_base_logits(hidden).view(num_reqs, n_spec, -1)
        vocab_size = draft_model.config.vocab_size
        base_v = base_logits[:, :, :vocab_size]
        topk_vals, topk_ids = torch.topk(base_v, k_short, dim=-1)

        context = head.context(hidden, spec.f_rnn[:num_reqs])
        idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
        state = hidden.new_zeros(num_reqs, draft_model.config.markov_rank)
        prev = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]]
        softcap = draft_model.config.final_logit_softcapping

        full_buf = torch.full(
            (num_reqs, vocab_size),
            float("-inf"),
            dtype=base_logits.dtype,
            device=base_logits.device,
        )
        weight_rnn = head.rnn_proj.weight[:, : 2 * head.markov_rank]

        for i in range(n_spec):
            inputs = torch.cat([state, head.markov_w1(prev)], dim=-1)
            raw = torch.addmm(context[i], inputs, weight_rnn.T, out_dtype=torch.float32)
            state, latent = markov_gate(raw, state)
            # Gather K rows of fold_weight and fold_bias per request
            ids_i = topk_ids[:, i]  # [num_reqs, K]
            fw_k = head.fold_weight[ids_i]  # [num_reqs, K, rank]
            fb_k = head.fold_bias[ids_i]  # [num_reqs, K]
            # Exact bf16 matmul equivalent over K rows
            bias_k = torch.bmm(fw_k, latent.unsqueeze(-1)).squeeze(-1) + fb_k
            logits_k = add_softcap(topk_vals[:, i], bias_k, softcap)
            full_buf.fill_(float("-inf"))
            full_buf.scatter_(1, ids_i, logits_k)
            if spec.draft_logits is None:
                prev = draft_model.markov_argmax(full_buf, torch.zeros_like(full_buf))
            else:
                prev = spec._sample_logits(full_buf, idx_map[:, i], sample_pos[:, i], i)
            spec.draft_tokens[:num_reqs, i] = prev

    spec._sample_sequential = custom_sample_sequential

    def apply_config(lm_head_q: str, layers_q: str, fold_q: str, topk: int | None):
        nonlocal draft_lm_head_buf
        sim_state["topk"] = topk
        draft_lm_head_buf.copy_(fake_quant(orig_lm_head_cpu, lm_head_q, device))
        for _name, param, orig_cpu in layer_params:
            param.data.copy_(fake_quant(orig_cpu, layers_q, device))
        head.fold_weight.data.copy_(fake_quant(orig_fold_weight_cpu, fold_q, device))
        head.fold_bias.data.copy_(orig_fold_bias_cpu.to(device=device))
        torch.xpu.synchronize()

    def eval_panel(prompts: list[list[int]], max_tokens: int):
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True, seed=42)
        token_seqs = []
        per_prompt = []
        tot_steps = 0
        tot_acc = 0
        tot_prop = 0
        for p in prompts:
            stats["draft_steps"] = 0
            stats["accepted"] = 0
            stats["proposed"] = 0
            pending_drafts["count"] = 0
            outs = llm.generate([TokensPrompt(prompt_token_ids=p)], sp, use_tqdm=False)
            ids = list(outs[0].outputs[0].token_ids)
            token_seqs.append(ids)
            ds = stats["draft_steps"]
            acc = stats["accepted"]
            prop = stats["proposed"]
            tot_steps += ds
            tot_acc += acc
            tot_prop += prop
            per_prompt.append(
                dict(
                    draft_steps=ds,
                    accepted=acc,
                    proposed=prop,
                    al=round(1.0 + acc / ds, 4) if ds else None,
                )
            )
        al = 1.0 + tot_acc / tot_steps if tot_steps else 0.0
        return dict(
            mean_al=round(al, 4),
            draft_steps=tot_steps,
            accepted=tot_acc,
            proposed=tot_prop,
            accept_rate=round(tot_acc / tot_prop, 4) if tot_prop else 0.0,
            per_prompt=per_prompt,
            token_seqs=token_seqs,
        )

    configs = [
        ("baseline_bf16", "bf16", "bf16", "bf16", None),
        # Dynamic Top-K Markov shortlist only
        ("topk_512", "bf16", "bf16", "bf16", 512),
        ("topk_1024", "bf16", "bf16", "bf16", 1024),
        ("topk_2048", "bf16", "bf16", "bf16", 2048),
        ("topk_4096", "bf16", "bf16", "bf16", 4096),
        # W8A16 per-channel INT8
        ("w8_int8_lmhead", "w8_int8", "bf16", "bf16", None),
        ("w8_int8_layers", "bf16", "w8_int8", "bf16", None),
        ("w8_int8_fold", "bf16", "bf16", "w8_int8", None),
        ("w8_int8_all", "w8_int8", "w8_int8", "w8_int8", None),
        # W8A16 per-channel FP8 E4M3
        ("w8_fp8_lmhead", "w8_fp8", "bf16", "bf16", None),
        ("w8_fp8_layers", "bf16", "w8_fp8", "bf16", None),
        ("w8_fp8_all", "w8_fp8", "w8_fp8", "w8_fp8", None),
        # W4A16 group-32 INT4
        ("w4_g32_lmhead", "w4_g32", "bf16", "bf16", None),
        ("w4_g32_layers", "bf16", "w4_g32", "bf16", None),
        ("w4_g32_fold", "bf16", "bf16", "w4_g32", None),
        ("w4_g32_all", "w4_g32", "w4_g32", "w4_g32", None),
        # W4A16 group-16 INT4
        ("w4_g16_lmhead", "w4_g16", "bf16", "bf16", None),
        ("w4_g16_layers", "bf16", "w4_g16", "bf16", None),
        ("w4_g16_all", "w4_g16", "w4_g16", "w4_g16", None),
        # Combined top candidates: Dynamic Top-K + quantized drafter
        ("combo_topk1024_w8int8", "w8_int8", "w8_int8", "bf16", 1024),
        ("combo_topk2048_w8int8", "w8_int8", "w8_int8", "bf16", 2048),
        ("combo_topk1024_w4g32", "w4_g32", "w4_g32", "bf16", 1024),
        ("combo_topk1024_w4g16", "w4_g16", "w4_g16", "bf16", 1024),
        ("combo_topk1024_w8lm_w4lay", "w8_int8", "w4_g32", "bf16", 1024),
    ]

    results = []
    ref_chat_seqs = None
    ref_rand_seqs = None
    ref_copy_seqs = None
    base_chat_al = None
    base_rand_al = None
    base_copy_al = None

    for name, lm_q, lay_q, fold_q, topk in configs:
        t0 = time.monotonic()
        apply_config(lm_q, lay_q, fold_q, topk)
        chat_res = eval_panel(chat_prompts, 256)
        rand_res = eval_panel(rand_prompts, 128)
        copy_res = eval_panel(copy_prompts, 128)
        dt = time.monotonic() - t0

        if ref_chat_seqs is None:
            ref_chat_seqs = chat_res["token_seqs"]
            ref_rand_seqs = rand_res["token_seqs"]
            ref_copy_seqs = copy_res["token_seqs"]
            base_chat_al = chat_res["mean_al"]
            base_rand_al = rand_res["mean_al"]
            base_copy_al = copy_res["mean_al"]

        chat_exact = sum(a == b for a, b in zip(chat_res["token_seqs"], ref_chat_seqs))
        rand_exact = sum(a == b for a, b in zip(rand_res["token_seqs"], ref_rand_seqs))
        copy_exact = sum(a == b for a, b in zip(copy_res["token_seqs"], ref_copy_seqs))

        row = dict(
            name=name,
            lm_head=lm_q,
            layers=lay_q,
            fold=fold_q,
            topk=topk,
            chat_al=chat_res["mean_al"],
            chat_delta_pct=round(100.0 * (chat_res["mean_al"] - base_chat_al) / base_chat_al, 2),
            rand_al=rand_res["mean_al"],
            rand_delta_pct=round(100.0 * (rand_res["mean_al"] - base_rand_al) / base_rand_al, 2),
            copy_al=copy_res["mean_al"],
            copy_delta_pct=round(100.0 * (copy_res["mean_al"] - base_copy_al) / base_copy_al, 2),
            chat_exact=f"{chat_exact}/{len(chat_prompts)}",
            rand_exact=f"{rand_exact}/{len(rand_prompts)}",
            copy_exact=f"{copy_exact}/{len(copy_prompts)}",
            elapsed_s=round(dt, 1),
            chat_detail={k: v for k, v in chat_res.items() if k != "token_seqs"},
            rand_detail={k: v for k, v in rand_res.items() if k != "token_seqs"},
            copy_detail={k: v for k, v in copy_res.items() if k != "token_seqs"},
        )
        results.append(row)
        print(
            f"{name:26s} | chat AL={row['chat_al']:.4f} ({row['chat_delta_pct']:+5.2f}%) "
            f"| rand AL={row['rand_al']:.4f} ({row['rand_delta_pct']:+5.2f}%) "
            f"| copy AL={row['copy_al']:.4f} ({row['copy_delta_pct']:+5.2f}%) "
            f"| exact={row['chat_exact']},{row['rand_exact']},{row['copy_exact']} | {row['elapsed_s']}s",
            flush=True,
        )

    out_path.write_text(json.dumps(dict(tier="development", weights=WEIGHTS, results=results), indent=2) + "\n")
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

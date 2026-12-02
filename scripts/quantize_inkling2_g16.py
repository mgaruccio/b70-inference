#!/usr/bin/env python3
"""Pack Inkling-2-Mini expert banks into offline HF-INT4-G16 sidecars.

Use a local checkout of SergiioB/vllm-hf-int4-g16-xpu at the pinned revision.
First run --layers 20-23 (the default); then run --layers all to include the
NVFP4 transcode. The all-layer directory may link to the four existing files.
Valid banks are reused without rewriting them; invalid banks are not replaced.
When resuming, use the same source checkpoint. This is RTN on reconstructed
FP32 weights, not quantization from a BF16 master. Only expert sidecars are written.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from math import prod
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
from typing import Any

try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError as exc:
    DEPENDENCY_ERROR = exc
else:
    DEPENDENCY_ERROR = None

UPSTREAM_REV = "6dbc774196582d4dae76540675351be4d8d65940"
FORMAT = "inkling2-hf-int4-g16/1"
GROUPS = ("w13", "w2")
E2M1 = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def parse_layers(value: str) -> list[int]:
    if value == "all":
        return list(range(24))
    layers = set()
    for item in value.split(","):
        first, sep, last = item.strip().partition("-")
        try:
            start, end = int(first), int(last if sep else first)
            if not 0 <= start <= end < 24:
                raise ValueError
        except ValueError:
            raise argparse.ArgumentTypeError("expected 'all' or layer IDs/ranges in 0–23") from None
        layers.update(range(start, end + 1))
    return sorted(layers)


def load_upstream(checkout: Path):
    checkout = checkout.resolve(strict=True)
    result = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True,
    )
    if result.returncode or result.stdout.strip() != UPSTREAM_REV:
        raise ValueError(f"--upstream must be a checkout at {UPSTREAM_REV}: {checkout}")
    if not (checkout / "hf_int4_g16_xpu" / "format.py").is_file():
        raise ValueError(f"--upstream must point to the checkout root: {checkout}")
    sys.path.insert(0, str(checkout))
    from hf_int4_g16_xpu.format import HAD_SEED, quantize_pack_hf_int4

    return HAD_SEED, quantize_pack_hf_int4


def check_slice(tensor, shape, dtype, label):
    if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != dtype:
        raise ValueError(f"{label}: expected {dtype} {shape}, got "
                         f"{tensor.get_dtype()} {tensor.get_shape()}")


def check_row_scales(tensor, label):
    if not (torch.isfinite(tensor) & (tensor > 0)).all().item():
        raise ValueError(f"{label}: row scales must be finite and positive")


def dequantize_mxfp8(weight, scale):
    # MXFP8: E4M3FN and a shared UE8M0 power of two per 32 K positions.
    if (scale == 255).any().item():
        raise ValueError("MXFP8 UE8M0 scale contains reserved NaN code 255")
    blocks = weight.float().reshape(*scale.shape, 32)
    return blocks.mul_((scale.float() - 127).exp2_()[..., None]).reshape(weight.shape)


def dequantize_nvfp4(weight, scale, outer):
    # Stock checkpoint order, NOT Triton's split-half repack. Low nibble first.
    lut = torch.tensor(E2M1, dtype=torch.float32)
    values = torch.stack((lut[(weight & 0xF).long()], lut[(weight >> 4).long()]), dim=-1)
    local = values.reshape(*scale.shape, 16).mul_(scale.float()[..., None])
    # E2M1 x E4M3FN is exact in FP32. Apply amax / denominator in FP64 (the
    # stock dequantization reference), then round once to the packer's FP32 input.
    return local.double().mul_(outer).float().reshape(weight.shape[0], -1)


@dataclass(frozen=True)
class Projection:
    weight: Any  # safetensors PySafeSlice
    scale: Any
    shape: tuple[int, int, int]  # logical [E, N, K]
    outer: torch.Tensor | None

    def dequantize(self, expert: int):
        weight, scale = self.weight[expert], self.scale[expert]
        if self.outer is None:
            return dequantize_mxfp8(weight, scale)
        return dequantize_nvfp4(weight, scale, self.outer[expert])


def read_projection(get_slice, group: str, nvfp4: bool) -> Projection:
    weight = get_slice(f"{group}_weight")
    scale = get_slice(f"{group}_weight_scale")
    shape = tuple(weight.get_shape())
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError(f"{group}_weight: expected nonempty [E,N,packed K], got {shape}")
    e, n, stored_k = shape
    k = stored_k * (2 if nvfp4 else 1)
    if k % 128:
        raise ValueError(f"{group}_weight: Had128 requires K divisible by 128, got {k}")
    check_slice(weight, shape, "U8" if nvfp4 else "F8_E4M3", f"{group}_weight")
    check_slice(scale, (e, n, k // (16 if nvfp4 else 32)),
                "F8_E4M3" if nvfp4 else "U8", f"{group}_weight_scale")
    outer = None
    if nvfp4:
        amax = get_slice(f"{group}_weight_amax")
        denominator = get_slice(f"{group}_weight_outer_scale_denominator")
        check_slice(amax, (e,), "F32", f"{group}_weight_amax")
        check_slice(denominator, (1,), "F32", f"{group}_weight_outer_scale_denominator")
        amax, denominator = amax[:].double(), denominator[:].double()
        if not (torch.isfinite(amax) & (amax >= 0)).all().item():
            raise ValueError(f"{group}: amax must be finite and nonnegative")
        if not (torch.isfinite(denominator) & (denominator > 0)).all().item():
            raise ValueError(f"{group}: outer scale denominator must be finite and positive")
        outer = amax / denominator
    return Projection(weight, scale, (e, n, k), outer)


def packed_layout(shape):
    e, n, k = shape
    # Each entry gives the stacked shape, torch dtype, safetensors header dtype, bytes/item.
    return {
        "q_pack": ((e, k // 8, n), torch.int32, "I32", 4),
        "u_pack": ((e, k // 64, n), torch.int16, "I16", 2),
        "d_row": ((e, n), torch.float32, "F32", 4),
    }


def validate_existing(path, metadata, layout):
    # Read the headers and the small d_row tensors only; all q/u word bit patterns are legal.
    with safe_open(path, framework="pt", device="cpu") as bank:
        if bank.metadata() != metadata:
            raise ValueError(f"existing {path}: expected metadata {metadata}, got {bank.metadata()}")
        if set(bank.keys()) != layout.keys():
            raise ValueError(f"existing {path}: expected tensor keys {sorted(layout)}, got {bank.keys()}")
        for name, (shape, _, dtype, _) in layout.items():
            check_slice(bank.get_slice(name), shape, dtype, name)
            if name.endswith(".d_row"):
                check_row_scales(bank.get_tensor(name), name)


def stage_bank(path, tensors, metadata):
    # Publish a complete layer atomically and never replace an existing file or link.
    fd, staged = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        save_file(tensors, staged, metadata=metadata)
        os.link(staged, path)
    finally:
        os.unlink(staged)


def pack_layer(source, weight_map, layer_id, source_format, path, seed, quantize, device):
    prefix = f"model.llm.layers.{layer_id}.mlp.experts."
    with ExitStack() as stack, torch.inference_mode():
        shards = {}

        def get_slice(field):
            key = prefix + field
            if key not in weight_map:
                raise ValueError(f"missing {key} in source index")
            shard = Path(weight_map[key])
            if shard.is_absolute() or ".." in shard.parts or shard.suffix != ".safetensors":
                raise ValueError(f"invalid source shard path for {key}: {shard}")
            if shard not in shards:
                shards[shard] = stack.enter_context(
                    safe_open(source / shard, framework="pt", device="cpu"),
                )
            return shards[shard].get_slice(key)

        projections = {g: read_projection(get_slice, g, source_format == "nvfp4") for g in GROUPS}
        experts, n13, hidden = projections["w13"].shape
        e2, n2, intermediate = projections["w2"].shape
        if (experts, hidden, n13) != (e2, n2, 2 * intermediate):
            raise ValueError(f"inconsistent w13/w2 expert geometry: "
                             f"{projections['w13'].shape} / {projections['w2'].shape}")

        layout = {f"{g}.{role}": spec for g, projection in projections.items()
                  for role, spec in packed_layout(projection.shape).items()}
        payload = sum(prod(shape) * size for shape, _, _, size in layout.values())
        metadata = {"format": FORMAT, "had_seed": str(seed),
                    "source_format": source_format, "layer_id": str(layer_id)}
        if path.exists() or path.is_symlink():
            validate_existing(path, metadata, layout)
            return "reused", payload

        # Only one expert projection is ever dequantized; keep just this layer's packed CPU buffers.
        tensors = {name: torch.empty(shape, dtype=dtype, device="cpu")
                   for name, (shape, dtype, _, _) in layout.items()}
        for group, projection in projections.items():
            spec = packed_layout(projection.shape)
            for expert in range(experts):
                try:
                    dense = projection.dequantize(expert)
                    if not torch.isfinite(dense).all().item():
                        raise ValueError("non-finite dequantized weights")
                    if group == "w13":
                        # Checkpoint rows alternate gate/up; PackedExperts consumers split in halves.
                        dense = torch.cat((dense[::2], dense[1::2]), dim=0)
                    packed = quantize(dense, seed=seed, device=device)
                    del dense
                    for role, (shape, dtype, _, _) in spec.items():
                        tensor = packed[role]
                        if tensor.shape != shape[1:] or tensor.dtype != dtype or tensor.device.type != "cpu":
                            raise ValueError(f"unexpected upstream {role} layout: "
                                             f"{tensor.shape}, {tensor.dtype}, {tensor.device}")
                        if role == "d_row":
                            check_row_scales(tensor, role)
                        tensors[f"{group}.{role}"][expert].copy_(tensor)
                except Exception as exc:
                    raise ValueError(f"{group} expert {expert}: {exc}") from exc
        stage_bank(path, tensors, metadata)
        return "packed", payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="unmodified checkpoint directory")
    parser.add_argument("--output-dir", "--output", type=Path, required=True, help="sidecar directory")
    parser.add_argument("--upstream", type=Path, required=True, help=f"HF-INT4-G16 Git checkout at {UPSTREAM_REV}")
    parser.add_argument("--layers", type=parse_layers, default="20-23", help="layer IDs/ranges (default: 20-23) or all")
    parser.add_argument("--device", choices=("cpu", "xpu"), default="cpu", help="device for the upstream quantizer")
    parser.add_argument("--cpu-threads", type=int, default=1, help="PyTorch CPU threads (default: 1)")
    args = parser.parse_args(argv)
    if DEPENDENCY_ERROR is not None:
        parser.error(f"requires PyTorch and safetensors: {DEPENDENCY_ERROR}")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")

    started = perf_counter()
    totals = {"packed": 0, "reused": 0}
    try:
        source = args.source.resolve(strict=True)
        output = args.output_dir.resolve()
        if output.is_relative_to(source):
            raise ValueError("--output-dir must be outside the source checkpoint directory")
        index = source / "model.safetensors.index.json"
        weight_map = json.loads(index.read_text())["weight_map"]
        if not isinstance(weight_map, dict):
            raise ValueError(f"invalid weight_map in {index}")
        torch.set_num_threads(args.cpu_threads)
        if args.device == "xpu" and not torch.xpu.is_available():
            raise RuntimeError("--device xpu requires an available PyTorch XPU device")
        seed, quantize = load_upstream(args.upstream)
        output.mkdir(parents=True, exist_ok=True)
        for layer in args.layers:
            source_format = "mxfp8" if layer >= 20 else "nvfp4"
            name = f"layer-{layer:02d}"
            layer_started = perf_counter()
            print(f"{name}: checking/packing {source_format} on {args.device}", flush=True)
            try:
                status, payload = pack_layer(source, weight_map, layer, source_format,
                                             output / f"{name}.safetensors", seed, quantize, args.device)
            except Exception as exc:
                raise RuntimeError(f"{name} ({source_format}) failed after "
                                   f"{perf_counter() - layer_started:.2f}s: {exc}") from exc
            totals[status] += payload
            print(f"{name}: {status} time_s={perf_counter() - layer_started:.2f} payload_bytes={payload}", flush=True)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted; completed layer files can be reused on restart", file=sys.stderr)
        return 130
    print(f"done: layers={len(args.layers)} time_s={perf_counter() - started:.2f} "
          f"packed_payload_bytes={totals['packed']} reused_payload_bytes={totals['reused']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

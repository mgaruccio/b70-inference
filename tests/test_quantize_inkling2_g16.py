"""CPU packer tests. Set INKLING_G16_UPSTREAM to the pinned checkout for CLI tests."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors.torch")
from scripts import quantize_inkling2_g16 as packer

SCRIPT = Path(packer.__file__).resolve()
EXPERTS, HIDDEN, INTERMEDIATE = 2, 256, 128
E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)


def test_mxfp8_exponents_and_subnormal_values():
    fp8 = torch.tensor([0x01, 0xB8] * 64, dtype=torch.uint8).view(torch.float8_e4m3fn)
    scales = torch.tensor([[125, 127, 128, 130]], dtype=torch.uint8)
    expected = torch.tensor([v * factor for factor in (0.25, 1., 2., 8.)
                             for v in [2. ** -9, -1.] * 16]).reshape(1, 128)
    torch.testing.assert_close(packer.dequantize_mxfp8(fp8[None], scales), expected, rtol=0, atol=0)


def test_nvfp4_nibble_order_and_scales():
    codes = torch.arange(16, dtype=torch.uint8)
    # Different low and high nibbles, including all signed codes and negative zero.
    packed = (codes | (codes.flip(0) << 4)).reshape(1, 16)
    scales = torch.tensor([[0.25, 2.]]).to(torch.float8_e4m3fn)
    outer = torch.tensor(0.314159265, dtype=torch.float64)
    expected = [E2M1[n] * (0.25 if i < 8 else 2.) * outer.item()
                for i in range(16) for n in (i, 15 - i)]
    torch.testing.assert_close(packer.dequantize_nvfp4(packed, scales, outer),
                               torch.tensor([expected]), rtol=0, atol=0)


def test_stage_does_not_overwrite_existing_file(tmp_path):
    path = tmp_path / "layer-20.safetensors"
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        packer.stage_bank(path, {"weight": torch.ones(1)}, {"format": "test"})
    assert path.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [path]


@pytest.fixture
def upstream():
    if not (checkout := os.getenv("INKLING_G16_UPSTREAM")):
        pytest.skip("set INKLING_G16_UPSTREAM to the pinned Git checkout")
    return Path(checkout)


def make_checkpoint(source, layers, bad_layer=None):
    """Write real safetensors (split weights and scale shards), plus a dense FP32 oracle."""
    source.mkdir()
    rng = torch.Generator().manual_seed(20261202)
    weights, scales, expected = {}, {}, {}
    for layer in layers:
        for group, n, k in (("w13", 2 * INTERMEDIATE, HIDDEN), ("w2", HIDDEN, INTERMEDIATE)):
            prefix = f"model.llm.layers.{layer}.mlp.experts.{group}_weight"
            if layer < 20:
                codes = torch.randint(256, (EXPERTS, n, k // 2), dtype=torch.uint8, generator=rng)
                scale = torch.rand(EXPERTS, n, k // 16, generator=rng).to(torch.float8_e4m3fn)
                amax = torch.tensor([0.741, 1.59])
                denom = torch.tensor([19.75 if group == "w13" else 15.3])
                scales[prefix + "_amax"] = amax
                scales[prefix + "_outer_scale_denominator"] = denom
                ids = ((codes.unsqueeze(-1) >> torch.tensor([0, 4])) & 15).long()
                dense = torch.tensor(E2M1, dtype=torch.float64)[ids].flatten(-2)
                dense *= scale.double().repeat_interleave(16, dim=-1)
                dense *= (amax.double() / denom.double())[:, None, None]
            else:
                codes = torch.randn(EXPERTS, n, k, generator=rng).to(torch.float8_e4m3fn)
                scale = torch.randint(118, 128, (EXPERTS, n, k // 32), dtype=torch.uint8, generator=rng)
                dense = codes.double() * (2. ** (scale.int() - 127)).repeat_interleave(32, dim=-1)
                if layer == bad_layer and group == "w2":
                    scale[1, 0, 0] = 255
            weights[prefix], scales[prefix + "_scale"] = codes, scale
            if group == "w13":
                order = [*range(0, n, 2), *range(1, n, 2)]
                dense = dense[:, order, :]
            expected[layer, group] = dense.float()
    weight_map = {}
    for name, tensors in (("weights.safetensors", weights), ("scales.safetensors", scales)):
        safetensors.save_file(tensors, source / name)
        weight_map.update(dict.fromkeys(tensors, name))
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return expected


def run_cli(upstream, source, output, *args):
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), "--upstream", str(upstream), "--source", str(source),
         "--output-dir", str(output), "--device", "cpu", "--cpu-threads", "1", *args],
        capture_output=True, text=True, timeout=90,
    )


def test_cli_mini_then_all24_with_link_reuse(tmp_path, upstream):
    source, mini, all24 = [tmp_path / name for name in ("source", "mini", "all24")]
    expected = make_checkpoint(source, range(24))
    original = {p.name: p.read_bytes() for p in source.iterdir()}

    run = run_cli(upstream, source, mini)
    assert run.returncode == 0, run.stderr
    assert "done: layers=4" in run.stdout
    assert sorted(p.name for p in mini.iterdir()) == [f"layer-{i}.safetensors" for i in range(20, 24)]
    all24.mkdir()
    for i in range(20, 24):
        name = f"layer-{i}.safetensors"
        if i % 2:
            (all24 / name).symlink_to(Path("..") / "mini" / name)
        else:
            os.link(mini / name, all24 / name)
    before = {p.name: (p.lstat().st_ino, p.stat().st_mtime_ns) for p in all24.iterdir()}

    run = run_cli(upstream, source, all24, "--layers", "all")
    assert run.returncode == 0, run.stderr
    assert "done: layers=24" in run.stdout
    assert run.stdout.count(": reused ") == 4
    assert run.stdout.count(": packed ") == 20
    assert sorted(p.name for p in all24.iterdir()) == [f"layer-{i:02d}.safetensors" for i in range(24)]
    assert before == {name: ((all24 / name).lstat().st_ino, (all24 / name).stat().st_mtime_ns) for name in before}
    assert original == {p.name: p.read_bytes() for p in source.iterdir()}

    seed, quantize = packer.load_upstream(upstream)
    for layer, source_format in ((0, "nvfp4"), (20, "mxfp8")):
        with packer.safe_open(all24 / f"layer-{layer:02d}.safetensors", framework="pt") as bank:
            assert bank.metadata() == {"format": "inkling2-hf-int4-g16/1", "layer_id": str(layer),
                                       "had_seed": str(seed), "source_format": source_format}
            assert set(bank.keys()) == {f"{g}.{r}" for g in ("w13", "w2") for r in ("q_pack", "u_pack", "d_row")}
            for group in ("w13", "w2"):
                for eid, weight in enumerate(expected[layer, group]):
                    for role, tensor in quantize(weight, seed=seed, device="cpu").items():
                        actual = bank.get_slice(f"{group}.{role}")[eid]
                        torch.testing.assert_close(actual, tensor, rtol=0, atol=0)


def test_cli_bad_scale_leaves_completed_layer_and_no_partial(tmp_path, upstream):
    source, output = tmp_path / "source", tmp_path / "output"
    make_checkpoint(source, (20, 21), bad_layer=21)
    run = run_cli(upstream, source, output, "--layers", "20-21")
    assert run.returncode == 1
    assert "layer-21 (mxfp8) failed" in run.stderr
    assert "w2 expert 1: MXFP8 UE8M0 scale contains reserved NaN code 255" in run.stderr
    assert sorted(p.name for p in output.iterdir()) == ["layer-20.safetensors"]
    run = run_cli(upstream, source, output, "--layers", "20")
    assert run.returncode == 0, run.stderr
    assert "layer-20: reused" in run.stdout

    # A structurally valid file with a non-finite row scale must not be reused or rewritten.
    path = output / "layer-20.safetensors"
    with packer.safe_open(path, framework="pt") as bank:
        metadata = bank.metadata()
        tensors = {name: bank.get_tensor(name).clone() for name in bank.keys()}
    tensors["w2.d_row"][0, 0] = torch.inf
    safetensors.save_file(tensors, path, metadata=metadata)
    bad = path.read_bytes()
    run = run_cli(upstream, source, output, "--layers", "20")
    assert run.returncode == 1
    assert "w2.d_row: row scales must be finite and positive" in run.stderr
    assert path.read_bytes() == bad

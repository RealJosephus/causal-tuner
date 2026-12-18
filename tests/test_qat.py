"""Check actual QAT numerics, LoRA-only optimizer steps and continuation."""

import copy
from dataclasses import replace
import random

import pytest
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from causal_tuner.arguments import parse_args
from causal_tuner.checkpointing.io import export_hf, read_manifest, restore_checkpoint, save_checkpoint
from causal_tuner.modeling.lora import Projection
from causal_tuner.modeling.model import Attention, CausalLM, Runtime
from causal_tuner.modeling.qat import QATProfile, _quantize, cache_read, sample_profile
from causal_tuner.modeling.rotary import rotary_values
from causal_tuner.training.engine import Trainer, make_optimizer
from conftest import batch


def test_cli_and_reproducible_profile_draws():
    base = ["--repo-id", "model", "--dataset-name", "data"]
    assert not parse_args(base).qat
    assert parse_args(base + ["--qat"]).qat
    with pytest.raises(SystemExit):
        parse_args(base + ["--qat", "--no-lora"])
    state = random.getstate()
    draws = [sample_profile(31, "first", i) for i in range(6000)]
    assert draws == [sample_profile(31, "first", i) for i in range(len(draws))]
    assert draws[:1000] != [sample_profile(31, "merged", i) for i in range(1000)]
    assert random.getstate() == state
    active = [p for p in draws if p is not None]
    assert 0 < len(active) < len(draws) // 10
    assert {(p.weight, p.activation) for p in active} == {
        ("q4_k", "none"), ("q4_k", "q8_k"), ("nvfp4", "nvfp4"),
        ("q8_0", "none"), ("q8_0", "q8_0"), ("int8", "int8"), ("fp8", "fp8")}
    for weight in ("q4_k", "nvfp4", "q8_0", "int8", "fp8"):
        assert {p.kv for p in active if p.weight == weight} == {"none", "q8_0", "q4_0"}
    assert {p.layout_seed is None for p in active if p.weight == "q4_k"} == {True, False}


def test_mixed_tensor_allocations_follow_the_profile(full_config):
    layer = CausalLM(full_config, Runtime(rank=2, attention="vanilla"), device="meta").model.layers[0]
    count = full_config.num_hidden_layers
    roles = {module.role for module in layer.modules() if isinstance(module, Projection)}
    assert roles == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    fixed = QATProfile("q4_k", "q8_k", "none")
    assert fixed.for_layer(0, count).formats_for("v_proj") == ("q6_k", "q8_k")
    assert fixed.for_layer(0, count).formats_for("q_proj") == ("q4_k", "q8_k")
    assert fixed.for_layer(count//8, count).formats_for("down_proj") == ("q4_k", "q8_k")
    mixed = QATProfile("q4_k", "q8_k", "none", layout_seed=63)
    def allocations():
        return [[mixed.for_layer(i, count).formats_for(role) for role in sorted(roles)] for i in range(count)]
    first = allocations()
    assert first == allocations()
    assert set(pair for layer_formats in first for pair in layer_formats) == {
        ("q4_k", "q8_k"), ("q6_k", "q8_k"), ("q8_0", "q8_0")}


def test_block_rounding_and_cache_ste():
    # Q4_0 uses a signed step, including when the first absolute maximum is positive.
    x = torch.tensor([[8., -8., 7.5, 0.5, -0.5], [-8., 8., 7.5, 0.5, -0.5]], requires_grad=True)
    q = cache_read(x, "q4_0")
    torch.testing.assert_close(q, torch.tensor([[8., -7., 7., 0., -1.], [-8., 7., 7., 1., 0.]]))
    q.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    x8 = torch.tensor([[127., -127., -2.5, .5, -.5]])
    torch.testing.assert_close(cache_read(x8, "q8_0"), torch.tensor([[127., -127., -3., 1., -1.]]))
    fp4 = torch.tensor([[6., -6., 5., 3.5, 2.5, 1.75, .75, .25]])
    torch.testing.assert_close(_quantize(fp4, "nvfp4"), torch.tensor([[6., -6., 4., 4., 2., 2., 1., 0.]]))
    for kind in ("q4_0", "q4_k", "q6_k", "q8_k", "q8_0", "int8", "fp8", "nvfp4"):
        rows = torch.cat((torch.randn(3, 277), torch.zeros(1, 277)))
        result = _quantize(rows, kind)
        torch.testing.assert_close(result, torch.cat([_quantize(row, kind) for row in rows.split(1)]))
        assert result[-1].count_nonzero() == 0


@pytest.mark.parametrize("kv", ["q8_0", "q4_0"])
def test_cache_profile_reaches_attention_after_rope(tiny_config, monkeypatch, kv):
    import causal_tuner.modeling.model as modeling
    captured = []
    reference = modeling.dense_reference
    def capture(q, k, v, *args):
        captured.append((q, k, v))
        return reference(q, k, v, *args)
    monkeypatch.setattr(modeling, "dense_reference", capture)
    cfg = replace(tiny_config, hidden_size=48, num_attention_heads=6, num_key_value_heads=2,
                  head_dim=12, partial_rotary_factor=.75)
    module = Attention(cfg, Runtime(rank=3, attention="vanilla", compute_dtype=torch.float32), "cpu")
    x = torch.randn(1, 4, cfg.hidden_size)
    positions = torch.tensor([[0, 7, 61, 85]])
    cosine, sine = rotary_values(positions, cfg, x.dtype)
    for kind in ("none", kv):
        module(x, cosine, sine, torch.zeros_like(positions), [(0, 0, 4)], None,
               qat=QATProfile("q8_0", "none", kind))
    q, k, v = captured[0]
    assert q.shape == (*positions.shape, cfg.num_attention_heads, cfg.head_dim)
    assert k.shape == v.shape == (*positions.shape, cfg.num_key_value_heads, cfg.head_dim)
    actual_q, actual_k, actual_v = captured[1]
    torch.testing.assert_close(actual_q, q, rtol=0, atol=0)
    for actual, original in ((actual_k, k), (actual_v, v)):
        torch.testing.assert_close(actual, _quantize(original.detach(), kv), rtol=0, atol=0)
        assert not torch.equal(actual, original)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("weight,activation", [("q4_k", "q8_k"), ("q6_k", "none"), ("nvfp4", "nvfp4"),
                                               ("q8_0", "q8_0"), ("int8", "int8"), ("fp8", "fp8")])
def test_merged_projection_matches_dense_ste(device, weight, activation, tiny_config):
    layer = Projection(tiny_config.intermediate_size, 23, rank=4, bias=True, device=device,
                       compute_dtype=torch.float32, initializer_range=tiny_config.initializer_range)
    with torch.no_grad():
        layer.lora_B.normal_(std=.12)
    x = torch.randn(2, 3, tiny_config.intermediate_size, device=device, requires_grad=True)
    out = layer(x, qat=QATProfile(weight, activation, "none"))
    grad = torch.randn_like(out)
    got = torch.autograd.grad(out, (x, layer.lora_A, layer.lora_B), grad)
    merged = layer.weight.float() + layer.lora_B @ layer.lora_A
    wq = _quantize(merged.detach().to(layer.base_dtype), weight, weight=True, dtype=x.dtype)
    xq = _quantize(x.detach(), activation)
    expected = F.linear(xq + (x - x.detach()), wq + (merged - merged.detach()), layer.bias.float())
    wanted = torch.autograd.grad(expected, (x, layer.lora_A, layer.lora_B), grad)
    torch.testing.assert_close(out, expected)
    for actual, reference in zip(got, wanted):
        torch.testing.assert_close(actual, reference, rtol=3e-5, atol=3e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_qat_update_with_bf16_flash_attention(tiny_config, args, monkeypatch):
    pytest.importorskip("triton")
    pytest.importorskip("flash_attn")
    model = CausalLM(tiny_config, Runtime(rank=4, attention="flash_attention_2"), device="cuda")
    optimizer = make_optimizer(model, args)
    args.qat = True
    monkeypatch.setattr("causal_tuner.training.engine.sample_profile",
                        lambda *unused: QATProfile("nvfp4", "nvfp4", "q4_0"))
    data = batch([[2, 3, 4, 5, 6, 7]], segments=[[0, 0, 0, 1, 1, 1]])
    metrics = Trainer(model, optimizer, args, device="cuda").update([data], step=0, total_steps=2)
    assert metrics["qat"]["grad_norm"] > 0
    for name, parameter in model.named_parameters():
        if ".lora_" in name:
            assert optimizer.state[parameter]["step"] == 2
        else:
            assert parameter.grad is None


@pytest.mark.parametrize("overrides", [{}, dict(hidden_size=50, intermediate_size=79, num_hidden_layers=3,
                                               num_attention_heads=6, num_key_value_heads=2, head_dim=12,
                                               partial_rotary_factor=.75, vocab_size=113)], ids=["mqa", "gqa"])
def test_extra_update_replays_accumulation_and_preserves_export(args, tiny_config, tmp_path, monkeypatch, overrides):
    cfg = replace(tiny_config, **overrides)
    runtime = Runtime(rank=args.lora_rank, base_dtype=torch.float32, compute_dtype=torch.float32, attention="vanilla",
                      train_embed=True, train_head=True, group_size=2, mlp_tile=2, projection_tile=3)
    model = CausalLM(cfg, runtime)
    ordinary = copy.deepcopy(model)
    args.qat = True
    args.gradient_accumulation_steps = 2
    # Force disk spill on the sampled updates while leaving repacking untiled.
    args.microbatch_token_budget, args.data_buffer_budget_mib = 0, .001
    profile = QATProfile("q4_k", "q8_k", "q4_0", layout_seed=63)
    monkeypatch.setattr("causal_tuner.training.engine.sample_profile", lambda *unused: profile)
    normal_args = copy.copy(args)
    normal_args.qat = False
    optimizer = make_optimizer(model, args)
    trainer = Trainer(model, optimizer, args, device="cpu")
    control = Trainer(ordinary, make_optimizer(ordinary, normal_args), normal_args, device="cpu")
    data = [batch([[2, 3, 4, 5]], [[0., 2., 1., .5]]), batch([[6, 5, 4]])]
    result = trainer.update(iter(data), step=0, total_steps=3)
    normal = control.update(iter(data), step=0, total_steps=3)
    assert result["loss"] == normal["loss"]
    assert result["qat"]["kv"] == "q4_0"
    assert result["qat"]["layout"] == "mixed"
    for name, p in model.named_parameters():
        if ".lora_" in name:
            assert optimizer.state[p]["step"] == 2
        elif p.requires_grad:
            assert optimizer.state[p]["step"] == 1
            torch.testing.assert_close(p, ordinary.get_parameter(name), rtol=0, atol=0)
    replay = control._optimizer_update(iter(data), normal["learning_rate"], qat=profile)
    assert replay["loss"] == result["qat"]["loss"]
    for left, right in zip(model.parameters(), ordinary.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)

    resumed = copy.deepcopy(model)
    checkpoint = save_checkpoint(tmp_path, model, optimizer, step=1, cursor={"batch": 2},
                                 signature={}, scheduler={}, save_optimizer=True)
    other_optimizer = make_optimizer(resumed, args)
    step, cursor = restore_checkpoint(checkpoint, read_manifest(checkpoint), resumed, other_optimizer)
    assert step == 1 and cursor == {"batch": 2}
    trainer.update(iter(data), step=step, total_steps=3)
    Trainer(resumed, other_optimizer, args, device="cpu").update(iter(data), step=step, total_steps=3)
    for left, right in zip(model.parameters(), resumed.parameters()):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    export_hf(model, tmp_path/"merged", {})
    weights = load_file(tmp_path/"merged"/"model.safetensors")
    assert weights["lm_head.weight"].shape == (cfg.vocab_size, cfg.hidden_size)
    assert weights["model.layers.0.self_attn.q_proj.weight"].shape == (cfg.q_size, cfg.hidden_size)
    assert weights["model.layers.0.self_attn.o_proj.weight"].shape == (cfg.hidden_size, cfg.q_size)
    assert weights["model.layers.0.self_attn.k_proj.weight"].shape == (cfg.kv_size, cfg.hidden_size)
    proj = model.model.layers[0].self_attn.q_proj
    torch.testing.assert_close(weights["model.layers.0.self_attn.q_proj.weight"],
                               proj.weight + proj.lora_B @ proj.lora_A)
    assert all(t.is_floating_point() for t in weights.values())
    assert not any("lora" in k or "qat" in k for k in weights)

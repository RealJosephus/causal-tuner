"""Verify the checkpoint contract and native Qwen2 training numerics."""

from dataclasses import replace
import json

import pytest
import torch

from causal_tuner.checkpointing.io import export_hf
from causal_tuner.data.segments import prediction_targets
from causal_tuner.kernels.loss import projection_loss
from causal_tuner.modeling.config import ModelConfig
from causal_tuner.modeling.model import CausalLM, Runtime
from conftest import batch


def test_config_has_no_implicit_model_dimensions(tiny_config):
    raw = tiny_config.to_dict()
    for key in ("model_type", "vocab_size", "hidden_size", "num_key_value_heads", "head_dim",
                "max_position_embeddings", "pad_token_id", "eos_token_id", "initializer_range", "rope_parameters"):
        with pytest.raises(ValueError):
            ModelConfig.from_dict({k: v for k, v in raw.items() if k != key})
    for override in ({"model_type": "other"}, {"rope_parameters": {"rope_type": "default"}},
                     {"num_key_value_heads": 3}, {"tie_word_embeddings": True},
                     {"layer_types": ["sliding_attention"]}):
        with pytest.raises(ValueError):
            ModelConfig.from_dict({**raw, **override})
    for field in ("partial_rotary_factor", "rope_theta", "factor"):
        for value in (0, -1, float("nan")):
            with pytest.raises(ValueError):
                ModelConfig.from_dict({**raw, "rope_parameters": {**raw["rope_parameters"], field: value}})


def test_base_initialization_uses_config_without_rescaling_lora(tiny_config):
    def initialize(std):
        torch.manual_seed(19)
        config = ModelConfig.from_dict({**tiny_config.to_dict(), "initializer_range": std})
        return CausalLM(config, Runtime(rank=3, base_dtype=torch.float32))

    model, wider = initialize(.013), initialize(.026)
    assert not model.model.embed_tokens.weight[tiny_config.pad_token_id].count_nonzero()
    for name, parameter in model.named_parameters():
        scale = 2 if name.endswith(".weight") and "norm" not in name else 1
        torch.testing.assert_close(wider.get_parameter(name), parameter*scale, atol=0, rtol=0)


def test_tokenizer_uses_configured_ids_and_excludes_padding(tokenizer, tiny_config):
    size = len(tokenizer.get_vocab())
    assert size < tiny_config.vocab_size
    assert tokenizer.validate(tiny_config) == size
    assert tokenizer.validate(replace(tiny_config, vocab_size=size, eos_token_id=[2, 3])) == size
    for change in (dict(vocab_size=size-1), dict(pad_token_id=3), dict(eos_token_id=4)):
        with pytest.raises(ValueError, match="Tokenizer"):
            tokenizer.validate(replace(tiny_config, **change))


@pytest.mark.parametrize("heads,kv_heads", [(4, 1), (4, 2), (4, 4), (6, 2)])
def test_kv_groups_and_head_scale_roundtrip(tmp_path, tiny_config, heads, kv_heads):
    from causal_tuner.checkpointing.huggingface import load_weights
    cfg = replace(tiny_config, hidden_size=64, head_dim=16, num_attention_heads=heads, num_key_value_heads=kv_heads,
                  vocab_size=113, pad_token_id=4, eos_token_id=9, rope_theta=250000., rope_factor=2.,
                  partial_rotary_factor=.75)
    runtime = Runtime(rank=3, base_dtype=torch.float32, compute_dtype=torch.float32, attention="vanilla")
    model = CausalLM(cfg, runtime)
    counts = tuple(sum(p.numel() for p in model.parameters() if p.requires_grad == trainable)
                   for trainable in (False, True))
    assert counts == cfg.parameter_counts(runtime.rank)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.endswith(("lora_B", ".bias")):
                value.normal_(std=.03)
    dst = tmp_path/"merged"
    export_hf(model, dst, {"dtype": "bfloat16"})
    raw = json.loads((dst/"config.json").read_text())
    assert raw["dtype"] == "float32"
    assert ModelConfig.from_dict(raw) == cfg
    merged = CausalLM(ModelConfig.from_dict(raw), replace(runtime, rank=0), device="meta")
    load_weights(merged, dst, device="cpu")
    assert torch.equal(merged.lm_head.weight, model.lm_head.weight)
    data = batch([[3, 5, 6, 112, 9]])
    torch.testing.assert_close(merged.lm_head(merged(data)), model.lm_head(model(data)), atol=1e-6, rtol=1e-5)


def test_native_qwen2_full_weight_layout(full_config):
    transformers = pytest.importorskip("transformers", minversion="5.5.0")
    native = transformers.Qwen2Config.from_dict(full_config.to_dict())
    with torch.device("meta"):
        reference = transformers.Qwen2ForCausalLM(native)
        actual = CausalLM(full_config, Runtime(rank=0))
    assert {k: v.shape for k, v in actual.state_dict().items()} == {
        k: v.shape for k, v in reference.state_dict().items()}


@pytest.mark.parametrize("heads,kv_heads,fraction", [(4, 1, .5), (4, 2, .75), (6, 2, .75)])
def test_native_qwen2_logits_loss_and_gradients(tmp_path, tiny_config, full_config, heads, kv_heads, fraction):
    transformers = pytest.importorskip("transformers", minversion="5.5.0")
    cfg = replace(tiny_config, hidden_size=64, head_dim=16, num_attention_heads=heads, num_key_value_heads=kv_heads,
                  rope_theta=full_config.rope_theta, partial_rotary_factor=fraction)
    runtime = Runtime(rank=0, base_dtype=torch.float32, compute_dtype=torch.float32,
                      attention="vanilla", checkpoint=False)
    model = CausalLM(cfg, runtime)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.endswith(".bias"):
                value.normal_(std=.05)
    dst = tmp_path/"model"
    export_hf(model, dst, {})
    reference = transformers.AutoModelForCausalLM.from_pretrained(
        dst, local_files_only=True, trust_remote_code=False, attn_implementation="eager")
    assert type(reference).__name__ == "Qwen2ForCausalLM"
    data = batch([[3, 5, 6, 10, 2], [4, 8, 31, 96, 7]])
    data["position_ids"] = torch.tensor([[0, 1, 2, 3, 4], [0, 39, 753, 150000, cfg.max_position_embeddings-1]])
    expected = reference(input_ids=data["input_ids"], position_ids=data["position_ids"],
                         attention_mask=data["attention_mask"], labels=data["input_ids"], use_cache=False)
    hidden = model(data)
    torch.testing.assert_close(model.lm_head(hidden), expected.logits, atol=2e-6, rtol=1e-5)
    targets, weights = prediction_targets(data)
    loss = projection_loss(hidden, model.lm_head.weight, targets, weights, token_budget=3,
                           compute_dtype=torch.float32)/weights.sum()
    torch.testing.assert_close(loss, expected.loss, atol=1e-6, rtol=1e-6)
    loss.backward()
    expected.loss.backward()
    assert model.state_dict().keys() == reference.state_dict().keys()
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter.grad, reference.get_parameter(name).grad, atol=2e-6, rtol=2e-5,
                                   msg=lambda reason: f"{name}: {reason}")

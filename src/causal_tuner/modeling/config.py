"""Qwen2 configuration with proportional rotary embeddings."""

from dataclasses import MISSING, asdict, dataclass, fields
from importlib.resources import files
import json
import math


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    partial_rotary_factor: float
    rope_theta: float
    rms_norm_eps: float
    max_position_embeddings: int
    pad_token_id: int
    eos_token_id: int | list[int]
    initializer_range: float
    rope_factor: float = 1.0
    attention_dropout: float = 0.0
    hidden_act: str = "silu"
    tie_word_embeddings: bool = False
    sliding_window: int | None = None
    use_sliding_window: bool = False

    def __post_init__(self):
        for key in ("hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers",
                    "num_attention_heads", "num_key_value_heads", "head_dim", "max_position_embeddings"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if (self.head_dim % 2 or type(self.partial_rotary_factor) not in (int, float)
                or not 0 < self.partial_rotary_factor <= 1 or not self.rotary_dim):
            raise ValueError("Proportional RoPE requires even head_dim and at least one active pair")
        if (self.sliding_window is not None or self.use_sliding_window or self.tie_word_embeddings
                or self.attention_dropout != 0 or self.hidden_act != "silu"):
            raise ValueError("Unsupported architecture settings")
        for key in ("rope_theta", "rope_factor", "rms_norm_eps", "initializer_range"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not self.eos_ids or any(type(i) is not int or not 0 <= i < self.vocab_size
                                   for i in (self.pad_token_id, *self.eos_ids)):
            raise ValueError("Special token IDs must index the vocabulary")

    @property
    def eos_ids(self):
        return tuple(self.eos_token_id) if isinstance(self.eos_token_id, list) else (self.eos_token_id,)

    @property
    def q_size(self):
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self):
        return self.num_key_value_heads * self.head_dim

    @property
    def rotary_dim(self):
        return 2 * int(self.head_dim * self.partial_rotary_factor // 2)

    @classmethod
    def from_dict(cls, raw):
        if raw.get("model_type") != "qwen2":
            raise ValueError("Expected a Qwen2 checkpoint")
        if (not raw.get("attention_bias", True) or raw.get("quantization_config")
                or any(kind != "full_attention" for kind in (raw.get("layer_types") or []))):
            raise ValueError("Expected floating-point Qwen2 weights with full attention and Q/K/V biases")
        rope = raw.get("rope_parameters")
        if (not isinstance(rope, dict) or rope.get("rope_type") != "proportional"
                or "rope_theta" not in rope or "partial_rotary_factor" not in rope):
            raise ValueError("Expected proportional rope_parameters with rope_theta and partial_rotary_factor")
        values = {f.name: raw[f.name] for f in fields(cls) if f.name in raw}
        values.update(rope_theta=rope["rope_theta"], partial_rotary_factor=rope["partial_rotary_factor"],
                      rope_factor=rope.get("factor", 1.0))
        missing = [f.name for f in fields(cls) if f.default is MISSING and f.name not in values]
        if missing:
            raise ValueError(f"Missing Qwen2 configuration fields: {missing}")
        return cls(**values)

    def to_dict(self):
        values = asdict(self)
        values["rope_parameters"] = {"rope_type": "proportional", "rope_theta": values.pop("rope_theta"),
                                     "partial_rotary_factor": values.pop("partial_rotary_factor")}
        if values.pop("rope_factor") != 1.0:
            values["rope_parameters"]["factor"] = self.rope_factor
        return {"model_type": "qwen2", "architectures": ["Qwen2ForCausalLM"], **values}

    def parameter_counts(self, rank):
        h, i, q, kv = self.hidden_size, self.intermediate_size, self.q_size, self.kv_size
        decoder = 2*(q+kv)*h + 3*i*h + q + 2*kv + 2*h
        base = self.num_hidden_layers * decoder + 2*self.vocab_size*h + h
        adapters = self.num_hidden_layers * rank * (7*h + 2*q + 3*i + 2*kv)
        return base, adapters


def smoke_config():
    """Small synthetic fixture for smoke tests and bounded MLP probes."""
    return ModelConfig.from_dict(json.loads(files("causal_tuner").joinpath("smoke_config.json").read_text("utf-8")))

from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass
class ModelConfig:
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    vocab_size: int = 248320

    # Full attention
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    attn_output_gate: bool = True

    # Linear attention (GatedDeltaNet)
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4

    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512

    # RoPE
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    max_position_embeddings: int = 262144

    # Norm
    rms_norm_eps: float = 1e-6

    # Layer types
    layer_types: list[str] = field(default_factory=lambda: [
        "linear_attention", "linear_attention", "linear_attention", "full_attention",
    ] * 10)

    # Tokenizer
    eos_token_id: int = 248044

    # Paths (set at runtime)
    expert_store_path: str = ""
    non_expert_weights_path: str = ""

    @property
    def key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def num_linear_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "linear_attention")

    @property
    def num_full_attn_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "full_attention")

    @classmethod
    def from_hf_config(cls, path: str | Path) -> "ModelConfig":
        with open(path) as f:
            raw = json.load(f)
        tc = raw.get("text_config", raw)
        rope = tc.get("rope_parameters", {})
        return cls(
            hidden_size=tc["hidden_size"],
            num_hidden_layers=tc["num_hidden_layers"],
            vocab_size=tc["vocab_size"],
            num_attention_heads=tc["num_attention_heads"],
            num_key_value_heads=tc["num_key_value_heads"],
            head_dim=tc["head_dim"],
            attn_output_gate=tc.get("attn_output_gate", True),
            linear_num_key_heads=tc["linear_num_key_heads"],
            linear_num_value_heads=tc["linear_num_value_heads"],
            linear_key_head_dim=tc["linear_key_head_dim"],
            linear_value_head_dim=tc["linear_value_head_dim"],
            linear_conv_kernel_dim=tc["linear_conv_kernel_dim"],
            num_experts=tc["num_experts"],
            num_experts_per_tok=tc["num_experts_per_tok"],
            moe_intermediate_size=tc["moe_intermediate_size"],
            shared_expert_intermediate_size=tc["shared_expert_intermediate_size"],
            rope_theta=rope.get("rope_theta", 10_000_000.0),
            partial_rotary_factor=rope.get("partial_rotary_factor", 0.25),
            max_position_embeddings=tc.get("max_position_embeddings", 262144),
            rms_norm_eps=tc.get("rms_norm_eps", 1e-6),
            layer_types=tc["layer_types"],
            eos_token_id=tc.get("eos_token_id", 248044),
        )

"""Mixture of Experts with SSD-backed expert loading."""

import mlx.core as mx
import mlx.nn as nn

from ..config import ModelConfig
from ..expert_store import ExpertData, ExpertStore


class SharedExpertMLP(nn.Module):
    """Always-resident shared expert (small, stays in memory)."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.shared_expert_intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.shared_expert_intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.shared_expert_intermediate_size, config.hidden_size, bias=False
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def expert_forward(x: mx.array, expert: ExpertData) -> mx.array:
    """Run a single expert's FFN using quantized matmul.

    x: (B, hidden_size)
    """
    # gate_up: (B, fused_intermediate)
    gate_up = mx.quantized_matmul(
        x, expert.gate_up_w, expert.gate_up_scales, expert.gate_up_biases,
        transpose=True, group_size=64, bits=4,
    )
    gate, up = mx.split(gate_up, 2, axis=-1)
    h = nn.silu(gate) * up  # (B, intermediate)

    # down: (B, hidden_size)
    return mx.quantized_matmul(
        h, expert.down_w, expert.down_scales, expert.down_biases,
        transpose=True, group_size=64, bits=4,
    )


class MoELayer(nn.Module):
    """MoE layer with top-K routing and SSD expert offloading."""

    def __init__(self, config: ModelConfig, layer_idx: int, expert_store: ExpertStore):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.expert_store = expert_store
        self.num_experts_per_tok = config.num_experts_per_tok

        # Router: projects hidden_size -> num_experts for softmax routing
        self.router = nn.Linear(config.hidden_size, config.num_experts, bias=False)

        # Shared expert (always resident in memory)
        self.shared_expert = SharedExpertMLP(config)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        """Forward pass.

        x: (B, T, hidden_size), typically B=1, T=1 for generation
        """
        B, T, D = x.shape
        x_flat = x.reshape(B * T, D)  # (N, hidden_size) where N = B*T

        # Shared expert (applied to all tokens)
        shared_out = self.shared_expert(x_flat)  # (N, hidden_size)
        shared_gate = mx.sigmoid(self.shared_expert_gate(x_flat))  # (N, 1)
        shared_out = shared_out * shared_gate

        # Routing
        router_logits = self.router(x_flat)  # (N, num_experts)
        routing_weights = mx.softmax(router_logits, axis=-1)

        # Top-K selection
        top_k_indices = mx.argpartition(-routing_weights, kth=self.num_experts_per_tok, axis=-1)
        top_k_indices = top_k_indices[:, :self.num_experts_per_tok]  # (N, K)

        # Gather top-K weights and renormalize
        top_k_weights = mx.take_along_axis(routing_weights, top_k_indices, axis=-1)
        top_k_weights = top_k_weights / mx.sum(top_k_weights, axis=-1, keepdims=True)

        # For single-token inference (N=1), load and compute experts
        # Evaluate to get concrete indices for SSD loading
        mx.eval(top_k_indices, top_k_weights)

        expert_ids = top_k_indices[0].tolist()  # list of K ints
        expert_weights_list = top_k_weights[0]  # (K,)

        # Load expert data from SSD (parallel pread)
        expert_data = self.expert_store.load_experts(self.layer_idx, expert_ids)

        # Compute weighted sum of expert outputs
        result = mx.zeros_like(x_flat)
        for i, ed in enumerate(expert_data):
            out = expert_forward(x_flat, ed)  # (N, hidden_size)
            result = result + out * expert_weights_list[i]

        return (result + shared_out).reshape(B, T, D)

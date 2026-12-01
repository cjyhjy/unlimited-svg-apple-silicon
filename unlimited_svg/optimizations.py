"""Independently selectable decode optimizations and baseline ablations for MLX."""

import mlx.core as mx
import mlx.nn as nn


class ConcatenatingCache:
    """Reference append-by-concatenation for comparison with the block-growing KV store."""

    def __init__(self):
        self.keys = self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        if self.keys is not None:
            keys = mx.concatenate([self.keys, keys], axis=2)
            values = mx.concatenate([self.values, values], axis=2)
        self.keys, self.values = keys, values
        self.offset = keys.shape[2]
        return keys, values


@mx.compile
def fused_glu(gate, up):
    return nn.silu(gate) * up


def apply(model, compile_glu=False, simple_moe=False):
    # The grouped prefill and ordinary decode share weights. Swapping the callable
    # preserves the module tree, quantized weights and serialization format.
    for layer in model.language.layers[1:]:
        block = layer.mlp.switch_mlp
        block.use_sorted = not simple_moe
        if compile_glu:
            block.activation = fused_glu

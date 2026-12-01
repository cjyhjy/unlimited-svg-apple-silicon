import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn
from unlimited_svg.native import strict_load
from unlimited_svg.vendor.config import LanguageConfig
from unlimited_svg.vendor.language import DeepseekV2Attention, KVCache


def test_strict_weights():
    model = nn.Linear(3, 2, bias=False)
    with pytest.raises(ValueError, match="Missing"):
        strict_load(model, {"incorrect": mx.zeros((2, 3))})
    with pytest.raises(ValueError, match="weight"):
        strict_load(model, {"weight": mx.zeros((3, 2))})


def test_cache_matches_full_attention_at_growth_boundary():
    mx.random.seed(1)
    cfg = LanguageConfig(hidden_size=16, num_attention_heads=2, num_key_value_heads=2)
    attn = DeepseekV2Attention(cfg)
    x = mx.random.normal((1, 11, 16))
    full = attn(x, mask="causal")
    from unlimited_svg.optimizations import ConcatenatingCache

    def incremental(cache):
        prefill = attn(x[:, :6], mask="causal", cache=cache)
        pieces = [prefill] + [attn(x[:, i : i + 1], cache=cache) for i in range(6, 11)]
        assert cache.offset == 11
        return mx.concatenate(pieces, axis=1)

    grown = KVCache(step=4)
    simple = ConcatenatingCache()
    result = incremental(grown)
    reference = incremental(simple)
    # Same-shaped decode operations must agree exactly across cache implementations.
    assert mx.array_equal(grown.keys[:, :, :11], simple.keys).item()
    assert mx.array_equal(grown.values[:, :, :11], simple.values).item()
    assert mx.array_equal(result, reference).item()
    # Whole-prompt GEMM and one-token GEMV can round differently on Metal.
    assert mx.allclose(result, full, atol=0.001, rtol=0.001).item()


@pytest.mark.parametrize("n", [1, 65])
def test_expert_router_and_gather_against_explicit_experts(n):
    from unlimited_svg.vendor.language import DeepseekV2MoE

    mx.random.seed(23)
    cfg = LanguageConfig(
        hidden_size=16,
        moe_intermediate_size=8,
        n_routed_experts=8,
        n_shared_experts=0,
        num_experts_per_tok=3,
    )
    moe = DeepseekV2MoE(cfg)
    moe.gate.weight = mx.random.normal((8, 16)).astype(mx.bfloat16)
    for layer in (
        moe.switch_mlp.gate_proj,
        moe.switch_mlp.up_proj,
        moe.switch_mlp.down_proj,
    ):
        layer.weight = (0.12 * mx.random.normal(layer.weight.shape)).astype(mx.bfloat16)
    x = mx.random.normal((1, n, 16)).astype(mx.bfloat16)
    flat = x[0]
    indices, weights = moe.gate(flat)
    assert mx.all(weights.sum(-1) < 1).item()
    explicit = []
    for expert in range(8):
        block = moe.switch_mlp
        gate = flat @ block.gate_proj.weight[expert].T
        up = flat @ block.up_proj.weight[expert].T
        value = (nn.silu(gate) * up) @ block.down_proj.weight[expert].T
        coeff = mx.where(indices == expert, weights, 0).sum(-1, keepdims=True)
        explicit.append(coeff * value)
    ref = mx.stack(explicit).sum(0)
    assert mx.allclose(moe(x)[0].astype(mx.float32), ref, rtol=0.05, atol=0.012).item()

"""Device-portable entry into the reviewed official vision and decoder modules."""

import hashlib
import importlib
import json
import os
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors.torch import load_file
from transformers.cache_utils import DynamicCache
from .common import SHARD, VISION_TOKENS

REVIEWED = {
    "configuration_deepseek_v2": "6ab21f29a4722e26fa28c8e0d4277591689a598df17cf6c712330e8f62b3fc7c",
    "conversation": "ec7b6ce89bcda643de1f43269ffa66a7b2e65dc3ed30e427958f776546b4ba03",
    "deepencoder": "0ae2fb6d1e5ae8cf100fc32f854830acd08c821a0a1f23a94a76588c222ddcf2",
    "modeling_deepseekv2": "fb290a754c1d7723114597a1b8f3401f5c10e07e0d8cfe590a91b707dd576597",
    "modeling_unlimitedsvg": "70441ac5ab818a2f0f20b310f82b928939e26dc32d0d2c3a4d1a7c1b8b3f2911",
}


def official_module(root, device="cpu"):
    for name, digest in REVIEWED.items():
        if hashlib.sha256((root / (name + ".py")).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unreviewed model code: {name}")
    package = types.ModuleType("_unlimited_svg_reviewed_" + device)
    package.__path__ = [str(root.resolve())]
    sys.modules[package.__name__] = package
    return importlib.import_module(package.__name__ + ".modeling_unlimitedsvg")


def device_name(name):
    if name == "auto":
        return (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    return name


def cubic_axis(n, m, device):
    # Antialiased Pillow cubic filter used by torch for 2x position-table upsampling.
    centers = (torch.arange(m, device=device, dtype=torch.float32) + 0.5) * n / m - 0.5
    dist = (centers[:, None] - torch.arange(n, device=device)).abs()
    kernel = torch.where(
        dist < 1,
        (1.5 * dist - 2.5) * dist.square() + 1,
        torch.where(dist < 2, ((-0.5 * dist + 2.5) * dist - 4) * dist + 2, 0),
    )
    return kernel / kernel.sum(-1, keepdim=True)


def resize_positions(x, h):
    _, n, _, c = x.shape
    weights = cubic_axis(n, h, x.device)
    tmp = torch.matmul(weights, x.float().reshape(n, n * c)).reshape(h, n, c)
    return torch.matmul(weights, tmp).reshape(1, h, h, c).to(x.dtype)


def chunked_sam_attention(module, x, rel_fn):
    b, h, w, c = x.shape
    heads = module.num_heads
    q, k, v = (
        module.qkv(x).reshape(b, h * w, 3, heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    )
    rh, rw = rel_fn(
        q.reshape(b * heads, h * w, -1),
        module.rel_pos_h,
        module.rel_pos_w,
        (h, w),
        (h, w),
    )
    rh = rh.reshape(b, heads, h * w, h, 1)
    rw = rw.reshape(b, heads, h * w, 1, w)
    chunks = []
    for start in range(0, h * w, 256):
        end = min(start + 256, h * w)
        bias = (rh[:, :, start:end] + rw[:, :, start:end]).reshape(
            b, heads, end - start, h * w
        )
        chunks.append(
            F.scaled_dot_product_attention(
                q[:, :, start:end].contiguous(),
                k.contiguous(),
                v.contiguous(),
                attn_mask=bias,
            )
        )
    return module.proj(torch.cat(chunks, 2).transpose(1, 2).reshape(b, h, w, c))


class TorchModel:
    def __init__(self, root, device, precision):
        root = Path(root)
        self.device = device_name(device)
        self.dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }[precision]
        if self.device == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise ValueError("Run with PYTORCH_ENABLE_MPS_FALLBACK=0 to measure MPS")
        module = official_module(root, self.device)
        self.forward_language = module.DeepseekV2Model.forward
        cfg = module.UnlimitedSVGConfig.from_dict(
            json.loads((root / "config.json").read_text())
        )
        cfg._attn_implementation = "eager"
        with init_empty_weights(include_buffers=False):
            model = module.UnlimitedSVGForCausalLM(cfg)
        weights = load_file(str(root / SHARD))
        file_map = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        if file_map.keys() != weights.keys() or set(file_map.values()) != {SHARD}:
            raise ValueError("Official index does not match the parameter shard")
        expected = dict(model.named_parameters())
        if set(expected) != set(weights):
            raise ValueError(
                f"Official parameter mismatch: {sorted(set(expected) ^ set(weights))}"
            )
        for key, tensor in weights.items():
            if tensor.shape != expected[key].shape:
                raise ValueError(f"Shape mismatch: {key}")
            if tensor.dtype != torch.bfloat16:
                raise ValueError(f"Unexpected source dtype for {key}: {tensor.dtype}")
        # This deterministic registered buffer is absent from Baidu's parameter-only file.
        weights["model.vision_model.embeddings.position_ids"] = (
            model.model.vision_model.embeddings.position_ids
        )
        model.load_state_dict(weights, strict=True, assign=True)
        self.model = model.eval().to(device=self.device, dtype=self.dtype)
        self.core = model.model
        encoder = sys.modules[module.__package__ + ".deepencoder"]
        if self.device == "mps":
            encoder.get_abs_pos_sam = lambda table, h: resize_positions(table, h)

            def clip_positions(table, length):
                n = int((table.shape[1] - 1) ** 0.5)
                resized = resize_positions(
                    table[:, 1:].reshape(1, n, n, -1), int(length**0.5)
                )
                return torch.cat([table[:, :1], resized.flatten(1, 2)], 1)

            encoder.get_abs_pos = clip_positions
        if self.device in ("mps", "cpu"):
            for block in self.core.sam_model.blocks:
                if block.window_size == 0:

                    def attn(mod, x):
                        return chunked_sam_attention(
                            mod, x, encoder.add_decomposed_rel_pos
                        )

                    block.attn.forward = types.MethodType(attn, block.attn)
        self.cache = None

    def sync(self):
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()

    def encode(self, pixels):
        x = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(self.device, self.dtype)
        sam = self.core.sam_model(x)
        clip = self.core.vision_model(x, sam)[:, 1:]
        fused = self.core.projector(
            torch.cat([clip, sam.flatten(2).transpose(1, 2)], -1)
        )
        rows = torch.cat(
            [fused.reshape(32, 32, 1280), self.core.image_newline.expand(32, 1, 1280)],
            1,
        )
        return torch.cat([rows.reshape(-1, 1280), self.core.view_seperator[None]])

    def logits(self, emb):
        res = self.forward_language(
            self.core,
            inputs_embeds=emb,
            past_key_values=self.cache,
            use_cache=True,
            return_dict=True,
        )
        self.cache = res.past_key_values
        return self.model.lm_head(res.last_hidden_state[:, -1])

    def prefill(self, ids, features):
        self.cache = DynamicCache()
        emb = self.core.embed_tokens(torch.tensor([ids], device=self.device))
        return self.logits(
            torch.cat([emb[:, :1], features[None], emb[:, 1 + VISION_TOKENS :]], 1)
        )

    def step(self, token):
        return self.logits(self.core.embed_tokens(token.reshape(1, 1)))

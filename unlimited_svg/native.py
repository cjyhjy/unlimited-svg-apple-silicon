"""Single-image global inference with MLX-VLM SAM and CLIP components."""

import json
from dataclasses import fields
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from .common import VISION_TOKENS, SHARD
from .vendor.sam import SAMEncoder
from .vendor.vision import VisionModel
from .vendor.language import DeepseekV2LanguageModel, SwitchLinear
from .vendor.config import LanguageConfig, VisionConfig


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg["architectures"][0] != "UnlimitedSVGForCausalLM":
            raise ValueError("Expected official Unlimited-SVG architecture")
        text = cfg["language_config"]
        spec = LanguageConfig(
            **{f.name: text[f.name] for f in fields(LanguageConfig) if f.name in text}
        )
        projector = cfg["projector_config"]
        if (
            spec != LanguageConfig()
            or cfg["tile_tag"] != "2D"
            or cfg["global_view_pos"] != "head"
            or (
                projector["projector_type"],
                projector["input_dim"],
                projector["n_embed"],
            )
            != ("linear", 2048, 1280)
            or cfg["vision_config"]["model_name"] != "deeplip_b_l"
        ):
            raise ValueError("Unsupported checkpoint configuration")
        self.language = DeepseekV2LanguageModel(spec)
        self.sam_model = SAMEncoder()
        self.vision_model = VisionModel(VisionConfig())
        self.projector = nn.Linear(2048, 1280)
        self.image_newline = mx.zeros((1280,))
        self.view_seperator = mx.zeros((1280,))
        self.lm_head = nn.Linear(1280, 129280, bias=False)

    def encode(self, x):
        sam = self.sam_model(x)
        clip = self.vision_model(x, sam)[:, 1:]
        fused = self.projector(
            mx.concatenate([clip, sam.reshape(1, 1024, 1024)], axis=-1)
        )
        rows = mx.concatenate(
            [
                fused.reshape(32, 32, 1280),
                mx.broadcast_to(self.image_newline, (32, 1, 1280)),
            ],
            axis=1,
        )
        return mx.concatenate(
            [rows.reshape(-1, 1280), self.view_seperator[None]], axis=0
        )

    def prefill(self, ids, features, cache):
        if features.shape != (VISION_TOKENS, 1280):
            raise ValueError(f"Unexpected vision features {features.shape}")
        emb = self.language.embed_tokens(ids)
        emb = mx.concatenate(
            [emb[:, :1], features[None], emb[:, VISION_TOKENS + 1 :]], axis=1
        )
        hidden = self.language(inputs_embeds=emb, cache=cache)
        return self.lm_head(hidden[:, -1])

    def step(self, token, cache):
        return self.lm_head(
            self.language(input_ids=token.reshape(1, 1), cache=cache)[:, -1]
        )


def from_official(weights):
    converted = {}
    for layer in range(1, 12):
        prefix = f"model.layers.{layer}.mlp."
        for projection in ("gate_proj", "up_proj", "down_proj"):
            tensors = [
                weights.pop(f"{prefix}experts.{i}.{projection}.weight")
                for i in range(64)
            ]
            converted[f"language.layers.{layer}.mlp.switch_mlp.{projection}.weight"] = (
                mx.stack(tensors)
            )
    for key, value in weights.items():
        target = key.removeprefix("model.")
        if target.startswith(("layers.", "embed_tokens.", "norm.")):
            target = "language." + target
        target = target.replace("projector.layers.", "projector.")
        if value.ndim == 4 and key.endswith(".weight"):
            value = value.transpose(0, 2, 3, 1)
        if target in converted:
            raise ValueError(f"Duplicate weight {target}")
        converted[target] = value
    return converted


def quantize(model, precision):
    def eligible(path, module):
        if precision == "int4-experts":
            return isinstance(module, SwitchLinear)
        return (path.startswith("language.") or path == "lm_head") and isinstance(
            module, (nn.Linear, nn.Embedding, SwitchLinear)
        )

    bits = 8 if precision == "int8" else 4
    nn.quantize(model, bits=bits, group_size=64, class_predicate=eligible)


def strict_load(model, weights):
    expected = dict(tree_flatten(model.parameters()))
    if expected.keys() != weights.keys():
        raise ValueError(
            f"Missing {sorted(expected.keys() - weights.keys())}, unexpected {sorted(weights.keys() - expected.keys())}"
        )
    for key, value in weights.items():
        if value.shape != expected[key].shape:
            raise ValueError(f"{key}: {value.shape} != {expected[key].shape}")
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())


def load(root, precision="bf16"):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    model = Model(cfg)
    fmt = cfg.get("unlimited_svg_format")
    if precision not in ("bf16", "fp16", "int8", "int4", "int4-experts"):
        raise ValueError(precision)
    dtype = mx.float16 if precision == "fp16" else mx.bfloat16
    if fmt:
        if fmt != {"version": 1, "precision": precision}:
            raise ValueError(f"Checkpoint precision mismatch: {fmt}")
        weights = mx.load(str(root / "model.safetensors"))
        if precision.startswith("int"):
            quantize(model, precision)
        for key, arr in weights.items():
            if precision in ("bf16", "fp16"):
                expected_dtype = dtype
            elif (
                key.endswith(".weight")
                and key.removesuffix(".weight") + ".scales" in weights
            ):
                expected_dtype = mx.uint32
            else:
                expected_dtype = mx.bfloat16
            if arr.dtype != expected_dtype:
                raise ValueError(
                    f"{key}: checkpoint dtype {arr.dtype}, expected {expected_dtype}"
                )
        strict_load(model, weights)
    else:
        weights = mx.load(str(root / SHARD))
        index = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        if weights.keys() != index.keys() or set(index.values()) != {SHARD}:
            raise ValueError("Official index does not match shard")
        if any(t.dtype != mx.bfloat16 for t in weights.values()):
            raise ValueError("Expected BF16 official tensors")
        weights = from_official(weights)
        strict_load(model, {k: v.astype(dtype) for k, v in weights.items()})
        if precision.startswith("int"):
            quantize(model, precision)
            mx.eval(model.parameters())
    return model, dtype

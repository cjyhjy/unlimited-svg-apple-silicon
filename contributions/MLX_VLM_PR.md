# Add Unlimited-SVG global-view defaults and official router precision

Builds on [#2868](https://github.com/Neywa-Labs/mlx-vlm/pull/2868). Target base for this draft is c6a0d788bea9091ca30579c5a23584ddfcd62746.

The released SVG checkpoint lists two architectures and uses the generic DeepSeek-VL2 model type. This patch recognizes the SVG architecture first, reuses the DeepSeek-OCR network and selects a processor with 2048 global input and cropping disabled. Transparent pixels are composited onto white before the generic RGB conversion. The default plain request is `<image> SVG:`. The SVG router projects in FP32 and the weighted expert sum is cast back to the activation dtype before addition of the shared experts.

### Local checks

The dedicated tests exercise architecture precedence, original OCR routing, alpha compositing and the FP32 gate against an explicit reference projection. With the original local snapshot, the normal processor entry returned the SVG class, a 2048×2048 global image, 1057 image slots and the full 1060-token prefix ending in [125430, 28]. Twelve selected upstream regression tests passed on an M5 Pro. The standard mlx_vlm.load(strict=True, trust_remote_code=False) and generate entry points emitted a complete geometry SVG, using 138 generation tokens. It parsed and rendered successfully, scoring 0.9983 full-canvas RGB similarity against the 2048-padded input. The same file retokenizes to 137 SVG tokens. scripts/upstream_check.py reproduces the check.

The architectural overlap with #2868 is intentional. Maintainers can incorporate these SVG-specific changes after review of that prerequisite. Local draft for contributor review.

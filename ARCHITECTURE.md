# Unlimited-SVG on Apple Silicon

## Revisions and prior work

| Source | Revision | Role |
|---|---|---|
| baidu/Unlimited-SVG GitHub | 7dca319d1a34bf09476d76dbb88163508fcc9793 | Official 2048 global-view Hugging Face and vLLM examples |
| baidu/Unlimited-SVG HF | b639846504cd82058351bd2db65da17c4a848b6c | 3,336,106,240 BF16 parameters, 6,672,547,088-byte safetensors file |
| MLX-VLM | c745aa70655fdac34307a6b7471787bd5038a376 | DeepSeek-OCR SAM, CLIP, Metal bicubic kernel |
| vanch007/mlx-unlimited-svg | db94d803e1373349d6c5b1c86a2dff5e4dbcff7b | MIT decoder, grouped expert matmul and KV implementation |
| Anionex/unlimited-svg-mlx | 6ddc7a2a2b278732706503e57b4477a90cd05ecd | Existing independent MLX-VLM engine and Q8 comparison |

GitHub API searches for Unlimited-SVG on 2026-12-01 found Baidu issues #2 and #4 and performance PRs #1 and #3. MLX-VLM PR #2868 was open on the pinned base and covers recognition of the original model type, final prompt token, CLIP epsilon and 2048 SAM memory. Three public Apple implementations were visible. Their timing claims do not enter our machine results. [Baidu](https://github.com/baidu/Unlimited-SVG) · [MLX-VLM PR](https://github.com/Neywa-Labs/mlx-vlm/pull/2868) · [Anionex](https://github.com/Anionex/unlimited-svg-mlx) · [fish2lab](https://github.com/fish2lab/unlimited-svg-mlx) · [vanch007](https://github.com/vanch007/mlx-unlimited-svg)

Baidu issue #2 discusses the approach's benefits; #4 is deployment feedback. PR #1 targets SAM attention memory and PyTorch/Triton dispatch. PR #3 adds fused MoE, split-K attention, static KV and CUDA graphs, and reports CUDA measurements for the project's logo on a laptop RTX 4060 using NF4. The benchmark includes a separately labeled, same-image Apple comparison. [Issue #2](https://github.com/baidu/Unlimited-SVG/issues/2) · [Issue #4](https://github.com/baidu/Unlimited-SVG/issues/4) · [PR #1](https://github.com/baidu/Unlimited-SVG/pull/1) · [PR #3](https://github.com/baidu/Unlimited-SVG/pull/3)

## Forward pass

1. Apply EXIF orientation, composite transparency onto white and bicubic-pad onto a 2048² RGB canvas with value 127. Map channels with mean/std 0.5. The checkpoint's 1024 candidate resolution is a training/configuration value. The released SVG example explicitly sets both sizes to 2048 and disables crops.
2. SAM ViT-B uses 16² patches, a 128×128 grid, 12 blocks of width 768 and 12 heads. Four blocks (2/5/8/11) attend globally. The remainder use 14² windows with padding/unpartition. Resize the absolute table from 64² in FP32 with antialiased bicubic filtering. Resize relative tables from length 127 to 255 linearly. Query-dependent height/width biases precede SDPA. Global query chunks attend to every key.
3. The neck and two stride-2 convolutions yield 32×32×1024. CLIP-L consumes this SAM output as its patches. It adds a class token and a resized 16² position grid, then runs 24 blocks, 16 heads and QuickGELU. The checkpoint contains the CLIP pixel patch convolution even though this path supplies SAM patches. It is loaded and shape-checked.
4. Drop CLS, concatenate CLIP first and flattened SAM second. Project 2048→1280 with bias. Append the learned row delimiter to each of 32 rows and the learned view separator at the end. The official key spells it view_seperator.
5. Use the HF tokenizer JSON directly. The complete plain prompt is [0] + 1057 copies of 128815 + [125430, 28]. There are 1060 prompt positions. Replace only the 1057 placeholders.
6. The decoder has 12 layers at width 1280. Layer 0 uses a 6848-unit SwiGLU. Layers 1–11 route to 6 of 64 experts (width 896), plus two shared experts in a single 1792-wide MLP. The gate and weighted sum run in FP32. Selected probabilities retain their original softmax mass. Cast the sum back to the activation type before the residual.
7. Use Llama full causal MHA, 10 Q and KV heads of width 128, ordinary non-interleaved RoPE at base 10000 and RMSNorm epsilon 1e-6. Cache every layer's K and V after rotary application to K. BF16/FP16 logical KV growth is 61,440 bytes per context token at batch 1. At 31,060 positions it is about 1.78 GiB plus block rounding.
8. Greedy argmax, repetition penalty 1, no n-gram restrictions, EOS id 1. The CLI can finish on the official lowercase closing tag and parses the same first SVG match as Baidu. Token exhaustion preserves the raw stream. Stress mode records continuation past EOS/closure separately.

## OCR comparisons

All 2710 names and all 2710 shapes matched both official OCR files, using actual safetensors headers. Both OCR tokenizer JSON files shared a hash different from SVG. DeepEncoder source was byte-identical across all three revisions. DeepSeek-OCR config caps positions at 8192. Unlimited-OCR config adds sliding-window settings of 128 and its own attention handling for long/multiple pages. SVG config caps at 32768 with full attention. The OCR Mac repos are informative for device placement and scatter behavior. The SVG runtime uses its own tokenizer and reference prompt. The code checks the official index before conversion. See benchmarks/research/shape_comparison.json and scripts/audit.py. [DeepSeek-OCR](https://github.com/deepseek-ai/DeepSeek-OCR) · [Unlimited-OCR](https://github.com/baidu/Unlimited-OCR) · [MPS background](https://github.com/Konsn666/unlimited-ocr-mac) · [OCR MLX](https://github.com/shubhxho/Unlimited-OCR-mlx)

## Source review and loaders

The official local Python snapshot has five modules. The OCR annotation/save helper contains eval on output text, its optional SAM checkpoint loader calls torch.load, and infer changes global initialization methods and creates output directories. Neither backend invokes these paths. The native process imports no HF model code. The PyTorch backend checks all five reviewed source hashes before local import, constructs from config under empty weights, validates all named parameters and assigns safetensors strictly. Only the analytic 257-position CLIP buffer is regenerated. Model tensors and source code remain in ignored directories.

The native conversion packs each contiguous set of 64 same-projection expert weights, remaps the decoder namespace and transposes six convolution kernels OIHW→OHWI. Every destination module is shape-checked before strict assignment. The native package includes the reusable MLX-VLM components and their MIT license, with query-chunked SAM and scoped bicubic code. The independent decoder source and license are identified above. This keeps the inference environment independent of PyTorch, CUDA and HF dynamic imports.

## MPS execution

The MPS entry builds image and decoder embeddings directly, retaining official learned layers and decoding policy. It avoids .cuda(), CUDA autocast and the official broadcast masked scatter. Antialiased table interpolation uses separable FP32 Metal matrix products, validated against torch CPU bicubic. Global SAM query slices bound intermediate allocations. PyTorch's official MoE reference copies expert counts to CPU for host dispatch at every MoE layer. Expert projections execute on the selected device. PIL/tokenizing, host dispatch and file/render I/O use CPU. The benchmark rejects automatic MPS fallback.

## Input parity on the reviewed release

The local Hugging Face tokenizer produced the same 1060 input IDs. All eight canonical input tensors matched the official flatten, pad and torchvision normalization pixel for pixel in FP32, including the non-square cases. Reproduce with `.venv-mps/bin/python scripts/parity_inputs.py` from the project root. The check exercises the reviewed official transform on CPU. [Raw comparison](benchmarks/research/preprocess_parity.json)

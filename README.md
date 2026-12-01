# Unlimited-SVG on Apple Silicon

Generate editable SVG locally from a raster image using Baidu's released 3.34B-parameter checkpoint. The MLX path runs the vision encoder, MoE decoder and KV cache on Metal. The separate PyTorch entry supports MPS, CPU and CUDA. The project uses the official 2048² global view, tokenizer, plain prompt and greedy decoding.

[中文指南](README.zh-CN.md) · [Measured results](BENCHMARK.md) · [Architecture, sources and code review](ARCHITECTURE.md) · [Local contribution drafts](contributions/README.md)

[Download BF16 weights](https://huggingface.co/cjyhjy/Unlimited-SVG-MLX-BF16)

![Eight inputs and their locally generated SVGs](benchmarks/comparison.jpg)

[Open the astronaut SVG](benchmarks/outputs/mlx-bf16/natural.svg) · 278 vector paths, generated locally on an Apple M5 Pro.

Use BF16 as the general-purpose default. The converted BF16 checkpoint with `--pipeline --cache-mib 512` delivered 184.3 decode tokens/s at 8.57 GiB peak process memory; all eight token streams matched the published-checkpoint path. On the eight original M5 Pro fixtures, INT8 with `--pipeline --cache-mib 512` rendered 8/8 valid SVGs, delivered a median 299.9 decode tokens/s, and peaked at 6.01 GiB process physical footprint. All eight token streams matched ordinary INT8 exactly. BF16 rendered 8/8 at 171.3 tokens/s. On the separate upstream logo, BF16 completed in 11.78 seconds and 1,934 tokens. INT8 exhausted 30,000 tokens in 205.36 seconds without a closing SVG tag. For bilingual labels and quantitative charts, inspect the actual rendering; the benchmark includes OCR and per-color line coverage.

## Install and run MLX

Tested on macOS 26.5.1, Apple M5 Pro, 48 GiB, ARM64 Python 3.11.16. Run commands from the repository root. Allow about 7 GB for the official checkpoint, another 7 GB while assembling a resumable download, and additional space for optional conversions.

```sh
uv venv --python 3.11 .venv-native
uv pip install --python .venv-native/bin/python -r requirements-mlx.txt
.venv-native/bin/python scripts/fetch.py
.venv-native/bin/python scripts/fetch_weights.py
.venv-native/bin/python -m unlimited_svg.run benchmarks/fixtures/geometry.png \
  --device mlx --precision bf16 --pipeline --cache-mib 512 --out runs/first --stream
```

Open `runs/first/geometry/output.svg`. Alongside it are the raw text, token IDs, rendered PNG and timing/validity JSON. Each invocation uses a fresh output path. Direct source loading performs strict conversion in memory. The native interpreter needs neither PyTorch nor CUDA. Transparent input is composited onto white before aspect-preserving gray padding. Output uses the padded square canvas coordinates.


To use the preconverted checkpoint, run the following after installing the native requirements:

```sh
.venv-native/bin/hf download cjyhjy/Unlimited-SVG-MLX-BF16 --local-dir models/hub-bf16
.venv-native/bin/python -m unlimited_svg.run benchmarks/reference/logo.png \
  --model models/hub-bf16 --device mlx --precision bf16 --pipeline --cache-mib 512 --out runs/hub-logo
```

## Convert once and reload

```sh
.venv-native/bin/python -m unlimited_svg.convert models/official models/native-bf16 --precision bf16
.venv-native/bin/python -m unlimited_svg.run benchmarks/fixtures/logo.png \
  --model models/native-bf16 --device mlx --precision bf16 --pipeline --cache-mib 512 --out runs/logo
```

For the measured INT8 profile:

```sh
.venv-native/bin/python -m unlimited_svg.convert models/official models/native-int8 --precision int8
.venv-native/bin/python -m unlimited_svg.run benchmarks/fixtures/text.png \
  --model models/native-int8 --precision int8 --pipeline --cache-mib 512 --out runs/q8-text
```

Use a fresh destination and match the precision on reload. Available native formats are bf16, fp16, int8, int4 and int4-experts. Quantization covers decoder projections, expert matrices, token embeddings and output head in groups of 64. Vision, projector and router remain full precision. Conversion checks names and shapes and performs a strict reload before exposing the destination.

## PyTorch devices

```sh
uv venv --python 3.11 .venv-mps
uv pip install --python .venv-mps/bin/python -r requirements-mps.txt
HF_HOME="$PWD/.cache/hf" PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-mps/bin/python \
  -m unlimited_svg.run benchmarks/fixtures/geometry.png --device mps --precision bf16 --out runs/torch-first
```

The entry also accepts cpu, cuda and auto (CUDA → MPS → CPU). MPS uses GPU matrix products for antialiased position-table interpolation and slices global SAM queries. The official MoE implementation transfers per-expert counts to the host. Consult the benchmark for the measured device paths and CUDA coverage.

## Reproduce the checks

```sh
.venv-native/bin/python -m pytest -q
SVG_INTEGRATION=1 .venv-native/bin/python -m pytest -q tests/test_integration.py
HF_HOME="$PWD/.cache/hf" .venv-mps/bin/python -m pytest -q
./scripts/benchmark.sh mlx bf16 runs/my-mlx-bf16
./scripts/benchmark.sh mps bf16 runs/my-mps-bf16
.venv-native/bin/python scripts/run_matrix.py long
```

The complete sequential experiment driver is `.venv-native/bin/python scripts/validation.py precision quantization optimization mixed profile profile-bf16 long long-natural mps cpu verification`. Existing per-image results are reused by the matrix driver. Use `scripts/benchmark.sh` with a new directory for fresh timings. A capped incomplete generation is retained in raw.txt and labeled in metrics.json. Stress continuation explicitly bypasses model stop conditions to measure capacity. All eight distributable PNGs and generation sources are under benchmarks/. For reference shape comparisons, run scripts/fetch.py --references followed by scripts/audit.py.

## License and scope

MIT. Vendored components retain their respective notices in licenses/. Benchmark inputs have their own attribution in benchmarks/fixtures/LICENSE.md. Model weights are obtained from the pinned official Hugging Face repository and stay outside source control. The runtime supports the released single-image global-view checkpoint.

An additional `int4-experts` format quantizes only the 64 routed expert matrices per projection. It keeps the attention, output head, embeddings and shared experts in BF16. Ordinary INT4 yielded valid SVGs on 6/8 canonical fixtures. Expert-only INT4 recovered the photo and yielded 7/8. INT8 produced 8/8. The benchmark preserves invalid outputs as evidence. Ordinary CLI runs return a failing exit status if any SVG fails validation; use `--record-failures` when collecting a benchmark.

# Add a local PyTorch example for Apple Silicon, CPU and CUDA

Unlimited-SVG's released HF example calls CUDA explicitly. This patch adds a separate local entry point that preserves the released 2048 global view, the plain prompt, both learned image delimiters and greedy decoding. It uses the official SAM, CLIP, projector and language layers. The local loader verifies the five executable source files against the reviewed Hub revision and checks every parameter name and shape before assignment.

On MPS we compute antialiased positional interpolation with separable FP32 products and slice the global SAM query dimension so every query still attends to every key. The original MoE implementation dispatches expert counts through the CPU. Generic PyTorch MPS operator fallback was disabled for measurements.

### Local check

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python infer_portable.py ./model geometry.png --device mps --output result.svg
```

Apple M5 Pro, 48 GiB, macOS 26.5.1, torch 2.15.0, transformers 4.46.3. The portable engine produced a complete 137-token SVG for an original geometry input. XML parsing and raster rendering succeeded through the standalone entry point. The SVG matched the independently invoked MPS adapter byte for byte; full-canvas RGB similarity against its input was 0.9971. The pinned model-source digests are checked on every load. CUDA is exposed through device placement and has no local hardware result.

Related upstream work addressed CUDA runtime performance in PRs #1 and #3. This contribution focuses on portability. Local draft for contributor review.

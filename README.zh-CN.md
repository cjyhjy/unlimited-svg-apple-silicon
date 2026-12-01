# Unlimited-SVG 的 Apple Silicon 本地推理

输入一张位图，输出可编辑 SVG。原生后端在 Metal 上执行 SAM、CLIP、投影、MoE 和 KV 缓存。PyTorch 后端支持 MPS、CPU、CUDA 设备选择。实测平台为 Apple M5 Pro、48 GiB、macOS 26.5.1、ARM64 Python 3.11.16。

[真实基准](BENCHMARK.md) · [架构和远程代码审查](ARCHITECTURE.md) · [任务验收](TASKS.md) · [贡献草稿](contributions/README.md)

[下载 BF16 权重](https://huggingface.co/cjyhjy/Unlimited-SVG-MLX-BF16)

![八组原图与本机生成的 SVG](benchmarks/comparison.jpg)

[打开宇航员 SVG](benchmarks/outputs/mlx-bf16/natural.svg) · M5 Pro 本机生成，共 278 条矢量路径。

日常输入默认使用 BF16。转换后的 BF16 配合 `--pipeline --cache-mib 512`，解码中位数 184.3 token/s，进程统一内存峰值 8.57 GiB，八图输出与直接加载官方原版逐 token 完全相同。速度优先时可用 INT8 加 `--pipeline --cache-mib 512`。8/8 份 SVG 通过 XML 和渲染，解码中位数 299.9 token/s，进程统一内存峰值 6.01 GiB，八张的 token 流均与普通 INT8 完全相同。BF16 也通过 8/8，解码中位数 171.3 token/s。另测百度仓库原版 Logo，BF16 用 1,934 token、11.78 秒闭合，INT8 在 30,000 token、205.36 秒仍未闭合。遇到这类输入应使用 BF16。下方基准含中文回读与图表分色对照。

## 从图片生成 SVG

在项目根目录执行。下载使用固定官方版本，分段传输可恢复，最后验证 SHA-256。首次下载和重组共需约 14 GB。权重转换会另外占用空间。

```sh
uv venv --python 3.11 .venv-native
uv pip install --python .venv-native/bin/python -r requirements-mlx.txt
.venv-native/bin/python scripts/fetch.py
.venv-native/bin/python scripts/fetch_weights.py
.venv-native/bin/python -m unlimited_svg.run benchmarks/fixtures/geometry.png \
  --precision bf16 --device mlx --pipeline --cache-mib 512 --stream --out runs/first
```

结果在 `runs/first/geometry/`。output.svg 是通过 XML 检查的向量图，render.png 是实际渲染，raw.txt 保留原始生成，即使输出不完整也可检查。metrics.json 记录终止原因、内存、耗时和相似度。输出坐标对应带填充的方形画布。每次推理指定新的输出目录。

## 转换与精度

安装原生环境依赖后，可以直接下载已转换的 BF16 权重并运行：

```sh
.venv-native/bin/hf download cjyhjy/Unlimited-SVG-MLX-BF16 --local-dir models/hub-bf16
.venv-native/bin/python -m unlimited_svg.run benchmarks/reference/logo.png \
  --model models/hub-bf16 --device mlx --precision bf16 --pipeline --cache-mib 512 --out runs/hub-logo
```


推荐的完整精度配置可预先转换一次，后续直接加载：

```sh
.venv-native/bin/python -m unlimited_svg.convert models/official models/native-bf16 --precision bf16
.venv-native/bin/python -m unlimited_svg.run benchmarks/reference/logo.png \
  --model models/native-bf16 --precision bf16 --pipeline --cache-mib 512 --out runs/bf16-logo
```

速度优先的 INT8 配置：

```sh
.venv-native/bin/python -m unlimited_svg.convert models/official models/native-int8 --precision int8
.venv-native/bin/python -m unlimited_svg.run benchmarks/fixtures/logo.png \
  --model models/native-int8 --precision int8 --pipeline --cache-mib 512 --out runs/q8-logo
```

支持 bf16、fp16、int8、int4 和 int4-experts。载入原版权重时检查分片索引、名称、精度与形状，堆叠 64 路专家并转换卷积布局。写盘前后均严格检查。量化作用于解码器线性层、专家、词嵌入及输出头，视觉网络和路由保持完整精度。转换使用新目录。

## MPS 与 CPU

```sh
uv venv --python 3.11 .venv-mps
uv pip install --python .venv-mps/bin/python -r requirements-mps.txt
HF_HOME="$PWD/.cache/hf" PYTORCH_ENABLE_MPS_FALLBACK=0 .venv-mps/bin/python \
  -m unlimited_svg.run benchmarks/fixtures/geometry.png --device mps --precision bf16 --out runs/mps-first
```

将设备改为 cpu、cuda 或 auto 可以切换后端。MPS 使用已审查的官方模型层，图像与文本嵌入直接拼接。PIL、Tokenizer、官方 MoE 专家计数的主机调度都用 CPU。GPU 分配和进程统一内存分别记录。

## 复现

运行 `.venv-native/bin/python -m pytest -q` 执行单元测试。设置 SVG_INTEGRATION=1 运行真实权重的集成测试。运行 `scripts/benchmark.sh mlx bf16 runs/repeat` 测八类输入，改用 mps 可测另一后端。完整实验入口为 `.venv-native/bin/python scripts/validation.py precision quantization optimization mixed profile profile-bf16 long long-natural mps cpu verification`，每一阶段串行使用 GPU。额外的 30K 压力测试会显式忽略 EOS 和 SVG 闭合，指标单列。原图内容区与整张灰边画布分别计分。

源码使用 MIT 许可证。第三方源码声明见 licenses/。原始测试图、SwiftUI 界面渲染及 NASA 照片的来源见 benchmarks/fixtures/LICENSE.md。

额外提供 int4-experts，仅将各层路由专家矩阵压到 4 bit，保留注意力、嵌入、共享专家及输出头的 BF16。普通 CLI 会在 SVG 验证失败时返回非零状态并保留原始文本。基准可用 --record-failures 保留每个失败案例并完成整套测量。

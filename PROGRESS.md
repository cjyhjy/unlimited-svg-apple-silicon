# 2026-12-01 本地工作记录

- GitHub 官方代码固定到 7dca319d1a34bf09476d76dbb88163508fcc9793，HF 固定到 b639846504cd82058351bd2db65da17c4a848b6c。已下载模型代码并进行静态检查。权重采用可续传分段并验证 LFS SHA-256。
- 新建两个 Python 3.11 ARM64 虚拟环境。MLX 和 Transformers 4.46.3 分开安装。
- 当前 MLX-VLM 主线是 c745aa70655fdac34307a6b7471787bd5038a376。已发现开放的 PR 2868 和三个第三方移植，查重后继续复用。
- 官方权重 6,672,547,088 字节，分段重组通过 LFS 摘要校验。八个输入就绪。浏览器禁止 file URL，本地界面样本改为直接渲染自制 SwiftUI 视图。
- 真实 MPS 与 MLX BF16 首份 2048 几何图均生成完整的 137-token SVG，完成 XML 和渲染。原始输出见 runs/{mps-probe,mlx-probe}/geometry，比较见 benchmarks/research/parity_geometry.json。关闭 MPS 算子自动回退，保留官方专家计数回主机。八类 MLX 正在测试。
- 整套精度检查同时保留整张灰边画布和去除输入 padding 的原图内容区指标。后者避免把透明边缘渲染到白底产生的颜色差误计成主体错误。
- MLX BF16 八类 8/8 XML、8/8 渲染。真实照片闭合于 14,215 token，10K 里程碑 70.76 s；MLX FP16 与 INT8 均已完成八类测试。
- 本机离线 OCR 在原图识别“图像与向量”，BF16 渲染识别为“图与量”。在复杂图表中，BF16 红线横向覆盖仅约 3%，说明单看 XML / 平均像素指标会高估保真度。
- INT4 复杂图表生成重复 XML 属性。保存原始失败，增加仅压缩路由专家、保留其它层 BF16 的恢复实验。两份上游补丁在各自固定基线的全新工作树执行 git apply --check 均通过。
- 普通 INT4 八图闭合 7/8、XML 和渲染 6/8。图表在 6845 token 闭合但第 21 行有重复属性，照片在 206.49 s 生成到 30000 token 后截断。INT8 八图全部通过，原图与 INT8 对应的中英文 OCR 读数相同。已保留失败文本及原始 token。
- 3 个 BF16 优化回归用例中，块增长 KV、编译 SwiGLU 和流水解码保持相同 token。取消专家分组会改变 greedy 输出，报告按独立对照记录。限制未使用的 MLX 缓存为 512 MiB 时，原照片 14,215 个 token 与 BF16 对照完全相同，单图进程峰值约 8.33 GiB。
- 首轮集成测试发现测试将整段 prefill 与逐 token 解码的浮点容差设得过紧，另有一个贡献测试分发脚本缺少 sys 导入。已补充同形状逐 token 缓存的精确对照并重跑，两份最初日志保留。
- 逐像素对照已完成。8/8 张与已审查的官方 HF torchvision 变换在 2048² FP32 完全相同，1060 个提示 ID 完全相同。仅专家 INT4 的自然照片在 24,832 token 正常闭合且可渲染，图表第 91 行标签不匹配，整套为 7/8。三个额外长度挑战独立于八图统计。
- MLX BF16 长度测试完成，原照片在第 14,215 个 token 闭合、14,216 个 EOS。显式继续到 30,000 的累计时间 259.76 s，1,024 / 4,096 / 10,000 为 6.61 / 24.74 / 66.48 s，进程峰值 8.95 GiB。额外的高细节拼图在 9321 token 闭合但有重复属性，保留原始错误。
- 优化 INT8 八图全部通过，299.9 token/s，生成合计 98.09 s，含加载、落盘和渲染 98.84 s。进程峰值 6.01 GiB，8/8 原始 token 与普通 INT8 相同。
- 两份上游补丁已从公共推理入口真机验证。百度 MPS 生成结果与独立后端逐字节相同；MLX-VLM 严格加载、禁止远程代码、实际生成 138 token。两份 XML 均可渲染，首轮 MLX-VLM 相关原有与新增测试 11 项通过，加入 FP32 路由回归后最终 12 项通过。见 benchmarks/research/upstream_validation.json。

## 可重放的命令

在项目根目录执行。验证驱动为各阶段取得同一个本地 GPU 锁，日志放在 runs/logs。评测通过参数记录失败项；每张图的 metrics.json 和 raw.txt 保留生成结果。

```sh
.venv-native/bin/python scripts/check_checkpoint.py
.venv-mps/bin/python scripts/parity_inputs.py
.venv-native/bin/python scripts/validation.py precision quantization optimization mixed profile profile-bf16
.venv-native/bin/python scripts/validation.py long long-natural mps cpu
.venv-native/bin/python scripts/validation.py contributions reference verification ocr
.venv-native/bin/python scripts/compare.py runs/mps-probe/geometry runs/mlx-probe/geometry
.venv-native/bin/python benchmarks/report.py
.venv-native/bin/python scripts/source_archive.py
uv build --offline --wheel --out-dir dist
```

源代码安装包从独立路径加载。wheel 有 23 个条目，CRC 检查通过，已实际读取 1060 个提示 ID，并用安装包将几何 SVG 渲染为 PNG。下载脚本用小型坏分块复现恢复过程，再用真实 6.67 GB 官方文件验证 SHA-256。

- MPS BF16 八图全部正常闭合、通过 XML 和渲染，解码中位数 62.0 token/s，八图生成合计 461.84 s，进程统一内存峰值 8.77 GiB。照片正常输出 15,795 token，用时 340.86 s。
- MPS BF16 从同一张照片连续解码到 30,000 token，累计 798.58 s。正常片段在 15,795 闭合，15,796 EOS。两种后端都在可用的 32,768 位置上下文内完成了真实容量测试。
- 最终项目测试以两个隔离环境运行。MLX 环境开启真实权重集成测试，12 通过、1 个缺失 torch 的后端测试模块跳过。PyTorch 环境 8 通过、3 跳过，包含未安装 MLX 的测试模块和两项仅适用于 MLX 的集成测试。
- 额外对照直接采用 CUDA 贡献者使用的百度 assets/logo.png。MLX BF16 在 1,934 token、11.78 s 正常闭合，INT8 在 30,000 token、205.36 s 截断。此样本独立于自制八图，改变了通用推荐，默认保留 BF16。
- 等配置 BF16 完成：转换后 BF16 加流水和 512 MiB 空闲缓存，8/8 逐 token 与直接载入官方权重一致。中位 184.3 token/s，进程峰值 8.57 GiB，八图合计生成 139.11 s。MPS BF16 对上游 Logo 也有效，1,959 token、35.43 s。
- CPU BF16 使用相同的官方网络生成可渲染的 137-token 几何图，188.88 s，其中视觉 168.15 s，解码 22.09 token/s，GPU 采样为 0。与 MLX 首个 token 同为 127993，前 64 个 token 相同。
- 八类核心用例、额外上游 Logo、长序列、消融与数值探针共保存 94 份逐图性能记录。发行验收重渲染 24 个 SVG，核验 16 组优化 token 摘要、两项 30K 容量记录及上游 Logo 的 INT8 截断原文。所有工作在本地完成，未发布权重、推送分支或提交 PR。

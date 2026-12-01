"""Collect completed runs, compute visual scores, and regenerate the benchmark report."""

import json
import hashlib
import sys
from pathlib import Path
from statistics import mean, median

from PIL import Image, ImageDraw, ImageFont
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.detail import details
from scripts.quality import content_box, quality
from unlimited_svg.common import prepare

RUNS = ROOT / "runs"
DEST = ROOT / "benchmarks"
primary = (
    "mlx-bf16",
    "profile-bf16",
    "mlx-fp16",
    "mps-bf16",
    "native-int8",
    "profile-int8",
    "native-int4",
    "native-int4-experts",
)
titles = {
    "mlx-bf16": "MLX BF16",
    "profile-bf16": "MLX BF16 流水 + 512 MiB",
    "mlx-fp16": "MLX FP16",
    "mps-bf16": "MPS BF16",
    "native-int8": "MLX INT8",
    "profile-int8": "MLX INT8 流水 + 512 MiB",
    "native-int4": "MLX INT4",
    "native-int4-experts": "MLX 仅专家 INT4",
}
cases = (
    "geometry",
    "logo",
    "text",
    "interface",
    "architecture",
    "flow",
    "chart",
    "natural",
)


def evidence():
    result = {}
    for file in sorted(RUNS.glob("*/*/metrics.json")):
        folder = file.parent
        run = folder.parent.name
        row = json.loads(file.read_text())
        row["token_ids_sha256"] = hashlib.sha256(
            (folder / "tokens.json").read_bytes()
        ).hexdigest()
        row["raw_text_sha256"] = hashlib.sha256(
            (folder / "raw.txt").read_bytes()
        ).hexdigest()
        svg = folder / "output.svg"
        if svg.exists():
            row["svg_sha256"] = hashlib.sha256(svg.read_bytes()).hexdigest()
        is_upstream = run.startswith("reference-")
        if is_upstream:
            source = DEST / "reference" / row["image"]
            if row["rendered"]:
                target = prepare(source).resize((512, 512), Image.Resampling.LANCZOS)
                with Image.open(folder / "render.png") as render:
                    diff = np.asarray(target, dtype=float) - np.asarray(
                        render.convert("RGB"), dtype=float
                    )
                error = float((diff**2).mean())
                row["psnr_rgb_512_db"] = (
                    float(10 * np.log10(255.0**2 / error)) if error else None
                )
                with Image.open(source) as original:
                    left, top, right, bottom = content_box(original)
                core_error = float((diff[top:bottom, left:right] ** 2).mean())
                row["content_psnr_db"] = (
                    float(10 * np.log10(255.0**2 / core_error)) if core_error else None
                )
        else:
            fixture_dir = "fixtures" if folder.name in cases else "long"
            source = DEST / fixture_dir / row["image"]
        row["input_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        if (
            (folder / "render.png").exists()
            and folder.name in cases
            and not is_upstream
        ):
            row.update(quality(folder))
            row.update(details(folder))
        result.setdefault(run, {})[folder.name] = row
    return result


def contact():
    sheet = Image.new("RGB", (960, 680), "#eff2f3")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for i, name in enumerate(cases):
        x, y = (i % 4) * 240, (i // 4) * 340
        d.text((x + 8, y + 7), name, fill="#15293b", font=font)
        for j, (p, label) in enumerate(
            [
                (DEST / "fixtures" / (name + ".png"), "Input"),
                (RUNS / "mlx-bf16" / name / "render.png", "BF16"),
            ]
        ):
            if not p.exists():
                continue
            im = Image.open(p).convert("RGB")
            if j == 1:
                with Image.open(DEST / "fixtures" / (name + ".png")) as orig:
                    im = im.resize((512, 512)).crop(content_box(orig))
            im.thumbnail((219, 130), Image.Resampling.LANCZOS)
            cell_y = y + 33 + j * 150
            d.rectangle((x + 5, cell_y, x + 232, cell_y + 142), fill="white")
            sheet.paste(im, (x + 120 - im.width // 2, cell_y + 69 - im.height // 2))
            d.text(
                (x + 9, cell_y + 122),
                label,
                font=ImageFont.load_default(size=12),
                fill="#536471",
            )
    sheet.save(DEST / "comparison.jpg", quality=91)


def detail_sheet():
    columns = [
        ("Input", None),
        ("MLX BF16", "mlx-bf16"),
        ("MPS BF16", "mps-bf16"),
        ("MLX INT8", "profile-int8"),
    ]
    names = ["text", "chart"]
    if any(
        not (RUNS / run / name / "render.png").exists()
        for _, run in columns
        if run
        for name in names
    ):
        return
    w, h = 350, 237
    sheet = Image.new("RGB", (w * len(columns), 42 + h * len(names)), "#edf1f3")
    draw = ImageDraw.Draw(sheet)
    for col, (label, run) in enumerate(columns):
        draw.text(
            (col * w + 12, 12),
            label,
            fill="#15293b",
            font=ImageFont.load_default(size=20),
        )
        for row, name in enumerate(names):
            with Image.open(DEST / "fixtures" / (name + ".png")) as source:
                img = source.convert("RGB")
                if run:
                    with Image.open(RUNS / run / name / "render.png") as raster:
                        img = (
                            raster.convert("RGB")
                            .resize((512, 512))
                            .crop(content_box(source))
                        )
            img.thumbnail((w - 10, h - 12), Image.Resampling.LANCZOS)
            sheet.paste(
                img,
                (col * w + (w - img.width) // 2, 42 + row * h + (h - img.height) // 2),
            )
    sheet.save(DEST / "text-chart-comparison.png")


def report():
    data = evidence()
    (DEST / "results.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    )
    lines = [
        "# M5 Pro 本机基准",
        "",
        "Apple M5 Pro，48 GiB，macOS 26.5.1，ARM64 Python 3.11.16。MLX 0.32.5，PyTorch 2.15.0。八类输入各一张，统一使用官方 2048²、1060 个前缀位置和贪心解码。相同任务之间串行占用 GPU。原始逐图记录保存在 [results.json](benchmarks/results.json)。",
        "",
        "## 八类样本",
        "",
        "|后端|已测|闭合 / XML / 渲染|加载 s|视觉中位 s|首 token 中位 s|Prefill 中位 tok/s|Decode 中位 tok/s|生成总时长 s|GPU 峰值 GiB¹|进程峰值 GiB²|主体 RGB / SSIM³|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    selected = list(data.get("profile-int8", {}).values())
    if len(selected) == 8 and all(r["rendered"] for r in selected):
        speed = median(r["decode_tps"] for r in selected)
        peak = max(r["process_lifetime_footprint_peak_bytes"] for r in selected) / 2**30
        bf_logo = data.get("reference-mlx-bf16", {}).get("logo", {})
        q8_logo = data.get("reference-mlx-int8", {}).get("logo", {})
        exception = ""
        if (
            bf_logo.get("rendered")
            and q8_logo.get("stop") == "limit"
            and not q8_logo.get("complete")
        ):
            exception = f"额外的百度 Logo 在 BF16 下 {bf_logo['generation_s']:.2f} s 闭合，INT8 到 {q8_logo['tokens']:,} token 未闭合。"
        lines[2:2] = [
            f"**通用默认采用 BF16，八类基本样例的速度优先配置为 INT8、流水解码、512 MiB 空闲缓存**。8/8 生成合法 SVG 并成功渲染，解码中位数 {speed:.1f} token/s，整个进程统一内存峰值 {peak:.2f} GiB。{exception}",
            "",
        ]
    for run in primary:
        rr = list(data.get(run, {}).values())
        if not rr:
            continue

        def med(k):
            return median(r[k] for r in rr)

        valid = [r for r in rr if r.get("block_ssim") is not None]
        rates = " / ".join(
            str(sum(r[k] for r in rr)) for k in ("complete", "xml_valid", "rendered")
        )
        gpu = (
            max(
                r["gpu_allocator_peak_bytes"] or r["gpu_sampled_peak_bytes"] for r in rr
            )
            / 2**30
        )
        mem = max(r.get("process_lifetime_footprint_peak_bytes", 0) for r in rr) / 2**30
        sim = (
            f"{mean(r['content_rgb_similarity'] for r in valid):.3f} / {mean(r['block_ssim'] for r in valid):.3f}"
            if valid
            else "—"
        )
        lines.append(
            f"|{titles[run]}|{len(rr)}/8|{rates}|{med('load_s'):.2f}|{med('vision_s'):.2f}|{med('ttft_s'):.2f}|{med('prefill_tps'):.0f}|{med('decode_tps'):.1f}|{sum(r['generation_s'] for r in rr):.1f}|{gpu:.2f}|{mem:.2f}|{sim}|"
        )
    lines += [
        "",
        "¹ MLX 使用分配器的活跃内存峰值；MPS 以 25 ms 采样 Metal driver 已分配内存，两者口径有别。",
        "² macOS proc_pid_rusage 的进程生命周期 physical footprint 高水位，包括归属该进程的统一内存。RSS 在 JSON 中另列。GPU 与进程两列不可相加。",
        "³ RGB 相似度为 1 减去 [0,1] RGB 平均绝对误差。主体区去掉输入的 letterbox 边缘。SSIM 使用 256² 亮度图、8² 不重叠窗口及标准常数。仅对成功渲染项计分。完整画布 RGB 分数也保留在 JSON。白底和稀疏线条可能使 RGB 分数偏高。",
        "",
        "加载时间受 OS 文件缓存影响。每个后端在一个进程中连续处理八张图；视觉、首 token 和解码分别计时。首 token 包含预处理、视觉和 prefill。生成总时长含完整 token 循环，不含加载、SVG 渲染和质量评价。",
    ]
    complete_runs = [run for run in primary if len(data.get(run, {})) == len(cases)]
    common = [
        name
        for name in cases
        if complete_runs
        and all(data[run][name].get("rendered") for run in complete_runs)
    ]
    if common:
        lines += [
            "",
            "所有配置都成功渲染的共同子集为 "
            + "、".join(common)
            + "。统一分母的主体区 SSIM 如下，失败图的数量仍计入上表。",
            "",
            "|配置|共同子集样本数|相同输入的平均 SSIM|",
            "|---|---:|---:|",
        ]
        for run in complete_runs:
            lines += [
                f"|{titles[run]}|{len(common)}|{mean(data[run][n]['block_ssim'] for n in common):.3f}|"
            ]
    lines += [
        "",
        "### 从输入到交付文件",
        "",
        "下表统计同时记录文件落盘和渲染计时的运行。首列从读入首张图前算起，只计一次模型加载。各图完整用时包含生成、写文件、XML 检查及光栅化，不含离线质量分析。",
        "",
        "|配置|成功落盘|含加载和逐图渲染的总用时 s|单图落盘中位 s|",
        "|---|---:|---:|---:|",
    ]
    for run in primary:
        rr = list(data.get(run, {}).values())
        if not rr or any(r.get("end_to_end_s") is None for r in rr):
            continue
        saved = [
            r["image_to_svg_file_s"] for r in rr if r["image_to_svg_file_s"] is not None
        ]
        if saved:
            lines.append(
                f"|{titles[run]}|{len(saved)}/{len(rr)}|{rr[0]['load_s'] + sum(r['end_to_end_s'] for r in rr):.2f}|{median(saved):.2f}|"
            )
    lines += [
        "",
        "### MLX BF16 逐图",
        "",
        "|输入|Token|生成 s|Decode tok/s|主体 RGB|SSIM|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in cases:
        r = data.get("mlx-bf16", {}).get(name)
        if r and r.get("rendered"):
            lines.append(
                f"|{name}|{r['tokens']}|{r['generation_s']:.2f}|{r['decode_tps']:.1f}|{r['content_rgb_similarity']:.3f}|{r['block_ssim']:.3f}|"
            )
    lines += [
        "",
        "![Eight original inputs and BF16 renders](benchmarks/comparison.jpg)",
        "",
        "### 官方参考与两后端对齐",
        "",
        "CUDA 硬件不可用。官方仓库展示案例动画，未提供本测试集的 CUDA 输出或逐 token 性能。MPS 使用已审查的官方 PyTorch 网络，禁用自动 CPU 算子回退；MoE 专家计数仍复制回主机。原生 MLX 独立环境在推理结束时确认未导入 torch。",
        "",
        "几何图的 1057×1280 视觉特征余弦为 0.99833，首步 logits 余弦为 0.99670，top-1 同为 127993。两后端各输出 137 token，前 64 个相同。原始坐标与颜色存在差异。见 [parity_geometry.json](benchmarks/research/parity_geometry.json)。",
    ]
    for run in ["cpu-bf16", "mps-fp16"]:
        r = data.get(run, {}).get("geometry")
        if r:
            lines += [
                "",
                f"{run} 几何实测：{r['tokens']} token，{r['generation_s']:.2f} s，{r['decode_tps']:.1f} tok/s。XML 有效 {r['xml_valid']}。",
            ]
    cpu_parity = DEST / "research/parity_cpu_geometry.json"
    if cpu_parity.exists():
        parity = json.loads(cpu_parity.read_text())
        lines += [
            "",
            f"官方网络在 CPU BF16 对同一几何图的视觉特征与原生 MLX 余弦为 {parity['features']['cosine']:.5f}，首步 logits 余弦为 {parity['logits']['cosine']:.5f}，贪心输出共同前缀为 {parity['common_prefix_tokens']} token。见 [CPU 对照](benchmarks/research/parity_cpu_geometry.json)。",
        ]
    preprocess = DEST / "research/preprocess_parity.json"
    if preprocess.exists():
        parity = json.loads(preprocess.read_text())
        errors = list(parity["max_abs_pixel_error"].values())
        lines += [
            "",
            f"对齐官方脚本的透明处理、2048² 填充与 HF torchvision 归一化：{len(errors)} 张输入逐像素最大绝对误差均为 {max(errors):g}。实际 HF Tokenizer 的 {parity['prompt_tokens_equal']} 个前缀 ID 逐个一致。",
        ]
    refs = [
        (name, data[name]["logo"])
        for name in sorted(data)
        if name.startswith("reference-")
    ]
    if refs:
        lines += [
            "",
            "### 同一张上游 Logo",
            "",
            "另取固定百度仓库的 assets/logo.png，独立于上表的自制 Logo。下表前三项由本机运行。最后两项来自贡献者公布的 RTX 4060 Laptop 8GB、NF4 测试。两套设备、量化方法及生成长度有差异。",
            "",
            "|来源和配置|输出 token|视觉 s|生成 s|报告的吞吐 tok/s|PSNR dB|XML / 渲染|",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for name, row in refs:
            lines.append(
                f"|本机 {name.removeprefix('reference-')}|{row['tokens']}|{row['vision_s']:.2f}|{row['generation_s']:.2f}|{row['decode_tps']:.1f}|{round(row['psnr_rgb_512_db'], 2) if row.get('psnr_rgb_512_db') is not None else '—'}|{row['xml_valid']} / {row['rendered']}|"
            )
        lines += [
            "|贡献者 CUDA NF4 原路径|未列|3.50|49.80|35.27|22.61|未列|",
            "|贡献者 CUDA NF4 Split-K|未列|约 0.9–1.6|12.84|173.57|23.30|未列|",
            "",
            "上游 Logo 原图为 2049×376。上表本机 PSNR 统计整个 512² 填充画布，原图主体只占中央 94 行。贡献者数据沿用其吞吐和 PSNR 定义。原始逐 token 序列和与本机同精度的 CUDA 运行数据未提供。[上游 PR #3 原始结果](https://github.com/baidu/Unlimited-SVG/pull/3)",
        ]
        core = [
            f"{name.removeprefix('reference-')} {row['content_psnr_db']:.2f} dB"
            for name, row in refs
            if row.get("content_psnr_db") is not None
        ]
        if core:
            lines += ["", "上游 Logo 主体区实测 PSNR 为 " + "、".join(core) + "。"]
    lines += [
        "",
        "## 长序列",
        "",
        "|场景|Token|终止|1,024 s|4,096 s|10,000 s|30,000 s|解码 tok/s|XML|",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for run, name, label in [
        ("mlx-bf16", "natural", "照片，正常终止"),
        ("long-gallery", "gallery", "高细节拼图，正常终止"),
        ("long-natural", "photo-mirror", "镜像照片，正常终止"),
        ("long-natural", "photo-contrast", "增强对比度照片，正常终止"),
        ("native-int4-experts", "natural", "仅量化专家的照片，正常终止"),
        ("long-capacity", "natural", "MLX 照片，强制容量测试"),
        ("mps-bf16", "natural", "MPS 照片，正常终止"),
        ("mps-long-capacity", "natural", "MPS 照片，强制容量测试"),
        ("native-int4", "natural", "MLX INT4 照片，正常终止"),
    ]:
        r = data.get(run, {}).get(name)
        if not r:
            continue
        t = [
            f"{r['milestones_s'][str(n)]:.1f}" if str(n) in r["milestones_s"] else "—"
            for n in (1024, 4096, 10000, 30000)
        ]
        lines.append(
            f"|{label}|{r['tokens']}|{r['stop']}|"
            + "|".join(t)
            + f"|{r['decode_tps']:.1f}|{r['xml_valid']}|"
        )
    lines += [
        "",
        "里程碑是从读入图片开始的累计时间。强制容量测试越过 EOS 和 SVG 闭合继续贪心生成，XML 指标只描述流中提取到的第一个 SVG。它单独计数。",
        "",
        "## 优化回归",
        "",
        "|配置|用例数|相同 token 流 / 对照|Prefill 中位 tok/s|Decode 中位 tok/s|总生成 s|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for run in (
        "ab-control",
        "ab-ungrouped",
        "ab-concat",
        "ab-compiled",
        "ab-pipeline",
        "ab-bounded",
    ):
        rows = data.get(run, {})
        if not rows:
            continue
        same = 0
        for n in rows:
            base = RUNS / "ab-control" / n / "tokens.json"
            if not base.exists():
                base = RUNS / "mlx-bf16" / n / "tokens.json"
            same += (
                base.exists()
                and (RUNS / run / n / "tokens.json").read_bytes() == base.read_bytes()
            )
        lines.append(
            f"|{run}|{len(rows)}|{same}/{len(rows)}|{median(r['prefill_tps'] for r in rows.values()):.0f}|{median(r['decode_tps'] for r in rows.values()):.1f}|{sum(r['generation_s'] for r in rows.values()):.2f}|"
        )
    lines += [
        "",
        "control 为默认的分组专家 prefill 和每 256 位置增长的 KV。ungrouped 去掉专家分组，concat 改为逐步连接 KV，compiled 编译专家 SwiGLU，pipeline 预发射下一解码步。前三幅为几何、中英文和复杂图表。bounded 仅在自然照片限制空闲 Metal 缓存为 512 MiB。每个配置保留原始 tokens，精确相等包含路径、坐标和文字。",
    ]
    profile = data.get("profile-int8", {})
    if profile:
        same = sum(
            (RUNS / "profile-int8" / n / "tokens.json").read_bytes()
            == (RUNS / "native-int8" / n / "tokens.json").read_bytes()
            for n in profile
        )
        lines += [
            "",
            f"INT8 使用流水解码和 512 MiB 空闲缓存上限后，{same}/{len(profile)} 张与普通 INT8 的 token 序列逐个相同。",
        ]
    profile_bf16 = data.get("profile-bf16", {})
    if profile_bf16:
        same = sum(
            (RUNS / "profile-bf16" / n / "tokens.json").read_bytes()
            == (RUNS / "mlx-bf16" / n / "tokens.json").read_bytes()
            for n in profile_bf16
        )
        lines += [
            "",
            f"相同的流水和缓存设置应用于转换后的 BF16 时，{same}/{len(profile_bf16)} 张与直接载入官方权重的 BF16 输出逐 token 相同。",
        ]
    weights = DEST / "research/converted_sizes.json"
    if weights.exists():
        lines += ["", "|转换精度|单权重文件字节|GiB|", "|---|---:|---:|"]
        for name, size in json.loads(weights.read_text()).items():
            lines.append(f"|{name}|{size:,}|{size / 2**30:.3f}|")
    lines += [
        "",
        "### 几何与曲线回归",
        "",
        "在 512² 原图坐标比较分色图层。框误差为四个边界的最大绝对像素差。曲线覆盖率比较绘图区内含该颜色像素的横坐标数量，接近零提示整条曲线缺失。",
        "",
        "|后端|矩形 IoU / 边界误差 px|圆形 IoU / 边界误差 px|红 / 绿 / 蓝曲线覆盖率|",
        "|---|---:|---:|---:|",
    ]
    for run in primary:
        g = data.get(run, {}).get("geometry", {})
        c = data.get(run, {}).get("chart", {})
        if "blue_iou" in g and "red_coverage_ratio" in c:
            lines.append(
                f"|{titles[run]}|{g['blue_iou']:.3f} / {g.get('blue_bbox_max_error_px', '—')}|{g['red_iou']:.3f} / {g.get('red_bbox_max_error_px', '—')}|"
                + " / ".join(
                    f"{c[k + '_coverage_ratio']:.2f}" for k in ("red", "green", "blue")
                )
                + "|"
            )
    ocrfile = DEST / "research/text_ocr.json"
    if ocrfile.exists():
        lines += [
            "",
            "### 渲染文字回读",
            "",
            "Apple Vision 离线中英文 OCR，包含以 path 描绘的文字。以同一个 OCR 在原图的读数作为参考。",
            "",
            "|配置|识别结果|",
            "|---|---|",
        ]
        for path, strings in json.loads(ocrfile.read_text()).items():
            lines += [f"|{path}|{' · '.join(strings)}|"]
    detail_sheet()
    if (DEST / "text-chart-comparison.png").exists():
        lines += [
            "",
            "![中英文文字与复杂图表的输入和三种后端输出](benchmarks/text-chart-comparison.png)",
        ]
    lines += [
        "",
        "## 复现",
        "",
        "请参阅 [中文安装与运行](README.zh-CN.md)。八类输入、分阶段脚本、逐图原始指标和对照图均可本地复现。",
    ]
    (ROOT / "BENCHMARK.md").write_text("\n".join(lines) + "\n")
    contact()
    for backend in ("mlx-bf16", "mps-bf16", "native-int8"):
        for name in cases:
            svg = RUNS / backend / name / "output.svg"
            if svg.exists():
                dest = DEST / "outputs" / backend
                dest.mkdir(parents=True, exist_ok=True)
                (dest / (name + ".svg")).write_bytes(svg.read_bytes())
    invalid = RUNS / "native-int4/chart/raw.txt"
    if invalid.exists():
        dest = DEST / "outputs" / "int4-chart-invalid.txt"
        dest.write_bytes(invalid.read_bytes())
    for target in ("baidu", "mlx-vlm"):
        svg = RUNS / "upstream" / (target + ".svg")
        if svg.exists():
            dest = DEST / "outputs/upstream"
            dest.mkdir(parents=True, exist_ok=True)
            (dest / svg.name).write_bytes(svg.read_bytes())
    for run, row in refs:
        folder = RUNS / run / "logo"
        dest = DEST / "outputs/upstream-logo"
        dest.mkdir(parents=True, exist_ok=True)
        suffix = ".svg" if row["xml_valid"] else "-raw.txt"
        source = folder / ("output.svg" if row["xml_valid"] else "raw.txt")
        (dest / (run.removeprefix("reference-") + suffix)).write_bytes(
            source.read_bytes()
        )


if __name__ == "__main__":
    report()

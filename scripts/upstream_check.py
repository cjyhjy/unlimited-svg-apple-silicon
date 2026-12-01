"""Smoke-test both local upstream patches through their public inference entry points."""

import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
env = dict(
    os.environ,
    HF_HOME=str(ROOT / ".cache/hf"),
    HF_HUB_OFFLINE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="0",
)
subprocess.run(
    [
        str(ROOT / ".venv-vlm/bin/python"),
        "-m",
        "pytest",
        "-q",
        "upstream/mlx-vlm-pr2868/mlx_vlm/tests/test_models.py",
        "upstream/mlx-vlm-pr2868/mlx_vlm/tests/test_unlimited_svg.py",
        "-k",
        "deepseek_ocr or routes_deepseekocr or unlimited_svg",
    ],
    env=env,
    check=True,
)
out = ROOT / "runs/upstream"
out.mkdir(parents=True, exist_ok=True)
work = tempfile.TemporaryDirectory(dir=out)
staging = Path(work.name)
subprocess.run(
    [
        str(ROOT / ".venv-mps/bin/python"),
        "upstream/Unlimited-SVG/infer_portable.py",
        "models/official",
        "benchmarks/fixtures/geometry.png",
        "--device",
        "mps",
        "--max-tokens",
        "2048",
        "--output",
        str(staging / "baidu.svg"),
    ],
    env=env,
    check=True,
)
code = """
from pathlib import Path
import os, json
from mlx_vlm import load, generate
from unlimited_svg.common import extract
model, proc = load("models/official", strict=True, trust_remote_code=False)
result = generate(model,proc,prompt="<image> SVG:",image=["benchmarks/fixtures/geometry.png"],
                  max_tokens=2048,temperature=0.0,verbose=False)
svg=extract(result.text)
if not svg: raise ValueError("Upstream failed to close the SVG")
out = Path(os.environ["SVG_UPSTREAM_RESULTS"])
(out / "mlx-vlm.svg").write_text(svg)
(out / "mlx-vlm.json").write_text(json.dumps({"processor": type(proc).__name__, "tokens": result.generation_tokens}))
print(type(proc).__name__, result.generation_tokens, "generated tokens")
"""
env["SVG_UPSTREAM_RESULTS"] = str(staging)
subprocess.run([str(ROOT / ".venv-vlm/bin/python"), "-c", code], env=env, check=True)
check = """
import os, json
from pathlib import Path
from unlimited_svg.common import extract, prompt
from unlimited_svg.run import render_score
folder = Path(os.environ["SVG_UPSTREAM_RESULTS"])
tokenizer, _ = prompt(Path("models/official"))
records = {}
for name in ("baidu", "mlx-vlm"):
    svg = extract((folder / (name + ".svg")).read_text())
    if svg is None: raise ValueError(name + " did not produce a complete SVG")
    score = render_score(svg, Path("benchmarks/fixtures/geometry.png"), folder / (name + ".png"))
    records[name] = {"xml_valid": True, "rendered": True, "full_canvas_rgb_similarity": score,
                     "svg_retokenized_length": len(tokenizer.encode(svg, add_special_tokens=False).ids)}
records["mlx-vlm"].update(json.loads((folder / "mlx-vlm.json").read_text()))
(folder / "validation.json").write_text(json.dumps(records, indent=2) + "\\n")
"""
subprocess.run(
    [str(ROOT / ".venv-native/bin/python"), "-c", check], env=env, check=True
)
for artifact in staging.iterdir():
    artifact.replace(out / artifact.name)
(ROOT / "benchmarks/research/upstream_validation.json").write_bytes(
    (out / "validation.json").read_bytes()
)
work.cleanup()

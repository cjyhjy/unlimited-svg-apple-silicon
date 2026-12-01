"""Opt in to the actual 6.7 GB checkpoint and Apple's GPU."""

import os
from pathlib import Path
import pytest
from unlimited_svg.common import prompt
from unlimited_svg.run import generate


@pytest.mark.skipif(
    os.getenv("SVG_INTEGRATION") != "1",
    reason="set SVG_INTEGRATION=1 for real Metal inference",
)
def test_real_geometry(tmp_path):
    from unlimited_svg.run import Native

    root = Path("models/official")
    backend = Native(root, "bf16")
    tok, ids = prompt(root)
    row = generate(
        backend, tok, ids, Path("benchmarks/fixtures/geometry.png"), 2048, tmp_path
    )
    assert row["complete"] and row["xml_valid"] and row["rendered"]
    assert row["rgb_similarity"] > 0.9


@pytest.mark.skipif(
    os.getenv("SVG_INTEGRATION") != "1", reason="requires the real checkpoint"
)
def test_one_token_stream_keeps_raw_and_reports_truncation(tmp_path):
    import subprocess
    import sys
    import json

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unlimited_svg.run",
            "benchmarks/fixtures/geometry.png",
            "--max-tokens",
            "1",
            "--stream",
            "--out",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    out = tmp_path / "geometry"
    assert result.returncode == 1, result.stderr
    assert result.stdout == (out / "raw.txt").read_text()
    assert json.loads((out / "metrics.json").read_text())["stop"] == "limit"
    assert not (out / "output.svg").exists()

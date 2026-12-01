"""Retrieve pinned public HF assets with curl. Never import model code here."""

import argparse
import concurrent.futures
import json
from pathlib import Path
import subprocess

SVG_REV = "b639846504cd82058351bd2db65da17c4a848b6c"
WEIGHT = "model-00001-of-000001.safetensors"


def get(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            "--connect-timeout",
            "20",
            "-o",
            str(temp),
            url,
        ],
        check=True,
    )
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--references", action="store_true")
    args = parser.parse_args()
    repos = [("baidu/Unlimited-SVG", SVG_REV, Path("models/official"))]
    if args.references:
        repos += [
            (
                "baidu/Unlimited-OCR",
                "17613a82366d5139300f00cf8984aef90dbfe57f",
                Path("upstream/Unlimited-OCR-hf"),
            ),
            (
                "deepseek-ai/DeepSeek-OCR",
                "9f30c71f441d010e5429c532364a86705536c53a",
                Path("upstream/DeepSeek-OCR-hf"),
            ),
        ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        jobs = []
        for repo, revision, root in repos:
            get(
                f"https://huggingface.co/api/models/{repo}/revision/{revision}",
                root / "hub.json",
            )
            meta = json.loads((root / "hub.json").read_text())
            for entry in meta["siblings"]:
                name = entry["rfilename"]
                if "/" in name or not (
                    name.endswith((".py", ".json")) or name == "LICENSE"
                ):
                    continue
                jobs.append(
                    pool.submit(
                        get,
                        f"https://huggingface.co/{repo}/resolve/{meta['sha']}/{name}",
                        root / name,
                    )
                )
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()

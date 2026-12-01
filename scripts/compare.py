"""Compare saved features/logits and the actual emitted token streams."""

import argparse
import json
import numpy as np
from pathlib import Path


def compare(a, b):
    result = {}
    for name in ("features", "logits"):
        x = np.load(a / "probe.npz")[name].astype(np.float64).reshape(-1)
        y = np.load(b / "probe.npz")[name].astype(np.float64).reshape(-1)
        result[name] = {
            "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
            "mae": float(abs(x - y).mean()),
            "max_abs": float(abs(x - y).max()),
        }
        if name == "logits":
            result[name]["top1"] = [int(x.argmax()), int(y.argmax())]
    x = json.loads((a / "tokens.json").read_text())
    y = json.loads((b / "tokens.json").read_text())
    result["common_prefix_tokens"] = next(
        (i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))
    )
    result["lengths"] = [len(x), len(y)]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    text = json.dumps(compare(args.a, args.b), indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")

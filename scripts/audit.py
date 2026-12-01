"""Compare official safetensors headers without deserializing or executing code."""

import hashlib
import json
import struct
import subprocess
from pathlib import Path
from fetch import WEIGHT


def read_header(file):
    (size,) = struct.unpack("<Q", file.read(8))
    header = json.loads(file.read(size))
    header.pop("__metadata__", None)
    return {key: t["shape"] for key, t in header.items()}


def compare(root, reference):
    meta = json.loads((root / "hub.json").read_text())
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    cache = root / "tensor_shapes.json"
    if not cache.exists():
        import io

        shapes = {}
        for shard in set(index.values()):
            uri = f"https://huggingface.co/{meta['id']}/resolve/{meta['sha']}/{shard}?header=1"
            data = subprocess.check_output(
                ["curl", "-fsSL", "--retry", "3", "--range", "0-1048575", uri]
            )
            shapes.update(read_header(io.BytesIO(data)))
        cache.write_text(json.dumps(shapes))
    tensors = json.loads(cache.read_text())
    if set(tensors) != set(index):
        raise ValueError("Tensor header/index mismatch")
    overlap = reference.keys() & tensors.keys()
    return dict(
        repository=meta["id"],
        revision=meta["sha"],
        tensor_count=len(tensors),
        shared_names=len(overlap),
        same_shape=sum(tensors[k] == reference[k] for k in overlap),
        tokenizer_sha256=hashlib.sha256(
            (root / "tokenizer.json").read_bytes()
        ).hexdigest(),
    )


if __name__ == "__main__":
    with (Path("models/official") / WEIGHT).open("rb") as file:
        official = read_header(file)
    records = [
        compare(root, official) for root in sorted(Path("upstream").glob("*-hf"))
    ]
    Path("benchmarks/research/shape_comparison.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )
    print(records)

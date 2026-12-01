"""Resume independent byte ranges and verify the HF LFS digest before installation."""

import concurrent.futures
import hashlib
import fcntl
from pathlib import Path
import subprocess
import argparse
import shutil
from fetch import SVG_REV, WEIGHT

SIZE = 6672547088
SHA256 = "50b172bc0f6537cb5c941f3fd0e449e0a96758f2dafde79d42799c648f818cdc"
CHUNK = 16 << 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = Path("models/official")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        install(root, args.jobs)


def install(root, jobs):
    parts = root / "ranges"
    output = root / WEIGHT
    if output.exists() and output.stat().st_size == SIZE:
        with output.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == SHA256:
                print("Verified existing official checkpoint")
                return
    parts.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/baidu/Unlimited-SVG/resolve/{SVG_REV}/{WEIGHT}"

    def download(start):
        last = min(start + CHUNK, SIZE) - 1
        dest = parts / str(start)
        if dest.exists() and dest.stat().st_size == last - start + 1:
            return
        temp = dest.with_suffix(".part")
        result = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "5",
                "--retry-all-errors",
                "--max-time",
                "240",
                "--range",
                f"{start}-{last}",
                "-w",
                "%{http_code}",
                "-o",
                str(temp),
                f"{url}?part={start}",
            ]
        )
        if result != b"206" or temp.stat().st_size != last - start + 1:
            raise ValueError(f"Invalid HTTP range at {start}")
        temp.replace(dest)

    starts = range(0, SIZE, CHUNK)
    dest = root / (WEIGHT + ".verified")
    for attempt in range(2):
        with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
            for index, _ in enumerate(pool.map(download, starts)):
                if index % 20 == 0:
                    print(f"{index + 1}/{len(starts)} ranges", flush=True)
        with dest.open("wb") as out:
            for start in starts:
                with (parts / str(start)).open("rb") as stream:
                    shutil.copyfileobj(stream, out)
        with dest.open("rb") as stream:
            matches = hashlib.file_digest(stream, "sha256").hexdigest() == SHA256
        if matches:
            dest.replace(output)
        for start in starts:
            (parts / str(start)).unlink()
        if matches:
            print("Verified", SHA256, flush=True)
            return
        dest.unlink()
        if attempt == 0:
            print("LFS digest mismatch; fetching fresh ranges", flush=True)
    raise ValueError("LFS SHA256 mismatch after clean retry")


if __name__ == "__main__":
    main()

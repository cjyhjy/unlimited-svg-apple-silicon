from pathlib import Path
import hashlib
from fetch_weights import WEIGHT, SHA256, SIZE

if __name__ == "__main__":
    path = Path("models/official") / WEIGHT
    if path.stat().st_size != SIZE:
        raise SystemExit("Incomplete official checkpoint")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != SHA256:
        raise SystemExit("Incorrect SHA-256")
    print(f"Verified {SIZE:,} bytes")

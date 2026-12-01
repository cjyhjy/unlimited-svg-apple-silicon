"""Build an inspectable source-only release with fixtures, data, licenses and patches."""

from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
TOP = [
    ".gitignore",
    "pyproject.toml",
    "LICENSE",
    "README.md",
    "README.zh-CN.md",
    "requirements-mlx.txt",
    "requirements-mps.txt",
    "ARCHITECTURE.md",
    "TASKS.md",
    "PROGRESS.md",
    "BENCHMARK.md",
]
TREES = ["unlimited_svg", "tests", "scripts", "benchmarks", "licenses", "contributions"]


def build():
    files = [ROOT / name for name in TOP]
    files.extend(
        p
        for tree in TREES
        for p in (ROOT / tree).rglob("*")
        if p.is_file()
        and not any(
            x.startswith(".") or x == "__pycache__" for x in p.relative_to(ROOT).parts
        )
    )
    target = ROOT / "dist/unlimited-svg-apple-source.zip"
    target.parent.mkdir(exist_ok=True)
    with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for file in sorted(files):
            if file.name.endswith((".safetensors", ".pt", ".pyc")):
                raise ValueError(f"Unexpected release file {file}")
            name = (Path("unlimited-svg-apple") / file.relative_to(ROOT)).as_posix()
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (
                0o100755 if file.stat().st_mode & 0o100 else 0o100644
            ) << 16
            archive.writestr(
                entry, file.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6
            )
    with ZipFile(target) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(files):
            raise ValueError("Source archive integrity failure")
    print(f"{len(files)} files, {target.stat().st_size:,} bytes, {target}")


if __name__ == "__main__":
    build()

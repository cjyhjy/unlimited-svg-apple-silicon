"""Run GPU stages in order. One failed experiment leaves independent stages available."""

from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    logdir = Path("runs/logs")
    logdir.mkdir(parents=True, exist_ok=True)
    code = 0
    for stage in sys.argv[1:]:
        print("Starting", stage, flush=True)
        with (logdir / (stage + ".log")).open("a") as log:
            child = subprocess.run(
                [sys.executable, "scripts/run_matrix.py", stage],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        print("Finished", stage, "exit", child.returncode, flush=True)
        if child.returncode:
            code = 1
    raise SystemExit(code)

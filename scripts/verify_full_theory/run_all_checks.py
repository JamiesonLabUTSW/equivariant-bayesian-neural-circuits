"""Run the five independent theory audits with the Python 3.9+ standard library.

The default uses this checkout's data from any working directory. An optional
repository path selects a different data snapshot. Add --recompute to replay
the maze simulator as well (requires Python 3.10+, NumPy, SciPy and scikit-learn).
"""
import argparse
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", nargs="?", type=Path, default=HERE.parents[1])
    parser.add_argument("--recompute", action="store_true", help="also simulate all 64 mazes")
    args = parser.parse_args()
    root = args.repo.resolve()
    checks = {
        "dynamics": [root / "data"],
        "geometry": [root / "data/place_fisher_ladder.csv"],
        "maze": [root, "--recompute"] if args.recompute else [root],
        "permutations": [root],
        "recordings": [root],
    }
    failed = []
    for name, inputs in checks.items():
        print(f"\n=== {name} ===", flush=True)
        # Each script runs its full archive checks, even if an earlier one failed.
        command = [sys.executable, "-B", HERE / f"{name}_check.py", *inputs]
        if subprocess.run(command).returncode:
            failed.append(name)
            print(f"FAIL {name}", flush=True)
        else:
            print(f"PASS {name}", flush=True)
    passed = len(checks) - len(failed)
    print(f"\n{passed}/{len(checks)} checks passed ({passed / len(checks):.0%})")
    if failed:
        raise SystemExit("Failed checks include " + ", ".join(failed))


if __name__ == "__main__":
    main()

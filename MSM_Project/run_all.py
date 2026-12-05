"""
Run the MSM notebooks in order, without opening them one by one.

Usage (from the MSM_Project folder):
    python run_all.py              # ALL notebooks, 01 to 14 (needs the raw Data/ folder)
    python run_all.py --no-raw     # only 11 to 14 (no raw data needed: they read the saved windows and audio features)
    python run_all.py --from 12    # start at notebook 12 and run to the end
    python run_all.py --only 13    # run one notebook

Each notebook runs from its own folder and is saved with its outputs. It stops at the first error.
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def find_notebooks():
    found = {}
    for nb in ROOT.glob("*/*.ipynb"):
        m = re.match(r"^(\d+)_", nb.name)
        if m and not nb.name.startswith("."):
            found[int(m.group(1))] = nb
    return dict(sorted(found.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-raw", action="store_true", help="run only 11 to 14 (no raw data needed)")
    ap.add_argument("--from", dest="start", type=int, default=None, help="first notebook number")
    ap.add_argument("--only", type=int, default=None, help="run one notebook number")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per notebook")
    a = ap.parse_args()

    nbs = find_notebooks()
    if a.only is not None:
        todo = [a.only]
    else:
        start = a.start if a.start is not None else (11 if a.no_raw else 1)
        todo = [n for n in nbs if n >= start]
    missing = [n for n in todo if n not in nbs]
    if missing:
        sys.exit(f"notebook numbers not found: {missing}")

    t_all = time.time()
    for n in todo:
        nb = nbs[n]
        print(f"[{n:02d}] running {nb.name} ...", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                            f"--ExecutePreprocessor.timeout={a.timeout}", nb.name], cwd=nb.parent)
        if r.returncode != 0:
            sys.exit(f"[{n:02d}] FAILED: {nb.name}. Open it and read the error in the failing cell.")
        print(f"[{n:02d}] done in {time.time() - t0:.0f} s", flush=True)
    print(f"\nAll done in {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()

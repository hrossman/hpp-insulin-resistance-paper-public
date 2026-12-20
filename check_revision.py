"""Compatibility command for the standalone revised workflow. No archive input."""

import argparse
import os
from pathlib import Path

from synthetic_demo import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("../demo-output-revision"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-bootstrap", action="store_true")
    parser.add_argument("--rscript", default=os.getenv("RSCRIPT", "Rscript"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    run(
        args.out,
        args.seed,
        args.full_bootstrap,
        args.rscript,
        args.jobs,
        submitted=False,
    )

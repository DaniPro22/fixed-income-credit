"""Write the synthetic sample to data/synthetic."""

import argparse
from pathlib import Path

from credit_bonds.synthetic import generate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("data/synthetic"))
parser.add_argument("--bonds", type=int, default=600)
parser.add_argument("--seed", type=int, default=7)
args = parser.parse_args()
print(f"Synthetic sample written to {generate(args.output, args.bonds, args.seed)}")

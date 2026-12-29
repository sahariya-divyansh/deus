"""Fit Forest's prior: the mean and covariance of pictures from the training stream.

python scripts/fit_gaussian.py --out src/deus/gaussian.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from deus.forest import GaussianPrior
from deus.pictures import batch

SEED = 20_000_000
"""Far from the seeds of the test worlds, which stay below one million."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("src/deus/gaussian.pt"))
    parser.add_argument("--pictures", type=int, default=8192)
    parser.add_argument("--rank", type=int, default=400)
    args = parser.parse_args()
    pictures = batch(args.pictures, SEED)[0]
    prior = GaussianPrior.fit(pictures, args.rank)
    kept = float(prior.factor.pow(2).sum() / pictures.var(dim=0, correction=0).sum())
    torch.save({"mean": prior.mean.half(), "factor": prior.factor.half()}, args.out)
    print(f"{args.rank} directions hold {kept:.2%} of the variance of {args.pictures} pictures")


if __name__ == "__main__":
    main()

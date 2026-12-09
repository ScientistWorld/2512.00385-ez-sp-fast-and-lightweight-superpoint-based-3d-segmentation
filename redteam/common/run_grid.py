#!/usr/bin/env python3
"""Run baseline/grid_partition.py unchanged, with the cached room loader."""

import sys

sys.path.insert(0, "/home/user")

import cached_loader  # noqa: E402
import baseline.grid_partition as gp  # noqa: E402

cached_loader.install(gp)

if __name__ == "__main__":
    gp.run(gp.build_parser().parse_args(sys.argv[1:]))

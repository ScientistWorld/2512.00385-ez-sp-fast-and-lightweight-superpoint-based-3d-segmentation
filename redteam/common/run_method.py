#!/usr/bin/env python3
"""Run method/ezsp_lite/run_partition.py unchanged, with the cached room loader.

Usage: python3 run_method.py <run_partition.py arguments>
"""

import sys

sys.path.insert(0, "/home/user")

import cached_loader  # noqa: E402
import method.ezsp_lite.run_partition as rp  # noqa: E402

cached_loader.install(rp)

if __name__ == "__main__":
    rp.run(rp.build_parser().parse_args(sys.argv[1:]))

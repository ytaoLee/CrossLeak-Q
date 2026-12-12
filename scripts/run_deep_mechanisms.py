"""Entry point for mechanism, calibration and anchor-robustness experiments."""

import sys

sys.dont_write_bytecode = True
import _bootstrap  # noqa: F401
from crossleak_q.experiments.mechanisms import main

if __name__ == "__main__":
    raise SystemExit(main())

"""Entry point for component ablations and sensitivity sweeps."""

import sys

sys.dont_write_bytecode = True
import _bootstrap  # noqa: F401
from crossleak_q.experiments.ablation import main

if __name__ == "__main__":
    raise SystemExit(main())

"""Run serial own-method architecture, observation and dependency controls."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import _bootstrap  # noqa: F401
from crossleak_q.controls import STUDIES, run_controls_suite
from crossleak_q.datasets import DATASETS, DEFAULT_DATA_ROOT
from crossleak_q.runtime import configure_threads, run_metadata
from crossleak_q.simulation import MITIGATIONS


def response_limit(value):
    if value.lower() == "none":
        return None
    try:
        result = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use 60, 200 or None") from error
    if result not in (60, 200):
        raise argparse.ArgumentTypeError("Use 60, 200 or None")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--records", type=int, default=5000)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--mitigations", nargs="+", choices=MITIGATIONS, default=list(MITIGATIONS))
    parser.add_argument("--studies", nargs="+", choices=STUDIES, default=list(STUDIES))
    parser.add_argument("--limits", nargs="+", type=response_limit, default=[60, 200, None])
    parser.add_argument("--ann-noise", nargs="+", type=float, choices=(0.04, 0.08), default=[0.04, 0.08])
    parser.add_argument("--threads", type=int, choices=(1,), default=1)
    parser.add_argument("--synthetic", action="store_true", help="Use a generated fixture without external data")
    parser.add_argument("--output", type=Path, help="A new JSON file; existing files are never overwritten")
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("Seeds must be distinct nonnegative integers")
    if args.output is not None and args.output.exists():
        parser.error("Choose a new output filename")
    if "dependence" in args.studies and not set(args.mitigations).intersection(("none", "seal_pad")):
        parser.error("The dependency study needs none or seal_pad")
    configure_threads(1)
    result = run_controls_suite(
        data_root=args.data_root, datasets=args.datasets, records=args.records,
        seeds=args.seeds, mitigations=args.mitigations, studies=args.studies,
        synthetic=args.synthetic, limits=args.limits, noise_levels=args.ann_noise,
    )
    result["metadata"] = run_metadata(args.seeds, __file__)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(f"PASS own-method controls | studies={len(args.studies)} | elapsed={result['elapsed_s']:.2f}s")
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

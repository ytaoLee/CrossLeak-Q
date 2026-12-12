"""Recompute the serial five-seed own-method suite, without private comparators."""
import os
import sys
sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path
from crossleak_q.datasets import DATASETS
from crossleak_q.runtime import configure_threads, run_metadata, write_json
from crossleak_q.experiments.full_suite import collect_dataset_suite
from crossleak_q.experiments.ablation import _run_scalability
from crossleak_q.experiments.reporting import combine_parts, write_jsonl_with_summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,43,44,45,46])
    parser.add_argument("--output-dir",type=Path,default=Path("outputs/full"))
    parser.add_argument("--threads",type=int,choices=[1],default=1)
    args = parser.parse_args()
    configure_threads(1)
    metadata = run_metadata(args.seeds,__file__,strict=True)
    args.output_dir.mkdir(parents=True,exist_ok=False)
    parts = [collect_dataset_suite(dataset,args.data_root,args.seeds,metadata) for dataset in DATASETS]
    write_jsonl_with_summaries(args.output_dir/"crossleak_q_full.jsonl",
                              sum([part["cross"] for part in parts],[]),metadata)
    scaling = [row for seed in args.seeds for row in _run_scalability(args.data_root,seed)]
    ablation,deep = combine_parts(parts,metadata,scaling)
    write_json(args.output_dir/"ablation_sensitivity_full.json",ablation)
    write_json(args.output_dir/"deep_mechanisms_full.json",deep)
    print("PASS full serial own-method suite")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

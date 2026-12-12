"""Shared command-line configuration, thread limits and result serialization."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
from datetime import datetime, timedelta, timezone
import sys

import faiss
from threadpoolctl import threadpool_limits

from .datasets import DATASETS, DEFAULT_DATA_ROOT, load_dataset, load_synthetic
from .simulation import MITIGATIONS

_limits = None
REPORT_TIMEZONE = timezone(timedelta(hours=8), name="Asia/Shanghai")


def configure_threads(threads: int = 1) -> None:
    """Bound FAISS and numerical-library worker pools for short, stable runs."""
    if threads < 1:
        raise ValueError("--threads must be positive")
    global _limits
    faiss.omp_set_num_threads(threads)
    _limits = threadpool_limits(limits=threads)


def add_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_records: int = 5000,
    default_datasets: list[str] | None = None,
) -> None:
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=default_datasets or list(DATASETS),
    )
    parser.add_argument(
        "--mitigations",
        nargs="+",
        choices=MITIGATIONS,
        default=list(MITIGATIONS),
        help="Main evaluation and ablation scenarios",
    )
    parser.add_argument("--records", type=int, default=default_records)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use one generated fixture, without reading benchmark files",
    )
    parser.add_argument("--output", type=Path)


def load_selected(args: argparse.Namespace) -> dict:
    if args.synthetic:
        return {"Synthetic": load_synthetic(args.records, args.seed)}
    return {
        name: load_dataset(name, args.records, args.seed, args.data_root)
        for name in args.datasets
    }


def execution_metadata() -> dict:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return {
        "source_sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn", "faiss-cpu", "threadpoolctl")
        },
    }


def functional_source_digest() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    paths = [
        *root.glob("crossleak_q/**/*.py"),
        *root.glob("scripts/*.py"),
        *root.glob("tests/*.py"),
        root / "requirements.txt",
        root / "pyproject.toml",
    ]
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_metadata(seeds, script_name=None, *, strict=False) -> dict:
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True
        ).strip()
    )
    if strict and dirty:
        raise RuntimeError("Freeze and commit the executable source before a full run")
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    script = Path(script_name or sys.argv[0])
    return {
        "git_commit": commit,
        "frozen_exec_commit": commit,
        "timestamp": datetime.now(REPORT_TIMEZONE).isoformat(timespec="seconds"),
        "seeds": list(map(int, seeds)),
        "script_name": script.name,
        "script_sha256": (
            hashlib.sha256(script.read_bytes()).hexdigest()
            if script.is_file()
            else None
        ),
        "functional_source_sha256": functional_source_digest(),
        "source_dirty": dirty,
        "cpu_model": cpu,
        "threads": faiss.omp_get_max_threads(),
        "execution": execution_metadata(),
        "cache_policy": "fresh-process computation; no result-file reads or checkpoint resumption",
    }


def dataset_metadata(name: str) -> dict:
    return {
        "dataset": name,
        "target_label_source": {
            "CIFAR-10": "native CIFAR-10 class labels",
            "COCO-CLIP": "10-cluster k-means pseudo-labels",
            "SIFT1M": "10-cluster k-means pseudo-labels",
            "Synthetic": "generated balanced fixture labels",
        }[name],
        "clusters": 10,
        "features": {
            "CIFAR-10": "64-D truncated SVD of sampled pixels",
            "COCO-CLIP": "precomputed gallery embeddings",
            "SIFT1M": "sampled fvecs vectors",
            "Synthetic": "generated vectors",
        }[name],
    }


def dataset_source_fingerprints(name: str, root: Path) -> list[dict]:
    root = Path(root)
    if name == "CIFAR-10":
        files = [
            root / "cifar10" / "cifar-10-batches-py" / f"data_batch_{i}"
            for i in range(1, 6)
        ]
    elif name == "COCO-CLIP":
        files = [root / "verdi_features" / "coco" / "gallery.npy"]
    elif name == "SIFT1M":
        files = [root / "sift1m" / "sift_base.fvecs"]
    else:
        return []
    records = []
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(4 * 1024 * 1024):
                digest.update(block)
        records.append(
            {
                "relative_path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        )
    return records


def write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(payload)
    if "git_commit" not in data:
        data.update(
            run_metadata(
                [payload.get("seed", payload.get("config", {}).get("seed", 42))]
            )
        )
    data["execution"] = execution_metadata()
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

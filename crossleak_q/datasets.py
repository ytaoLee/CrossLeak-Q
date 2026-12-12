"""Local benchmark interfaces and a deterministic, generated smoke fixture."""

from __future__ import annotations

import pickle
from pathlib import Path
import faiss
import numpy as np
from sklearn.decomposition import TruncatedSVD

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DATASETS = ("CIFAR-10", "COCO-CLIP", "SIFT1M")


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-12)).astype(np.float32)


def _kmeans_labels(x: np.ndarray, n_classes: int, seed: int) -> np.ndarray:
    d = x.shape[1]
    km = faiss.Kmeans(d, n_classes, niter=20, verbose=False, seed=seed)
    km.train(x.astype(np.float32))
    _, idx = km.index.search(x.astype(np.float32), 1)
    return idx.ravel().astype(np.int64)


def _load_cifar_sample(
    batch_dir: Path, n_records: int, rng
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the original sampling order without expanding all images to float32."""
    sizes, labels = [], []
    dimension = None
    for number in range(1, 6):
        with (batch_dir / f"data_batch_{number}").open("rb") as stream:
            batch = pickle.load(stream, encoding="bytes")
        pixels = np.asarray(batch[b"data"])
        if pixels.ndim != 2 or len(pixels) != len(batch[b"labels"]):
            raise ValueError("Invalid CIFAR batch shape")
        if dimension is not None and pixels.shape[1] != dimension:
            raise ValueError("Inconsistent CIFAR feature dimensions")
        dimension = pixels.shape[1]
        sizes.append(len(pixels))
        labels.append(np.asarray(batch[b"labels"], dtype=np.int64))
        del pixels, batch
    indices = rng.choice(sum(sizes), size=n_records, replace=False)
    sampled = np.empty((n_records, dimension), dtype=np.float32)
    offset = 0
    for number, count in enumerate(sizes, 1):
        positions = np.flatnonzero((indices >= offset) & (indices < offset + count))
        if len(positions):
            with (batch_dir / f"data_batch_{number}").open("rb") as stream:
                batch = pickle.load(stream, encoding="bytes")
            rows = np.asarray(batch[b"data"])[indices[positions] - offset].astype(
                np.float32
            )
            sampled[positions] = rows / 255.0
            del rows, batch
        offset += count
    return sampled, np.concatenate(labels)[indices]


def load_dataset(
    name: str, n_records: int, seed: int, data_root: Path
) -> tuple[np.ndarray, np.ndarray, int]:
    data_root = Path(data_root)
    if n_records < 80:
        raise ValueError("Benchmark loading requires at least 80 records")
    rng = np.random.default_rng(seed)
    n_classes = 10

    if name == "CIFAR-10":
        batch_dir = data_root / "cifar10" / "cifar-10-batches-py"
        X_sub, y = _load_cifar_sample(batch_dir, n_records, rng)
        svd = TruncatedSVD(n_components=64, random_state=seed)
        X = _l2_normalize(svd.fit_transform(X_sub))
        return X, y, n_classes

    if name == "COCO-CLIP":
        gallery_path = data_root / "verdi_features" / "coco" / "gallery.npy"
        X_all = np.load(gallery_path, mmap_mode="r", allow_pickle=False)
        idx = rng.choice(len(X_all), size=n_records, replace=False)
        X = _l2_normalize(np.array(X_all[idx], dtype=np.float32))
        y = _kmeans_labels(X, n_classes, seed=seed)
        return X, y, n_classes

    if name == "SIFT1M":
        fvecs_path = data_root / "sift1m" / "sift_base.fvecs"
        pool_size = min(100_000, max(n_records * 5, 25_000))
        raw = np.fromfile(fvecs_path, dtype=np.int32, count=pool_size * 129)
        raw = raw.reshape(-1, 129)
        X_pool = raw[:, 1:].view(np.float32)
        idx = rng.choice(len(X_pool), size=n_records, replace=False)
        X = _l2_normalize(X_pool[idx].copy())
        y = _kmeans_labels(X, n_classes, seed=seed)
        return X, y, n_classes

    raise ValueError(f"Unknown dataset: {name}")


def load_synthetic(
    n_records: int = 300, seed: int = 42, n_classes: int = 10, dimension: int = 24
) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate balanced, labelled vectors in memory; never read or download data."""
    if n_classes < 2 or n_records < max(80, 5 * n_classes) or dimension < 2:
        raise ValueError("Need at least 80 records, five per class, and two dimensions")
    rng = np.random.default_rng(seed)
    y = np.arange(n_records, dtype=np.int64) % n_classes
    rng.shuffle(y)
    centers = _l2_normalize(rng.normal(size=(n_classes, dimension)).astype(np.float32))
    x = _l2_normalize(centers[y] + rng.normal(0.0, 0.30, size=(n_records, dimension)))
    return x, y, n_classes

"""Deterministic Fashion-MNIST loader and client partitions for paired studies."""

from __future__ import annotations

import gzip
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

FASHION_MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

PARTITIONS = ("dirichlet", "quantity", "iid")

MIRRORS = [
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
]

# Standard Fashion-MNIST pixel mean/std
NORM_MEAN = 0.2860
NORM_STD = 0.3530


@dataclass(frozen=True)
class FederatedDataset:
    """Strictly isolated dataset bundle; methods only receive client_train."""

    client_train: dict[int, tuple[torch.Tensor, torch.Tensor]]
    client_class_dist: dict[int, np.ndarray]
    edge_clients: dict[int, list[int]]
    eval_data: tuple[torch.Tensor, torch.Tensor]
    num_classes: int = 10


def _download_file(filename: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return
    last_err: Exception | None = None
    for base in MIRRORS:
        url = base + filename
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 1000 or data[:2] != b"\x1f\x8b":
                raise ValueError(f"Invalid gzip response from {url}")
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {filename} from all mirrors: {last_err}")


def prepare_data(data_dir: Path, split: str) -> None:
    """Populate shared files once before launching parallel workers."""
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")
    for name, filename in FASHION_MNIST_FILES.items():
        if split == "test" or name.startswith("train_"):
            _download_file(filename, data_dir / filename)


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected IDX image magic {magic} in {path}")
        buf = np.frombuffer(f.read(), dtype=np.uint8)
        return buf.reshape(n, 1, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Unexpected IDX label magic {magic} in {path}")
        buf = np.frombuffer(f.read(), dtype=np.uint8)
        return buf.reshape(n).astype(np.int64)


def _normalize_images(x: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(x.astype(np.float32) / 255.0)
    return (t - NORM_MEAN) / NORM_STD


def _dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    min_size: int,
    rng: np.random.Generator,
    num_classes: int = 10,
) -> list[np.ndarray]:
    """Deterministic Dirichlet Non-IID partition with minimum client size guarantee."""
    for _ in range(100):
        buckets: list[list[int]] = [[] for _ in range(num_clients)]
        for c in range(num_classes):
            idx_c = np.where(labels == c)[0]
            rng.shuffle(idx_c)
            probs = rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
            cuts = (np.cumsum(probs)[:-1] * len(idx_c)).astype(int)
            splits = np.split(idx_c, cuts)
            for cid, part in enumerate(splits):
                buckets[cid].extend(part.tolist())
        if min(len(b) for b in buckets) >= min_size:
            result = []
            for b in buckets:
                arr = np.array(b, dtype=np.int64)
                rng.shuffle(arr)
                result.append(arr)
            return result
    raise RuntimeError(
        f"Failed to partition with alpha={alpha}, min_size={min_size} after 100 attempts."
    )


def load_federated_dataset(
    cfg: dict,
    seed: int,
    alpha_override: float | None = None,
    *,
    split: str = "val",
) -> FederatedDataset:
    """Download (if needed) and build deterministic Cloud-Edge-End dataset split."""
    ds_cfg = cfg["dataset"]
    data_dir = Path(ds_cfg["data_dir"])
    prepare_data(data_dir, split)
    train_x_raw = _read_idx_images(data_dir / FASHION_MNIST_FILES["train_images"])
    train_y_raw = _read_idx_labels(data_dir / FASHION_MNIST_FILES["train_labels"])
    num_classes = int(cfg["model"]["num_classes"])
    val_total = int(ds_cfg["val_samples"])
    train_total = int(ds_cfg["train_samples"])
    num_clients = int(ds_cfg["num_clients"])
    num_edges = int(ds_cfg["num_edges"])
    alpha = float(alpha_override if alpha_override is not None else ds_cfg["dirichlet_alpha"])
    min_size = int(ds_cfg["min_samples_per_client"])

    if num_clients % num_edges != 0:
        raise ValueError("num_clients must be divisible by num_edges")

    if train_total % num_classes or val_total % num_classes:
        raise ValueError("Balanced train and validation sizes must be divisible by num_classes")
    if min(train_total, val_total) <= 0 or train_total + val_total > len(train_y_raw):
        raise ValueError("Train and validation sizes must fit the official training set")

    # Fixed data split RNG for val reservation (independent of training seed so val is fixed)
    split_rng = np.random.default_rng(20260101)
    val_per_class = val_total // num_classes
    train_per_class = train_total // num_classes
    val_indices: list[int] = []
    train_indices: list[int] = []

    for c in range(num_classes):
        idx_c = np.where(train_y_raw == c)[0]
        split_rng.shuffle(idx_c)
        val_indices.extend(idx_c[:val_per_class].tolist())
        train_indices.extend(idx_c[val_per_class : val_per_class + train_per_class].tolist())

    val_idx = np.array(val_indices, dtype=np.int64)
    trn_idx = np.array(train_indices, dtype=np.int64)

    # Client Non-IID assignment depends on run seed so multi-seed tests capture heterogeneity variance
    part_rng = np.random.default_rng(seed * 1009 + 17)
    pool_x = train_x_raw[trn_idx]
    pool_y = train_y_raw[trn_idx]
    partition = ds_cfg.get("partition", "dirichlet")
    if partition in ("dirichlet", "quantity"):
        client_splits = _dirichlet_partition(
            pool_y, num_clients=num_clients, alpha=alpha, min_size=min_size, rng=part_rng, num_classes=num_classes
        )
        if partition == "quantity":
            # Shuffle whole examples while preserving every device's exact Dirichlet size.
            cuts = np.cumsum([len(part) for part in client_splits])[:-1]
            order = np.random.default_rng([seed, 1009, 17]).permutation(train_total)
            client_splits = np.split(order, cuts)
    elif partition == "iid":
        order = np.random.default_rng([seed, 1009, 17]).permutation(train_total)
        client_splits = np.array_split(order, num_clients)
    else:
        raise ValueError(f"Unknown device partition: {partition}")

    client_train: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    client_class_dist: dict[int, np.ndarray] = {}
    for cid, c_idx in enumerate(client_splits):
        cx = _normalize_images(pool_x[c_idx])
        cy = torch.from_numpy(pool_y[c_idx].copy())
        client_train[cid] = (cx, cy)
        counts = np.bincount(pool_y[c_idx], minlength=num_classes).astype(np.float64)
        client_class_dist[cid] = counts / counts.sum()

    clients_per_edge = num_clients // num_edges
    edge_clients = {
        eid: list(range(eid * clients_per_edge, (eid + 1) * clients_per_edge))
        for eid in range(num_edges)
    }

    if split == "val":
        eval_x, eval_y = train_x_raw[val_idx], train_y_raw[val_idx]
    else:
        eval_x = _read_idx_images(data_dir / FASHION_MNIST_FILES["test_images"])
        eval_y = _read_idx_labels(data_dir / FASHION_MNIST_FILES["test_labels"])

    return FederatedDataset(
        client_train=client_train,
        client_class_dist=client_class_dist,
        edge_clients=edge_clients,
        eval_data=(_normalize_images(eval_x), torch.from_numpy(eval_y)),
        num_classes=num_classes,
    )

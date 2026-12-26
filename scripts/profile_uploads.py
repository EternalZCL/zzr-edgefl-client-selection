"""Profile terminal upload codecs on the same local deltas, without exporting the tensors."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.model import build_model
from core.runner import load_config
from scripts.run import run_method
from tracks.quantization import LowRankUpload, roundtrip_blocks


def main() -> None:
    cfg = load_config()
    cfg.update(device="cuda", deterministic=True)
    cfg["training"].update(cuda_curve=True, eval_interval_s=0.0)
    template = build_model().state_dict()
    codecs = [LowRankUpload(template, rank) for rank in (4, 8)]
    matrix = slice(codecs[0].start, codecs[0].end)
    rows = []
    uploads = 0

    def profile(delta, bits, charged_bytes):
        nonlocal uploads
        uploads += 1
        start = perf_counter()
        original = roundtrip_blocks(delta, bits, charged_bytes)
        if uploads % 13:
            return original

        row = {"int4_ms": (perf_counter() - start) * 1000}
        source = delta[matrix].reshape(codecs[0].rows, codecs[0].cols)
        norm = source.norm()
        if norm == 0:
            return original
        row["int4_error"] = float((delta[matrix] - original[matrix]).norm() / norm)
        energy = torch.linalg.svdvals(source).square()
        for codec in codecs:
            start = perf_counter()
            reconstructed = codec.roundtrip(delta)
            row[f"rank{codec.rank}_ms"] = (perf_counter() - start) * 1000
            row[f"rank{codec.rank}_energy"] = float(energy[:codec.rank].sum() / energy.sum())
            row[f"rank{codec.rank}_error"] = float((delta[matrix] - reconstructed[matrix]).norm() / norm)
        rows.append(row)
        return original

    # Intercept only terminal uploads. Broadcasts use the codec in tracks.quantization.
    with patch("tracks.combined.roundtrip_blocks", profile):
        run = run_method("edge_links_ema8", cfg, 437, "val")

    timing = {}
    for name in ("int4_ms", "rank4_ms", "rank8_ms"):
        samples = [row[name] for row in rows]
        timing[name] = dict(zip(("median", "p95"), np.percentile(samples, [50, 95]).tolist()))
    phases = [
        {k: float(np.mean([r[k] for r in part])) for k in rows[0] if not k.endswith("_ms")}
        for part in np.array_split(rows, 3)
    ]
    print(json.dumps({
        "seed": run["seed"], "macro_f1": run["macro_f1"], "uploads": uploads,
        "sampled": len(rows), "timing": timing, "thirds": phases,
    }, indent=2))


if __name__ == "__main__":
    main()

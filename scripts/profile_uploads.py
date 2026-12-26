"""Profile terminal or gateway upload codecs on the same local deltas, without exporting the tensors."""

from __future__ import annotations

import argparse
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
from scripts.run import add_wan_options, check_seeds, configure_wan, run_method
from tracks.quantization import ClientUpload, LowRankUpload, pack_bitmap_topk, unpack_bitmap_topk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", nargs="?", const="edge_eager_rank8",
                        choices=("edge_eager_rank8", "edge_packed_k2"),
                        help="Compare gateway Top-15% with low-rank uploads on a fixed training path")
    parser.add_argument("--seed", type=int, default=437)
    add_wan_options(parser)
    args = parser.parse_args()
    cfg = load_config()
    check_seeds(cfg, [args.seed], "val")
    configure_wan(cfg, args, parser)
    cfg.update(device="cuda", deterministic=True)
    cfg["training"].update(cuda_curve=True, eval_interval_s=0.0)
    template = build_model().state_dict()
    codecs = [LowRankUpload(template, rank) for rank in (4, 8)]
    matrix = slice(codecs[0].start, codecs[0].end)
    rows = []
    uploads = 0

    reference = "bitmap" if args.gateway else "int4"

    def measure(delta, decoded, start):
        row = {f"{reference}_ms": (perf_counter() - start) * 1000}
        source = delta[matrix].reshape(codecs[0].rows, codecs[0].cols)
        norm = source.norm()
        if norm == 0:
            return
        full_norm = delta.norm()
        row[f"{reference}_error"] = float((delta[matrix] - decoded[matrix]).norm() / norm)
        row[f"{reference}_full"] = float((delta - decoded).norm() / full_norm)
        energy = torch.linalg.svdvals(source).square()
        for codec in codecs:
            start = perf_counter()
            reconstructed = codec.roundtrip(delta)
            row[f"rank{codec.rank}_ms"] = (perf_counter() - start) * 1000
            row[f"rank{codec.rank}_energy"] = float(energy[:codec.rank].sum() / energy.sum())
            row[f"rank{codec.rank}_error"] = float((delta[matrix] - reconstructed[matrix]).norm() / norm)
            row[f"rank{codec.rank}_full"] = float((delta - reconstructed).norm() / full_norm)
        rows.append(row)

    transmit = ClientUpload.transmit

    def profile_client(upload, cid, delta):
        nonlocal uploads
        uploads += 1
        start = perf_counter()
        decoded = transmit(upload, cid, delta)
        if uploads % 13 == 0:
            measure(delta, decoded, start)
        return decoded

    def profile_gateway(delta, k, bits):
        nonlocal uploads
        uploads += 1
        start = perf_counter()
        packet = pack_bitmap_topk(delta, k, bits)
        measure(delta, unpack_bitmap_topk(packet), start)
        return packet

    if args.gateway:
        with patch("tracks.combined.pack_bitmap_topk", profile_gateway):
            run = run_method(args.gateway, cfg, args.seed, "val")
    else:
        with patch.object(ClientUpload, "transmit", profile_client):
            run = run_method("edge_links_ema8", cfg, args.seed, "val")

    timing = {}
    for name in (f"{reference}_ms", "rank4_ms", "rank8_ms"):
        samples = [row[name] for row in rows]
        timing[name] = dict(zip(("median", "p95"), np.percentile(samples, [50, 95]).tolist()))
    phases = [
        {k: float(np.mean([r[k] for r in part])) for k in rows[0] if not k.endswith("_ms")}
        for part in np.array_split(rows, 3)
    ]
    print(json.dumps({
        "method": run["method"], "seed": run["seed"], "macro_f1": run["macro_f1"], "uploads": uploads,
        "sampled": len(rows), "timing": timing, "thirds": phases,
    }, indent=2))


if __name__ == "__main__":
    main()

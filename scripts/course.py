"""Recompute course metrics offline, or rerun the selected validation studies."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GATEWAY = "edge_dual_ema16"
DIRECT = "direct_pipeline_ema16"
SYNC = "edge_dual_sync"
ROTATION = "direct_rotation4"
TARGET = 0.88
CLASSIC = ("fedavg", "fedprox", "scaffold", "track_a_hierfl")
METHODS = {
    "weak": (*CLASSIC, DIRECT, ROTATION, SYNC, GATEWAY, "edge_packed_k2", "edge_dual_rank_k2"),
    "work": (DIRECT, SYNC, GATEWAY),
    "cap": (DIRECT, GATEWAY),
    "fast": (DIRECT, GATEWAY),
}
SEEDS = tuple(range(457, 465))


def cohort(study: str, one_seed: bool) -> tuple[int, ...]:
    if one_seed:
        return SEEDS[:1]
    return SEEDS if study in ("weak", "work") else SEEDS[:4]


def study_config(study: str, device: str) -> dict:
    from core.runner import load_config

    cfg = load_config(ROOT / "configs/default.yaml")
    cfg.update(device=device, deterministic=True)
    cfg["training"]["eval_interval_s"] = 0.0
    if device == "cuda":
        cfg["training"]["cuda_curve"] = True
    up = 5.0 if study == "fast" else 1.0
    cfg["system"].update(wan_uplink_mbps=up, wan_downlink_mbps=2 * up)
    if study == "work":
        cfg["system"]["visit_budget"] = 1728
    if study == "cap":
        cfg["system"]["total_budget_bytes"] = 32 * 2**20
    return cfg


def endpoint(study, run):
    return {
        "study": study, "method": run["method"], "seed": run["seed"],
        "macro_f1": run["macro_f1"], "accuracy": run["accuracy"],
        "time_s": run["total_time_s"], "steps": run["total_local_steps"],
        "updates": run["cloud_syncs"], "wan_mib": run["wan_mb"], "total_mib": run["total_mb"],
    }


def extract(study, records, cfg):
    from scripts.check_schedule import replay
    from scripts.run import STUDY_METHODS
    from scripts.summarize_study import compare_records, convergence

    rows = []
    for run in records:
        method = run["method"]
        if run["split"] != "val" or run["status"] != "complete" or run["config"] != cfg:
            raise ValueError(f"Unexpected run in {study}: {method} seed {run['seed']}")
        if run["environment"] != records[0]["environment"]:
            raise ValueError(f"Different runtime environments in {study}")
        if run["method_kwargs"] != STUDY_METHODS.get(method, {}):
            raise ValueError(f"Different method options for {method}")
        if method not in CLASSIC:
            replay(run)
        if study == "work" and run["total_local_steps"] != 4 * cfg["system"]["visit_budget"]:
            raise ValueError("Visit-matched runs must also match local SGD steps")
        metrics = convergence([run], targets=(TARGET,))
        hits = metrics["thresholds"][str(TARGET)]
        rows.append({
            **endpoint(study, run),
            "first_s": hits["first"]["time_s"], "stable_s": hits["sustained"]["time_s"],
            "above_s": round(hits["mean_seconds_at_or_above"], 2), "drops": hits["drops_below"],
        })
    if study == "weak":
        # The two readouts must be evaluated on the same training trajectory.
        compare_records(records, "edge_dual_rank_k2", candidate=GATEWAY)
    return rows


def summarize(rows, studies, one_seed=False):
    ordered = []
    print(f"{'case':5} {'method':23} {'F1':>8} {'acc':>8} {'steps':>6} {'updates':>8} "
          f"{'time/s':>7} {'WAN/MiB':>8} {'all/MiB':>8} {'stable':>6} {'at/s':>6}")
    for study in studies:
        expected = cohort(study, one_seed)
        for method in METHODS[study]:
            group = sorted((r for r in rows if r["study"] == study and r["method"] == method),
                           key=lambda r: int(r["seed"]))
            if tuple(int(r["seed"]) for r in group) != expected:
                raise ValueError(f"Missing or duplicate seeds for {study}/{method}, expected {expected}")
            ordered.extend(group)
            stable = [float(r["stable_s"]) for r in group if r["stable_s"] not in (None, "")]
            stable_time = f"{mean(stable):.1f}" if stable else "-"
            rate = f"{len(stable)}/{len(group)}"
            fields = ("macro_f1", "accuracy", "time_s", "wan_mib", "total_mib", "steps", "updates")
            scores = {key: mean(float(r[key]) for r in group) for key in fields}
            print(f"{study:5} {method:23} {scores['macro_f1']:8.5f} {scores['accuracy']:8.5f} "
                  f"{scores['steps']:6.0f} {scores['updates']:8.2f} {scores['time_s']:7.2f} "
                  f"{scores['wan_mib']:8.2f} {scores['total_mib']:8.2f} {rate:>6} {stable_time:>6}")
    if len(rows) != len(ordered):
        raise ValueError("Unexpected records outside the requested studies")
    return ordered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=[*METHODS, "all"], help="Train on val instead of reading saved evidence")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--one-seed", action="store_true", help="Run only seed 457 for a quick check")
    parser.add_argument("--outdir", type=Path, help="Destination for fresh logs and the seed-level CSV")
    args = parser.parse_args()
    if args.run is None:
        with (ROOT / "docs/validation.csv").open(encoding="utf8", newline="") as source:
            summarize(list(csv.DictReader(source)), METHODS)
        return

    from scripts.dev_study import run_study

    studies = METHODS if args.run == "all" else [args.run]
    outdir = args.outdir or Path("results/course") / (args.run + ("_457" if args.one_seed else ""))
    rows = []
    for study in studies:
        seeds = cohort(study, args.one_seed)
        cfg = study_config(study, args.device)
        logs = outdir / f"{study}.jsonl"
        records = run_study(cfg, list(METHODS[study]), list(seeds), f"course_{study}", logs, jobs=1)
        rows.extend(extract(study, records, cfg))
    ordered = summarize(rows, studies, args.one_seed)
    with (outdir / f"{args.run}.csv").open("w", encoding="utf8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=ordered[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)


if __name__ == "__main__":
    main()

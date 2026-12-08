"""Controlled LAN precision / cloud period iteration on the Gemini framework."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.runner import load_config, run_experiment
from baselines import BASELINES
from tracks import TRACKS
from scripts.iterate_ghj import source_identity as base_identity, write_json

RESULTS = ROOT / "results/ghj_lan"
EXPERIMENT = ROOT / "configs/ghj_lan_experiment.json"
SELECTION = ROOT / "configs/ghj_lan_selection.json"


def source_identity():
    import hashlib
    identity = base_identity()
    for path in (Path(__file__), EXPERIMENT):
        identity[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return identity


def row_path(method, alpha, seed, split):
    return RESULTS / f"{split}-alpha{alpha:g}-{method}-seed{seed}.json"


def run_row(task):
    method, alpha, seed, split = task
    path = row_path(*task)
    identity = source_identity()
    if path.exists():
        row = json.loads(path.read_text(encoding="utf-8"))
        if row["source_hashes"] != identity:
            raise ValueError(f"Source changed since {path}; do not overwrite evidence.")
        return row
    print(json.dumps({"started": task}), flush=True)
    row = run_experiment(method, {**BASELINES, **TRACKS}[method], load_config(ROOT / "configs/default.yaml"),
                         seed, split=split, alpha_override=alpha, log_path=None)
    row["source_hashes"] = identity
    row["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    write_json(path, row)
    print(json.dumps({k: row[k] for k in ("method", "alpha", "seed", "split", "macro_f1", "wan_mb", "lan_mb", "total_mb", "cloud_syncs", "wall_seconds")}), flush=True)
    return row


def run_grid(methods, alphas, seeds, split):
    tasks = [(m, a, s, split) for a in alphas for s in seeds for m in methods]
    with ProcessPoolExecutor(max_workers=2) as pool:
        return list(pool.map(run_row, tasks))


def group(rows, method):
    selected = [r for r in rows if r["method"] == method]
    return {"method": method, "mean": statistics.mean(r["macro_f1"] for r in selected),
            "minimum": min(r["macro_f1"] for r in selected),
            "total_mb": statistics.mean(r["total_mb"] for r in selected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["screen", "stress", "freeze", "confirm", "summarize"])
    args = parser.parse_args()
    plan = json.loads(EXPERIMENT.read_text(encoding="utf-8"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(RESULTS / "environment.json", {"python": platform.python_version(), "platform": platform.platform(),
               "packages": {n: metadata.version(n) for n in ("torch", "numpy", "scikit-learn", "pyyaml")},
               "threads_per_process": 4, "processes": 2, "experiment": plan})
    if args.phase == "screen":
        rows = run_grid(plan["screen_methods"], [plan["main_alpha"]], plan["development_seeds"], "val")
        groups = [group(rows, m) for m in plan["screen_methods"]]
        control = next(g for g in groups if g["method"] == plan["control"])
        eligible = [g for g in groups if g["mean"] >= control["mean"] - plan["quality_tolerance_mean"]
                    and g["minimum"] >= control["minimum"] - plan["quality_tolerance_worst_seed"]]
        winner = min(eligible, key=lambda g: (g["total_mb"], -g["mean"]))["method"]
        write_json(RESULTS / "screen.json", {"winner": winner, "groups": groups, "rule": plan["selection_rule"]})
        print(json.dumps({"winner": winner, "groups": groups}), flush=True)
    elif args.phase == "stress":
        winner = json.loads((RESULTS / "screen.json").read_text(encoding="utf-8"))["winner"]
        run_grid(list(dict.fromkeys([plan["control"], winner])), plan["stress_alphas"], plan["development_seeds"], "val")
    elif args.phase == "freeze":
        screen = json.loads((RESULTS / "screen.json").read_text(encoding="utf-8"))
        methods = list(dict.fromkeys([plan["control"], screen["winner"]]))
        for a in plan["stress_alphas"]:
            for m in methods:
                for s in plan["development_seeds"]:
                    row = json.loads(row_path(m, a, s, "val").read_text(encoding="utf-8"))
                    if row["source_hashes"] != source_identity():
                        raise ValueError("Development source differs from candidate.")
        frozen = {"status": "frozen", "method": screen["winner"], "source_hashes": source_identity(),
                  "experiment": plan, "development_screen": screen,
                  "confirmation_methods": list(dict.fromkeys(plan["confirmation_controls"] + [screen["winner"]]))}
        if SELECTION.exists() and json.loads(SELECTION.read_text(encoding="utf-8")) != frozen:
            raise ValueError("Do not overwrite frozen confirmation selection.")
        write_json(SELECTION, frozen)
        print(json.dumps({"frozen": frozen["method"], "seeds": plan["confirmation_seeds"]}), flush=True)
    elif args.phase == "confirm":
        frozen = json.loads(SELECTION.read_text(encoding="utf-8"))
        if frozen["status"] != "frozen" or frozen["source_hashes"] != source_identity():
            raise ValueError("Frozen source identity changed.")
        paths = [*frozen["source_hashes"], SELECTION.relative_to(ROOT).as_posix()]
        subprocess.run(["git", "ls-files", "--error-unmatch", *paths], cwd=ROOT, check=True, capture_output=True)
        subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *paths], cwd=ROOT, check=True, capture_output=True)
        run_grid(frozen["confirmation_methods"], [plan["confirmation_alpha"]], plan["confirmation_seeds"], "test")
    else:
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*-alpha*.json"))]
        groups = []
        for split, alpha, method in sorted({(r["split"], r["alpha"], r["method"]) for r in rows}):
            selected = [r for r in rows if (r["split"], r["alpha"], r["method"]) == (split, alpha, method)]
            entry = {"split": split, "alpha": alpha, "method": method, "seeds": [r["seed"] for r in selected]}
            for metric in ("macro_f1", "accuracy", "worst20_client_acc", "wan_mb", "lan_mb", "total_mb", "cloud_syncs", "edge_rounds", "wall_seconds"):
                entry[metric] = {"mean": statistics.mean(r[metric] for r in selected),
                                 "population_sd": statistics.pstdev(r[metric] for r in selected),
                                 "by_seed": {str(r["seed"]): r[metric] for r in selected}}
            groups.append(entry)
        write_json(RESULTS / "summary.json", {"runs": len(rows), "groups": groups})
        print(json.dumps({"runs": len(rows), "groups": [{k:g[k] for k in ("split", "alpha", "method", "macro_f1", "total_mb")} for g in groups]}), flush=True)


if __name__ == "__main__":
    main()

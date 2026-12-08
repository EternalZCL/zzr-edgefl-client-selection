"""One reproducible ghj iteration on the Gemini Cloud-Edge-End base."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib import metadata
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

RESULTS = ROOT / "results/ghj_iteration"
SCREEN = ["combined", "combined_aligned", "combined_fp16", "combined_stable"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def source_identity():
    paths = [p for folder in ("core", "baselines", "tracks") for p in sorted((ROOT / folder).glob("*.py"))]
    paths += [ROOT / name for name in ("configs/default.yaml", "uv.lock", "pyproject.toml", "scripts/iterate_ghj.py")]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in paths}


def row_path(method, alpha, seed, split):
    return RESULTS / f"{split}-alpha{alpha:g}-{method}-seed{seed}.json"


def run_row(method, alpha, seed, split, cfg):
    path = row_path(method, alpha, seed, split)
    identity = source_identity()
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["source_hashes"] != identity:
            raise ValueError(f"Source changed since {path}; use a new results directory.")
        return result
    fn = {**BASELINES, **TRACKS}[method]
    result = run_experiment(method, fn, cfg, seed, split=split, alpha_override=alpha, log_path=None)
    result["source_hashes"] = identity
    result["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    write_json(path, result)
    print(json.dumps({k: result[k] for k in ("method", "alpha", "seed", "split", "macro_f1", "worst20_client_acc", "wan_mb", "total_mb", "cloud_syncs", "wall_seconds")}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["screen", "robustness", "freeze", "test", "summarize"])
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs/default.yaml")
    RESULTS.mkdir(parents=True, exist_ok=True)
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "packages": {name: metadata.version(name) for name in ("torch", "numpy", "scikit-learn", "pyyaml")},
                   "base_commit": "fce08d98ceafe6117c7c874f16547acb4bcd6335", "threads": 4}
    write_json(RESULTS / "environment.json", environment)
    if args.phase == "screen":
        for method in SCREEN:
            for seed in cfg["seeds"]["dev"]:
                run_row(method, .1, seed, "val", cfg)
        summary = []
        for method in SCREEN:
            values = [json.loads(row_path(method, .1, s, "val").read_text(encoding="utf-8"))["macro_f1"] for s in cfg["seeds"]["dev"]]
            summary.append({"method": method, "mean": statistics.mean(values), "minimum": min(values), "population_sd": statistics.pstdev(values)})
        # Selection uses the same development seeds for every mechanism, not the test set.
        winner = max(summary, key=lambda r: (r["mean"], r["minimum"]))
        write_json(RESULTS / "screen.json", {"winner": winner["method"], "groups": summary})
        print(json.dumps({"screen": summary, "winner": winner["method"]}), flush=True)
    elif args.phase == "robustness":
        winner = json.loads((RESULTS / "screen.json").read_text(encoding="utf-8"))["winner"]
        for alpha in (.1, .3, 1.0):
            for method in dict.fromkeys(["fedavg", "combined", winner]):
                for seed in cfg["seeds"]["dev"]:
                    run_row(method, alpha, seed, "val", cfg)
    elif args.phase == "freeze":
        winner = json.loads((RESULTS / "screen.json").read_text(encoding="utf-8"))["winner"]
        for alpha in (.1, .3, 1.0):
            for method in dict.fromkeys(["fedavg", "combined", winner]):
                for seed in cfg["seeds"]["dev"]:
                    if not row_path(method, alpha, seed, "val").is_file():
                        raise ValueError("Finish the fixed development robustness grid before freezing.")
        plan = {"status": "frozen", "method": winner, "source_hashes": source_identity(),
                "development_only_selection": True, "test_alpha": .1, "test_seeds": cfg["seeds"]["test"],
                "test_methods": list(dict.fromkeys(["fedavg", "combined", winner])),
                "rule": "highest main-condition development mean; worst seed breaks ties; other alphas are stress checks, not alternative selection objectives"}
        path = ROOT / "configs/ghj_stability_selection.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError("The existing frozen test plan must not be overwritten.")
        write_json(path, plan)
        print(json.dumps({"frozen": winner, "test_runs": len(plan["test_methods"]) * len(plan["test_seeds"])}), flush=True)
    elif args.phase == "test":
        path = ROOT / "configs/ghj_stability_selection.json"
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan["status"] != "frozen" or plan["source_hashes"] != source_identity():
            raise ValueError("Frozen source identity changed.")
        subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *plan["source_hashes"], "configs/ghj_stability_selection.json"], cwd=ROOT, check=True, capture_output=True)
        subprocess.run(["git", "ls-files", "--error-unmatch", "configs/ghj_stability_selection.json"], cwd=ROOT, check=True, capture_output=True)
        for method in plan["test_methods"]:
            for seed in plan["test_seeds"]:
                run_row(method, plan["test_alpha"], seed, "test", cfg)
    else:
        records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*-alpha*.json"))]
        groups = []
        for key in sorted({(r["split"], r["alpha"], r["method"]) for r in records}):
            group = [r for r in records if (r["split"], r["alpha"], r["method"]) == key]
            entry = {"split": key[0], "alpha": key[1], "method": key[2], "seeds": [r["seed"] for r in group]}
            for metric in ("macro_f1", "accuracy", "worst20_client_acc", "wan_mb", "total_mb", "cloud_syncs", "wall_seconds"):
                values = [r[metric] for r in group]
                entry[metric] = {"mean": statistics.mean(values), "population_sd": statistics.pstdev(values), "by_seed": {str(r["seed"]): r[metric] for r in group}}
            groups.append(entry)
        write_json(RESULTS / "summary.json", {"environment": environment, "groups": groups, "runs": len(records)})
        print(json.dumps({"runs": len(records), "groups": [{k:r[k] for k in ("split", "alpha", "method", "macro_f1")} for r in groups]}), flush=True)


if __name__ == "__main__":
    main()

"""Read the frozen test results offline. Training requires an explicit --run."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.course import CLASSIC, GATEWAY, METHODS, endpoint, study_config

SEEDS = (301, 302, 303, 304, 305)


def summarize(rows):
    expected = [(study, method, seed) for study, methods in METHODS.items()
                for method in methods for seed in SEEDS]
    indexed = {(row["study"], row["method"], int(row["seed"])): row for row in rows}
    if len(rows) != len(expected) or set(indexed) != set(expected):
        raise ValueError("Expected each frozen study, method and test seed exactly once")

    print("case  method                        F1      acc   time/s   steps  updates  WAN/MiB  all/MiB  edge-method/pp")
    for study, methods in METHODS.items():
        for method in methods:
            group = [indexed[study, method, seed] for seed in SEEDS]
            fields = ("macro_f1", "accuracy", "time_s", "steps", "updates", "wan_mib", "total_mib")
            f1, acc, time, steps, updates, wan, total = (
                mean(float(r[key]) for r in group) for key in fields
            )
            delta = [float(indexed[study, GATEWAY, seed]["macro_f1"])
                     - float(indexed[study, method, seed]["macro_f1"]) for seed in SEEDS]
            print(f"{study:5} {method:23} {f1:8.5f} {acc:8.5f} {time:8.2f} {steps:7.0f} "
                  f"{updates:8.2f} {wan:8.2f} {total:8.2f} {mean(delta) * 100:+10.3f}")


def run(device, jobs, outdir):
    from core.dataset import prepare_data
    from scripts.check_schedule import replay
    from scripts.dev_study import study_metadata
    from scripts.run import check_seeds, run_method

    configs = {study: study_config(study, device) for study in METHODS}
    cfg = configs["weak"]
    check_seeds(cfg, SEEDS, "test")
    metadata = study_metadata(cfg, "acceptance")
    prepare_data(Path(cfg["dataset"]["data_dir"]), "test")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    with (outdir / "test.jsonl").open("x", encoding="utf8") as log, ProcessPoolExecutor(jobs) as pool:
        trials = [
            (study, pool.submit(run_method, method, configs[study], seed, "test", diagnostics=True))
            for study, methods in METHODS.items() for method in methods for seed in SEEDS
        ]
        for study, future in trials:
            record = future.result()
            record.update(metadata, study=study, status="complete")
            print(json.dumps(record), file=log, flush=True)
            if record["split"] != "test" or len(record["curve"]) != 1:
                raise ValueError("Official evaluation requires a single test endpoint")
            if record["method"] not in CLASSIC:
                replay(record)
            if study == "work" and record["total_local_steps"] != 4 * configs[study]["system"]["visit_budget"]:
                raise ValueError("Visit-matched runs must also match local SGD steps")
            rows.append(endpoint(study, record))
            print(f"{len(rows)}/{len(trials)} {study} {record['method']} seed={record['seed']}", flush=True)

    summarize(rows)
    with (outdir / "test.csv").open("x", encoding="utf8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=["cpu", "cuda"], help="Train the full frozen test matrix once")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--outdir", type=Path, default=ROOT / "results/acceptance")
    args = parser.parse_args()
    if args.run:
        run(args.run, args.jobs, args.outdir)
    else:
        with (ROOT / "docs/test.csv").open(encoding="utf8", newline="") as source:
            summarize(list(csv.DictReader(source)))


if __name__ == "__main__":
    main()

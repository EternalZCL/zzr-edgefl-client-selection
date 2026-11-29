"""Compute paired open-development evidence; never load any reserved-stage result."""
import argparse
import itertools
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.repository import file_hash, load_json
from flbench.research import write_json


def paired(left, right):
    a, b = {r["seed"]: r for r in left}, {r["seed"]: r for r in right}
    seeds = sorted(set(a) & set(b))
    if len(a) != len(left) or len(b) != len(right):
        raise ValueError("Duplicate seeds may not inflate paired evidence")
    diffs = [a[s]["f1"] - b[s]["f1"] for s in seeds]
    if not diffs:
        return None
    mean = st.mean(diffs)
    signs = itertools.product((-1, 1), repeat=len(diffs))
    p = sum(abs(sum(s * d for s, d in zip(sign, diffs)) / len(diffs)) >= abs(mean) - 1e-15
            for sign in signs) / 2 ** len(diffs)
    return {"seeds": seeds, "n": len(seeds), "candidate_mean": st.mean(a[s]["f1"] for s in seeds),
        "control_mean": st.mean(b[s]["f1"] for s in seeds), "mean_delta": mean,
        "sd_delta": st.stdev(diffs) if len(diffs) > 1 else None,
        "wins": sum(d > 0 for d in diffs), "ties": sum(d == 0 for d in diffs),
        "deltas": {s: d for s, d in zip(seeds, diffs)},
        "exact_two_sided_sign_flip_p_exploratory": p,
        "note": "Descriptive development evidence. Reused labels and adaptive direction selection; not independent confirmation."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefixes", nargs="+", default=["r1-diagnosis-v1", "r2-batching-v1", "r3-replication-v1"])
    args = parser.parse_args()
    rows = []
    records = []
    for prefix in args.prefixes:
        path = ROOT / "agents/zzr/evidence" / (prefix + ".json")
        if not path.exists():
            continue
        evidence = load_json(path)
        if evidence["evaluation_scope"] != "search_validation":
            raise ValueError("Open evaluation only")
        for row in evidence["rows"]:
            row = dict(row, campaign=prefix)
            record = load_json(ROOT / "agents/zzr/runs" / (row["run_id"] + ".json"))
            if record["stage"] != "development":
                raise ValueError("No reserved score access")
            if file_hash(ROOT / record["artifact_uri"]) != record["artifact_sha256"]:
                raise ValueError("Archive checksum mismatch")
            rows.append(row)
            records.append(record)
    for key in ("protocol_hash", "cost_hash", "data_hash", "budget_sim_seconds"):
        if len({r[key] for r in records}) != 1:
            raise ValueError("Unfair comparison across " + key)
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "complete":
            label = row["method"]
            if label == "fedavg_u_fast_random":
                label += "_0" if row["config_hash"].startswith("00b111") else "_0.5"
            groups[(row["campaign"], label, row["scenario"], row["fidelity"])].append(row)
    group_stats = []
    for (campaign, method, scenario, fidelity), values in sorted(groups.items()):
        group_stats.append({"campaign": campaign, "method": method, "scenario": scenario, "fidelity": fidelity,
            "n": len(values), "seeds": [v["seed"] for v in values],
            **{key + "_mean": st.mean(v[key] for v in values) for key in
               ("f1", "rounds", "training_steps", "tail_f1", "participation_cv", "synchronization_wait_seconds", "wall_seconds", "up_bytes", "down_bytes", "post_warmup_mean_max_speed")},
            "f1_sd": st.stdev(v["f1"] for v in values) if len(values) > 1 else None})
    comparisons = {}
    full = [r for r in rows if r["status"] == "complete" and r["fidelity"] == "full" and r["scenario"] == "natural_heterogeneous"]
    for seeds_label, seeds in (("original3", {11, 22, 33}), ("fresh_development", {44, 55, 66, 77, 88, 99}),
                               ("all_development", {11, 22, 33, 44, 55, 66, 77, 88, 99})):
        subset = [r for r in full if r["seed"] in seeds]
        for optimizer in ("scaffold", "fedavg"):
            candidate = [r for r in subset if r["method"] == f"zzr_{optimizer}_batched"]
            for baseline in (f"zzr_{optimizer}_unbatched", "scaffold_uniform"):
                result = paired(candidate, [r for r in subset if r["method"] == baseline])
                if result:
                    comparisons[f"{seeds_label}:zzr_{optimizer}_batched-minus-{baseline}"] = result
    for fidelity, scenario, label in (("partial", "natural_heterogeneous", "matched100"),
                                      ("full", "natural_homogeneous", "homogeneous")):
        subset = [r for r in rows if r["status"] == "complete" and r["fidelity"] == fidelity and r["scenario"] == scenario]
        for optimizer in ("scaffold", "fedavg"):
            result = paired([r for r in subset if r["method"] == f"zzr_{optimizer}_batched"],
                            [r for r in subset if r["method"] == f"zzr_{optimizer}_unbatched"])
            if result:
                comparisons[f"{label}:{optimizer}_batched-minus-unbatched"] = result
    output = {"stage": "development", "status_counts": dict(__import__('collections').Counter(r['status'] for r in records)),
        "full_runs": sum(r["fidelity"] == "full" for r in records),
        "partial_runs": sum(r["fidelity"] == "partial" for r in records),
        "shared_identity": {k: records[0][k] for k in ("protocol_hash", "cost_hash", "data_hash", "budget_sim_seconds")},
        "groups": group_stats, "comparisons": comparisons,
        "artifacts": [{k: r[k] for k in ("run_id", "git_commit", "config_hash", "artifact_uri", "artifact_sha256")} for r in records]}
    write_json(ROOT / "agents/zzr/evidence/combined.json", output)
    print(json.dumps({"counts": output["status_counts"], "comparisons": comparisons}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

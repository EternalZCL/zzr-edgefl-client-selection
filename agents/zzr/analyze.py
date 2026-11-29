"""Rebuild compact evidence from zzr open-validation artifacts only."""
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flbench.repository import file_hash, load_json
from flbench.research import write_json


def analyze(prefix):
    rows = []
    for path in sorted((ROOT / "agents/zzr/runs").glob(f"zzr-{prefix}-*.json")):
        record = load_json(path)
        if record["stage"] != "development" or record["evaluation_scope"] != "search_validation":
            raise ValueError("No reserved scores in zzr analysis")
        if record["status"] != "complete":
            rows.append({"run_id": record["run_id"], "status": record["status"]})
            continue
        folder = ROOT / "artifacts" / record["run_id"]
        if file_hash(ROOT / record["artifact_uri"]) != record["artifact_sha256"]:
            raise ValueError("Artifact checksum mismatch")
        summary = load_json(folder / "summary.json")
        config = load_json(folder / "configuration.json")
        logs = [json.loads(line) for line in (folder / "rounds.jsonl").read_text().splitlines()]
        counts = summary["participations"]
        speeds = summary["speed_multipliers"]
        tiers = sorted(set(speeds.values()))
        round_speeds = [[speeds[str(c)] for c in row["selected_clients"]] for row in logs[5:]]
        rows.append({"run_id": record["run_id"], "status": "complete", "method": record["method_id"],
            "seed": record["seed"], "scenario": record["scenario"], "fidelity": record["fidelity"],
            "config_hash": record["config_hash"], "git_commit": record["git_commit"],
            "f1": record["j_dev"], "rounds": summary["completed_rounds"],
            "sim_seconds": summary["sim_seconds_used"], "wall_seconds": summary["wall_seconds"],
            "cpu_seconds": summary["cpu_seconds"], "training_steps": summary["training_steps"],
            "tail_f1": summary["tail_20_percent_macro_f1"],
            "up_bytes": summary["up_bytes"], "down_bytes": summary["down_bytes"],
            "min_participations": min(counts.values()), "max_participations": max(counts.values()),
            "participation_cv": st.pstdev(counts.values()) / st.mean(counts.values()),
            "tier_mean_participations": {str(t): st.mean(v for c, v in counts.items() if speeds[c] == t) for t in tiers},
            "post_warmup_mean_max_speed": st.mean(max(v) for v in round_speeds),
            "homogeneous_round_fraction": st.mean(len(set(v)) == 1 for v in round_speeds),
            "synchronization_wait_seconds": summary["synchronization_wait_seconds"],
            "max_wait_seconds": max(summary["longest_wait_seconds"].values()),
            "curve": [{"fraction": p["budget_fraction"], "rounds": p["completed_rounds"],
                       "f1": p["metrics"]["mean_client_macro_f1"]} for p in summary["curve"]]})
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "complete":
            groups[(row["method"], row["config_hash"], row["scenario"], row["fidelity"])].append(row)
    grouped = []
    for (method, config_hash, scenario, fidelity), values in sorted(groups.items()):
        scores = [v["f1"] for v in values]
        grouped.append({"method": method, "config_hash": config_hash, "scenario": scenario, "fidelity": fidelity,
            "n": len(values), "seeds": [v["seed"] for v in values], "mean": st.mean(scores),
            "sd": st.stdev(scores) if len(scores) > 1 else None,
            "rounds_mean": st.mean(v["rounds"] for v in values),
            "participation_cv_mean": st.mean(v["participation_cv"] for v in values)})
    output = ROOT / "agents/zzr/evidence" / f"{prefix}.json"
    write_json(output, {"evaluation_scope": "search_validation", "rows": rows, "groups": grouped})
    with output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        keys = [key for key in rows[0] if key not in {"curve", "tier_mean_participations"}]
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(grouped, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    analyze(sys.argv[1])

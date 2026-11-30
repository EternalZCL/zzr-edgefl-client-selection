"""Verify intervention identities using only this iteration's development checkpoints."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from flbench.environment import configure_cpu_runtime
from flbench.repository import load_json
from flbench.research import write_json


def main():
    configure_cpu_runtime(ROOT, 11)
    import torch
    rows = load_json(ROOT / "agents/zzr/evidence/r3-replication-v1.json")["rows"]
    checks = []
    for scenario, fidelity in (("natural_heterogeneous", "partial"), ("natural_homogeneous", "full")):
        for seed in (11, 22, 33):
            values = [r for r in rows if r["seed"] == seed and r["scenario"] == scenario and r["fidelity"] == fidelity]
            assert len(values) == 2
            values.sort(key=lambda r: r["method"])
            a, b = [torch.load(ROOT / "artifacts" / r["run_id"] / "checkpoint.pt", map_location="cpu", weights_only=True) for r in values]
            if fidelity == "partial":
                assert a["completed_rounds"] == b["completed_rounds"] == 100
                assert all(v["participations"] == 20 for state in (a,b) for v in state["histories"].values())
                assert all(torch.equal(a["client_rng"][c], b["client_rng"][c]) for c in a["client_rng"])
                for offset in range(5, 100, 5):
                    left = sorted(c for row in a["logs"][offset:offset+5] for c in row["selected_clients"])
                    right = sorted(c for row in b["logs"][offset:offset+5] for c in row["selected_clients"])
                    assert left == right == list(range(1,31))
                checks.append({"scenario": scenario, "seed": seed, "equal_rounds": 100,
                    "each_client_participations": 20, "identical_client_rng": True, "cycle_identity_multisets_equal": True})
            else:
                assert a["logs"] == b["logs"]
                assert a["histories"] == b["histories"]
                assert a["sim_seconds_used"] == b["sim_seconds_used"]
                assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
                assert values[0]["f1"] == values[1]["f1"]
                checks.append({"scenario": scenario, "seed": seed, "identical_selection_logs_model_budget_metrics": True})
    write_json(ROOT / "agents/zzr/evidence/mechanism-checks.json", {"stage":"development", "passed": True, "checks": checks})
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()

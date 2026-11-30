"""Engineering timing only: use no HAPT data and do not recalibrate shared costs."""
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agents.zzr.policy import Policy
from benchmark.interfaces import BudgetState, ClientInfo, RoundFeedback
from flbench.environment import configure_cpu_runtime, environment_errors
from flbench.repository import file_hash, load_json
from flbench.research import write_json


def profile():
    errors = environment_errors(ROOT)
    if errors:
        raise ValueError(errors)
    configure_cpu_runtime(ROOT, 11)
    costs = load_json(ROOT / "configs/system/cost_model.json")
    charge = costs["selector_seconds"]["oort"]
    budget = BudgetState(1, 10)
    feedback = RoundFeedback(tuple(range(6)), 1.0, {i: 1.0 for i in range(6)})
    samples = {}
    # Individual and batch measurements retain both refill and cheap queue-pop calls.
    for homogeneous in (False, True):
        clients = [ClientInfo(i, 100, 16 / 7 if homogeneous else (1, 4, 16)[i // 10]) for i in range(30)]
        for grouped in (False, True):
            policy = Policy(11, grouped)
            for _ in range(100):
                policy.select(clients, budget, {}, 6)
                policy.observe(feedback)
            times = []
            for _ in range(1000):
                start = time.perf_counter_ns()
                policy.select(clients, budget, {}, 6)
                policy.observe(feedback)
                times.append((time.perf_counter_ns() - start) / 1e9)
            batches = []
            for _ in range(31):
                start = time.perf_counter_ns()
                for _ in range(250):
                    policy.select(clients, budget, {}, 6)
                    policy.observe(feedback)
                batches.append((time.perf_counter_ns() - start) / 1e9 / 250)
            samples[f"homogeneous={homogeneous},grouped={grouped}"] = {
                "individual_seconds": times, "batch_mean_seconds": batches,
                "median_seconds": statistics.median(times),
                "p95_seconds": sorted(times)[949], "p99_seconds": sorted(times)[989],
                "batch_mean_p95_seconds": sorted(batches)[29]}
    result = {"kind": "engineering_cost_envelope_check", "processor": platform.processor(),
        "policy_sha256": file_hash(ROOT / "agents/zzr/policy.py"),
        "cost_hash": file_hash(ROOT / "configs/system/cost_model.json"),
        "billing_key": "oort", "charged_seconds": charge,
        "rule": "Existing unchanged 38.6us conservative envelope, not a newly calibrated cost. Both ablations charged identically.",
        "pass": all(v["p99_seconds"] <= charge and v["batch_mean_p95_seconds"] <= charge for v in samples.values()),
        "measurements": samples}
    path = ROOT / "agents/zzr/evidence/selector-cost-envelope.json"
    if path.exists():
        raise FileExistsError("Keep all timing trials; use a new version if repeating.")
    write_json(path, result)
    print({k: {a: b for a, b in v.items() if not isinstance(b, list)} for k, v in samples.items()})
    print("Envelope passed:", result["pass"])
    if not result["pass"]:
        raise ValueError("Cost envelope not supported: version protocol and rerun controls before training")


if __name__ == "__main__":
    profile()

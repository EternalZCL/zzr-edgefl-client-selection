"""Audit a real supplementary SCAFFOLD checkpoint against the published full run."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sensitivity


def main():
    plan, _ = sensitivity.verify_plan(ROOT)
    from flbench.environment import environment_errors, configure_cpu_runtime
    errors = environment_errors(ROOT)
    if errors:
        raise ValueError("; ".join(errors))
    configure_cpu_runtime(ROOT, 101)
    import torch
    row = plan["frozen_run_matrix"][5]
    run_id = f"ghj-{plan['campaign_id']}-006"
    record = sensitivity.load_json(ROOT / sensitivity.HOME / "runs" / f"{run_id}.json")
    folder = ROOT / "artifacts" / plan["campaign_id"] / run_id
    settings = sensitivity.load_json(folder / "configuration.json")
    data, _ = sensitivity.sensitivity_dataset(ROOT, plan, row)
    engine = sensitivity.adapted_simulator(ROOT)
    config, method, costs = settings["config"], settings["method"], settings["costs"]
    checkpoint = ROOT / "artifacts" / plan["campaign_id"] / "recovery-audit/checkpoint.pt"
    engine(ROOT, config, data, sensitivity.load_policy(ROOT, method, row["seed"]), costs,
           seed=row["seed"], max_rounds=70, budget_seconds=plan["budget_sim_seconds"],
           scaffold=True, server_learning_rate=method["server_learning_rate"], capture_curve=True,
           checkpoint_path=checkpoint)
    actual = engine(ROOT, config, data, sensitivity.load_policy(ROOT, method, row["seed"]), costs,
                    seed=row["seed"], max_rounds=None, budget_seconds=plan["budget_sim_seconds"],
                    scaffold=True, server_learning_rate=method["server_learning_rate"], capture_curve=True,
                    resume_from=checkpoint)["state"]
    expected = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)

    def same(a, b):
        if isinstance(a, torch.Tensor):
            return isinstance(b, torch.Tensor) and torch.equal(a, b)
        if isinstance(a, dict):
            return isinstance(b, dict) and set(a) == set(b) and all(same(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        return type(a) is type(b) and a == b

    checks = {k: same(v, actual[k]) for k, v in expected.items() if k not in {"wall_seconds", "cpu_seconds"}}
    if not all(checks.values()):
        raise ValueError("Recovery differed: " + str([k for k, good in checks.items() if not good]))
    result = {"status": "passed", "run_id": run_id, "resumed_from_round": 70,
              "completed_rounds": actual["completed_rounds"], "checks": checks,
              "all_numerical_state_and_history_bitwise_equal": True,
              "runtime_measurements_excluded_from_equality": ["wall_seconds", "cpu_seconds"],
              "published_artifact_sha256": record["artifact_sha256"]}
    sensitivity.write_json(ROOT / sensitivity.HOME / "recovery-validation.json", result)
    print(result)


if __name__ == "__main__":
    main()

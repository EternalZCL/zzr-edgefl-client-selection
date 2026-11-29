"""Mechanism and integrity checks on zzr's policy and development-only adapter."""
import copy
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from agents.zzr.policy import Policy
from agents.zzr.run_study import execute, source_commit
from benchmark.interfaces import BudgetState, ClientInfo


class IterationTests(unittest.TestCase):
    def setUp(self):
        self.clients = [ClientInfo(i, 100, (1, 4, 16)[i // 10]) for i in range(30)]
        self.budget = BudgetState(1, 10)

    def test_equal_counts_each_cycle_and_fewer_stragglers(self):
        maxima = {}
        for grouped in (False, True):
            policy = Policy(11, grouped)
            maxima[grouped] = []
            counts = Counter()
            for cycle in range(20):
                selected = [policy.select(self.clients, self.budget, {}, 6) for _ in range(5)]
                self.assertEqual(sorted(c for row in selected for c in row), list(range(30)))
                counts.update(c for row in selected for c in row)
                self.assertEqual(set(counts.values()), {cycle + 1})
                maxima[grouped].extend(max(self.clients[c].compute_time_multiplier for c in row) for row in selected)
        self.assertLess(sum(maxima[True]), sum(maxima[False]))

    def test_homogeneous_ablation_identical_trajectory(self):
        clients = [ClientInfo(i, 100, 16 / 7) for i in range(30)]
        grouped, control = Policy(11, True), Policy(11, False)
        for _ in range(25):
            self.assertEqual(grouped.select(clients, self.budget, {}, 6), control.select(clients, self.budget, {}, 6))

    def test_json_state_and_invalid_population(self):
        policy = Policy(11)
        policy.select(self.clients, self.budget, {}, 6)
        saved = json.loads(json.dumps(policy.state_dict()))
        restored = Policy(999)
        restored.load_state_dict(saved)
        for _ in range(12):
            self.assertEqual(policy.select(self.clients, self.budget, {}, 6), restored.select(self.clients, self.budget, {}, 6))
        with self.assertRaises(ValueError):
            Policy(group_by_speed=False).load_state_dict(saved)
        for clients, quota in [(self.clients, True), (self.clients, 31), (self.clients, 7), (self.clients[:1] * 2, 1)]:
            with self.assertRaises(ValueError):
                Policy().select(clients, self.budget, {}, quota)

    def test_reserved_stage_rejected_before_loader(self):
        with patch("benchmark.data.load_prepared", side_effect=AssertionError("No data access")):
            for stage in ("confirmation", "test"):
                with self.assertRaisesRegex(ValueError, "only permits open"):
                    execute(ROOT, "unused", scenario="natural_heterogeneous", seed=11, run_id="unused", stage=stage)

    def test_dirty_workspace_source_cannot_run(self):
        with self.assertRaisesRegex(ValueError, "Commit research sources|Uncommitted"):
            source_commit(ROOT, "d24760b4c7d34694e2832a3aa6ec366157c716b6")

    def test_scaffold_recovery_and_budget_rejection(self):
        import torch
        from benchmark.simulator import run_experiment
        from benchmark.data import load_prepared
        from flbench.repository import load_json
        # Only the open loader; an 8-round correctness diagnostic is not a ranked experiment.
        config = load_json(ROOT / "configs/benchmark/hapt_v1.json")
        costs = load_json(ROOT / "configs/system/cost_model.json")
        data = load_prepared(ROOT, scenario="natural_heterogeneous")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            full = run_experiment(ROOT, config, data, Policy(11), costs, max_rounds=12, scaffold=True)
            run_experiment(ROOT, config, data, Policy(11), costs, max_rounds=7, scaffold=True, checkpoint_path=path)
            resumed = run_experiment(ROOT, config, data, Policy(11), costs, max_rounds=12, scaffold=True, resume_from=path)
            for key in ("logs", "policy", "histories", "sim_seconds_used", "up_bytes", "down_bytes"):
                self.assertEqual(full["state"][key], resumed["state"][key])
            for key in ("model", "server_control"):
                for name, value in full["state"][key].items():
                    self.assertTrue(torch.equal(value, resumed["state"][key][name]))
            for client, state in full["state"]["client_controls"].items():
                for name, value in state.items():
                    self.assertTrue(torch.equal(value, resumed["state"]["client_controls"][client][name]))
            before = Policy(11).state_dict()
            rejected = run_experiment(ROOT, config, data, Policy(11), costs, max_rounds=None, budget_seconds=1e-9, scaffold=True)
            self.assertEqual(rejected["state"]["policy"], before)
            self.assertEqual(rejected["summary"]["completed_rounds"], 0)


if __name__ == "__main__":
    unittest.main()

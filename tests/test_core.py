"""Core judge integrity & anti-cheating unit tests (READ-ONLY)."""

from __future__ import annotations

import unittest

import torch

from core.model import build_model, count_parameters
from core.network import BudgetAccountant, build_accountant, dense_bytes, sparse_bytes
from core.runner import RunContext, load_config


class TestCoreJudge(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config("configs/default.yaml")
        self.model = build_model(num_classes=10, seed=42)
        self.edge_clients = {e: list(range(e * 6, (e + 1) * 6)) for e in range(4)}

    def test_model_size_and_determinism(self) -> None:
        m1 = build_model(10, seed=7)
        m2 = build_model(10, seed=7)
        n = count_parameters(m1)
        self.assertGreater(n, 20000)
        self.assertLess(n, 80000)
        for k in m1.state_dict():
            self.assertTrue(torch.equal(m1.state_dict()[k], m2.state_dict()[k]))

    def test_byte_accounting_honesty(self) -> None:
        st = self.model.state_dict()
        n = count_parameters(self.model)
        b32 = dense_bytes(st, bits=32)
        b8 = dense_bytes(st, bits=8)
        self.assertEqual(b32, n * 4)
        self.assertGreater(b8, n)  # includes per-tensor scale metadata
        # Sparse top-10% must include index overhead (cannot be smaller than k * (val + idx))
        k = n // 10
        sb32 = sparse_bytes(k, n, value_bits=32)
        self.assertGreaterEqual(sb32, k * 6)
        sb16 = sparse_bytes(k, n, value_bits=16)
        self.assertGreaterEqual(sb16, k * 4)

    def test_budget_enforcement_and_step_cap(self) -> None:
        acc: BudgetAccountant = build_accountant(self.cfg, self.edge_clients, seed=1)
        b = dense_bytes(self.model.state_dict(), bits=32)

        # Reject exceeding max_local_steps_per_sync
        with self.assertRaises(ValueError):
            acc.charge_direct_cloud_round({0: 999}, b, {0: b})

        # Charge until budget is exhausted and verify total_time_s never exceeds budget
        rounds = 0
        while acc.charge_direct_cloud_round(
            {i: 12 for i in range(8)}, b, {i: b for i in range(8)}
        ):
            rounds += 1
        self.assertGreater(rounds, 10)
        self.assertLessEqual(acc.total_time_s, acc.time_budget_s + 1e-9)
        self.assertGreater(acc.wan_bytes, 0)
        self.assertEqual(acc.lan_bytes, 0)

    def test_hierfl_charges_lan_and_wan_separately(self) -> None:
        acc = build_accountant(self.cfg, self.edge_clients, seed=1)
        b = dense_bytes(self.model.state_dict(), bits=32)
        ok_edge = acc.charge_edge_round({0: 10, 6: 10}, b, {0: b, 6: b})
        self.assertTrue(ok_edge)
        self.assertGreater(acc.lan_bytes, 0)
        self.assertEqual(acc.wan_bytes, 0)

        ok_cloud = acc.charge_edge_to_cloud_sync([0, 1], b, {0: b, 1: b})
        self.assertTrue(ok_cloud)
        self.assertGreater(acc.wan_bytes, 0)

    def test_run_context_has_no_val_or_test_fields(self) -> None:
        field_names = set(RunContext.__dataclass_fields__.keys())
        self.assertNotIn("eval_data", field_names)
        self.assertNotIn("val_data", field_names)
        self.assertNotIn("test_data", field_names)


if __name__ == "__main__":
    unittest.main()

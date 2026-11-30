"""Invariants for supplementary data transforms and isolated frozen-engine adapter."""
import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

import test_pipeline
from benchmark.simulator import client_metadata, run_experiment
from baselines.uniform import UniformPolicy
import torch

ROOT = test_pipeline.ROOT
spec = importlib.util.spec_from_file_location("ghj_sensitivity", ROOT / "agents/ghj/sensitivity.py")
sensitivity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sensitivity)


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.train = {c: (torch.arange((c - 1) * 960, c * 960).reshape(20, 48).float(),
                          torch.arange(20) % 6) for c in range(1, 31)}

    def test_dirichlet_preserves_samples_labels_and_nonempty_identities(self):
        actual, attempts = sensitivity.redistribute_dirichlet(self.train, 101)
        repeated, repeated_attempts = sensitivity.redistribute_dirichlet(self.train, 101)
        before = sorted((tuple(x.tolist()), int(y)) for xx, yy in self.train.values() for x, y in zip(xx, yy))
        after = sorted((tuple(x.tolist()), int(y)) for xx, yy in actual.values() for x, y in zip(xx, yy))
        self.assertEqual(before, after)
        self.assertEqual(set(actual), set(self.train))
        self.assertTrue(all(len(y) for _, y in actual.values()))
        self.assertEqual(attempts, repeated_attempts)
        self.assertEqual(sensitivity.training_fingerprint(actual), sensitivity.training_fingerprint(repeated))
        self.assertNotEqual(sensitivity.training_fingerprint(actual), sensitivity.training_fingerprint(self.train))

    def test_correlated_mappings_are_opposites_with_equal_tiers(self):
        for c in range(1, 31):
            self.train[c] = (self.train[c][0], torch.arange(20) % (1 + c % 6))
        scores = sensitivity.training_divergences(self.train)
        slow = sensitivity.speed_mapping(self.train, "divergent_clients_slow", 101)
        fast = sensitivity.speed_mapping(self.train, "divergent_clients_fast", 101)
        for mapping in (slow, fast):
            self.assertEqual([list(mapping.values()).count(v) for v in (1, 4, 16)], [10, 10, 10])
        for a in self.train:
            for b in self.train:
                if scores[a] < scores[b]:
                    self.assertLessEqual(slow[a], slow[b])
                    self.assertGreaterEqual(fast[a], fast[b])

    def test_adapter_matches_original_and_keeps_shared_globals_unchanged(self):
        fixture = test_pipeline.PipelineTests()
        fixture.setUp()
        config = copy.deepcopy(fixture.config)
        expected = run_experiment(ROOT, config, fixture.dataset, UniformPolicy(11), fixture.costs, max_rounds=3)
        mapping = {str(c.client_id): c.compute_time_multiplier for c in client_metadata(config, fixture.dataset, 11)}
        config["supplement"] = {"speed_multipliers": mapping, "training_fingerprint": sensitivity.training_fingerprint(fixture.dataset.train)}
        engine = sensitivity.adapted_simulator(ROOT)
        self.assertIs(run_experiment.__globals__["client_metadata"], client_metadata)
        actual = engine(ROOT, config, fixture.dataset, UniformPolicy(11), fixture.costs, max_rounds=3)
        self.assertEqual(expected["state"]["logs"], actual["state"]["logs"])
        for key, value in expected["state"]["model"].items():
            self.assertTrue(torch.equal(value, actual["state"]["model"][key]))
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            engine(ROOT, config, fixture.dataset, UniformPolicy(11), fixture.costs, max_rounds=1, checkpoint_path=checkpoint)
            resumed = engine(ROOT, config, fixture.dataset, UniformPolicy(11), fixture.costs, max_rounds=3, resume_from=checkpoint)
            self.assertEqual(actual["state"]["logs"], resumed["state"]["logs"])
            changed = copy.deepcopy(config)
            changed["supplement"]["speed_multipliers"]["1"] *= 2
            with self.assertRaisesRegex(ValueError, "identity"):
                engine(ROOT, changed, fixture.dataset, UniformPolicy(11), fixture.costs, max_rounds=3, resume_from=checkpoint)

    def test_alternative_speed_tiers_keep_original_random_client_order(self):
        original = sensitivity.speed_mapping(self.train, "dirichlet_0.3", 101)
        alternative = sensitivity.speed_mapping(self.train, "speed_1_2_4", 101)
        self.assertEqual(alternative, {c: {1: 1, 4: 2, 16: 4}[v] for c, v in original.items()})

    def test_exact_sign_flip_known_extremes(self):
        self.assertEqual(sensitivity.paired_summary([1, 1, 1, 1, 1])["unadjusted_exact_two_sided_sign_flip_p"], .0625)
        self.assertEqual(sensitivity.paired_summary([0, 0, 0, 0, 0])["unadjusted_exact_two_sided_sign_flip_p"], 1)

    def test_source_hash_is_portable_across_windows_and_git_line_endings(self):
        with tempfile.TemporaryDirectory() as directory:
            lf, crlf = Path(directory) / "lf.py", Path(directory) / "crlf.py"
            lf.write_bytes(b"a = 1\nb = 2\n")
            crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
            self.assertEqual(sensitivity.text_hash(lf), sensitivity.text_hash(crlf))


if __name__ == "__main__":
    unittest.main()

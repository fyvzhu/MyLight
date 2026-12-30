import unittest

import numpy as np
import torch

from features import future_cost, permission, queue_features
from methods import DIMS, Candidate, centered


class Mechanisms(unittest.TestCase):
    def test_bands(self):
        cars = [[str(i), d, 0, 5, 2.5, 0] for i, d in enumerate([50, 51, 100, 101, 150, 151])]
        row = queue_features(dict(cars=cars, q=6, dq=2, tail_ratio=0.5), 200)
        np.testing.assert_allclose(row[:4], [0.1, 0.2, 0.2, 0.1])
        self.assertEqual(row[4], 0.5)

    def test_permission(self):
        x = permission([0, 1, 1], "rG")
        self.assertEqual(x[:3], (2, 0, 1))
        self.assertEqual(permission([1, 0], "rg")[:3], (1, 1, 0))
        self.assertFalse(permission([None, 1], "rG")[2])

    def test_targets(self):
        q = np.arange(5, dtype=np.float32).reshape(5, 1)
        np.testing.assert_allclose(future_cost(q).ravel(), [1.5, 2.5, 3, 3.5, 4])

    def test_credit(self):
        prob = torch.tensor([[0.25, 0.75]])
        q = torch.tensor([[3.0, 1.0]])
        self.assertAlmostEqual((prob * centered(q, prob)).sum().item(), 0.0)

    def test_variants(self):
        for name, (lanes, width) in DIMS.items():
            net = Candidate(name)
            x = torch.rand(3, 2, 5, lanes, width)
            y = net(x)
            self.assertEqual(tuple(y.shape), (3, 2, 5))
            together = y.detach()
            torch.testing.assert_close(net(x[:1]), together[:1], rtol=1e-4, atol=1e-6)
            y.square().sum().backward()
            self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in net.parameters()))

    def test_eval_seed(self):
        from types import SimpleNamespace

        from features import Traffic

        t = Traffic(SimpleNamespace(seed=1, sumo_step=15, start_simulation_step=0), "e3")
        t.seed = 1100
        t.actions = [np.zeros(25)]
        t.queue = [[0]]
        t.rewards = [[0]]
        t.contexts = [np.zeros(1)]
        t.count.update(queued=0, hidden=0)
        self.assertEqual(t.summary()["traffic_seed"], 1100)

    def test_formal_protocol(self):
        import tempfile
        from pathlib import Path

        from experiment import HISTORY, METHODS, prepare, read

        with tempfile.TemporaryDirectory() as d:
            p = prepare(Path(d), "train", "cuda")
            c = p["config"]
            self.assertEqual(set(p["method_configs"]), set(METHODS))
            self.assertNotIn("unicorn", METHODS)
            self.assertEqual(c["training"]["networks"][0]["workers"], 6)
            self.assertEqual(c["max_episodes"], 1500)
            self.assertEqual(len(c["validation"]["seeds"]), 10)
            self.assertEqual(c["validation"]["interval"], 50)
            self.assertEqual(
                c["evaluation"]["seeds"], read(HISTORY / "evaluation_identity.json")["seeds"]
            )
            self.assertFalse(set(c["validation"]["seeds"]) & set(c["evaluation"]["seeds"]))

    def test_no_future_leak(self):
        for name in ("e6", "s123", "m14"):
            net = Candidate(name)
            x = torch.rand(4, 2, 5, *DIMS[name])
            ref = net(x).clone()
            x[2:] = torch.rand_like(x[2:])
            torch.testing.assert_close(ref[:2], net(x)[:2])

    def test_resume_requires_existing_study(self):
        import subprocess
        import sys
        from pathlib import Path

        r = subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).with_name("run.py")),
                "train",
                "--resume",
                "--study",
                "missing_test_directory",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("No such study", r.stderr)

    def test_sparse_events(self):
        from analyze import worker_means

        self.assertEqual(
            worker_means([{"reward": 2, "traffic_seed": 77}, {"reward": 4, "lost_green": 2}]),
            {"reward": 3, "lost_green": 1},
        )

    def test_baseline_only_at_matched_budget(self):
        from types import SimpleNamespace

        from analyze import reference
        from experiment import BASE, HISTORY, read, sha

        p = dict(
            mode="train",
            device="cuda",
            config=read(BASE / "protocol.json")["config"],
            baseline=dict(
                metrics_sha256=sha(HISTORY / "evaluation_metrics.json"),
                stage=read(HISTORY / "stage_1500.json"),
            ),
        )
        args = SimpleNamespace(endpoint="best_att", until=1500)
        self.assertAlmostEqual(reference(p, args)["aggregate"]["ATT"]["mean"], 366.928957, places=5)
        args.until = 300
        self.assertIsNone(reference(p, args))

    def test_paired_report_requires_matching_seeds_and_length(self):
        from copy import deepcopy

        from analyze import pair_episodes
        from experiment import HISTORY, read

        ref = read(HISTORY / "evaluation_metrics.json")["episodes"]
        seeds = [e["seed"] for e in ref]
        rows = deepcopy(ref[::-1])
        rows[0]["ATT"] -= 5
        pairs = pair_episodes("test", rows, ref, seeds)
        self.assertEqual(len(pairs), 10)
        self.assertEqual(pairs[0]["ATT_delta"], -5)
        self.assertEqual(pairs[1]["AWT_delta"], 0)
        with self.assertRaises(ValueError):
            pair_episodes("test", rows[:-1] + [rows[0]], ref, seeds)
        rows[0]["simulation_seconds"] -= 1
        with self.assertRaises(ValueError):
            pair_episodes("test", rows, ref, seeds)

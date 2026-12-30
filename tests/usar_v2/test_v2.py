import unittest

import numpy as np
import torch

from labels import first_arrivals, horizons
from networks import (
    SHAPES,
    ActorBranch,
    conditional,
    conditional_targets,
    credit_terms,
    share,
)


class Tests(unittest.TestCase):
    def test_future(self):
        v = horizons(np.arange(6.0)[:, None])
        np.testing.assert_equal(v[:, 0, 0], [6, 10, 14, 0, 0, 0])
        np.testing.assert_equal(v[:, 0, 1], [1, 1, 1, 0, 0, 0])

    def test_crossing(self):
        events = [
            (2, "a", "v", None, "near"),
            (7, "a", "v", None, "out"),
            (11, "a", "w", None, "out"),
            (3, "a", "z", None, "near"),
        ]
        self.assertEqual(first_arrivals(events, {"v", "w"}), {"v": 2, "w": 11})

    def test_conditional(self):
        z = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0]])
        cur = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        p = conditional(z, cur, torch.zeros(2)).softmax(-1)
        self.assertAlmostEqual(p[0, 1].item(), 0.5, places=6)
        torch.testing.assert_close(p[1], z[1].softmax(-1))

    def test_capacity(self):
        y = share(
            torch.tensor([[4.0, 8.0, 2.0]]), torch.tensor([[0, 0, 1]]), torch.tensor([[6.0, 6.0, 4.0]])
        )
        torch.testing.assert_close(y, torch.tensor([[2.0, 4.0, 2.0]]))

    def test_prefix(self):
        label, valid = conditional_targets(torch.tensor([2.0, 0.0, 8.0]), torch.tensor([5.0, 0.0, 11.0]))
        self.assertEqual(valid.sum(-1).tolist(), [3, 0, 8])
        self.assertEqual(label.sum(-1).tolist(), [2, 0, 8])

    def test_credit(self):
        q = torch.randn(2, 25, 5)
        pair = torch.randn(2, 25, 5, 5)
        a = torch.randint(5, (2, 25))
        p = torch.randn(2, 25, 5).softmax(-1)
        j = torch.arange(25).roll(1).expand(2, 25)
        _, adv = credit_terms(q, pair, q, a, p, j)
        self.assertEqual(adv.shape, (2, 25, 3))
        self.assertTrue(torch.isfinite(adv).all())
        expectations = []
        for i in range(5):
            for k in range(5):
                b = a.clone()
                b[:, 1] = i
                b[:, 0] = k
                _, v = credit_terms(q, pair, q, b, p, j)
                expectations.append(v[:, 1, :2] * p[:, 1, i, None] * p[:, 0, k, None])
        torch.testing.assert_close(sum(expectations), torch.zeros(2, 2), atol=2e-6, rtol=0)

    def test_all(self):
        for name, (lanes, width) in SHAPES.items():
            if name == "s123":
                continue
            x = torch.rand(2, 25, 5, lanes, width)
            if name == "e6":
                x[..., 40] = 0
            model = ActorBranch(name)
            z = model(x, torch.zeros(2, 25, 5))
            self.assertEqual(z.shape, (2, 25, 5))
            z.square().sum().backward()
            self.assertTrue(any(t.grad is not None and t.grad.norm() > 0 for t in model.parameters()))
            x[1] = 0
            torch.testing.assert_close(model(x, torch.zeros_like(z))[0], z[0])

    def test_fusion_neighbors(self):
        # The future cost head responds to a downstream change, independent across times.
        x = torch.ones(2, 25, 5, *SHAPES["f1"])
        net = ActorBranch("f1")
        net(x, torch.zeros(2, 25, 5))
        cost = net.pred["cost60"].clone()
        x[1, ..., 16:19] = 0
        net(x, torch.zeros(2, 25, 5))
        torch.testing.assert_close(net.pred["cost60"][0], cost[0])
        self.assertFalse(torch.equal(net.pred["cost60"][1], cost[1]))

    def test_zero_credit(self):
        a = torch.randint(5, (2, 25))
        p = torch.full((2, 25, 5), 0.2)
        j = torch.arange(25).roll(1).expand(2, 25)
        q = torch.ones_like(p)
        _, adv = credit_terms(q, torch.ones(2, 25, 5, 5), q, a, p, j)
        torch.testing.assert_close(adv, torch.zeros_like(adv))

    def test_executed_action_gradient(self):
        # Only the selected phase, and only a complete window, can supervise cost.
        model = ActorBranch("f1")
        action = torch.tensor([[0, 1, 2], [4, 3, 0]])
        target = torch.zeros(2, 3, 3)
        target[0, :, 2] = 1
        model.pred = {k: torch.ones(2, 3, 5, requires_grad=True) for k in ("service15", "cost60")}
        model.losses(action, target).backward()
        selected = torch.nn.functional.one_hot(action, 5).bool()
        torch.testing.assert_close(model.pred["service15"].grad.ne(0), selected)
        torch.testing.assert_close(model.pred["cost60"].grad.ne(0), selected & target[..., 2:].bool())

    def test_team_baseline(self):
        p = torch.rand(1, 25, 5).softmax(-1)
        a = torch.randint(5, (1, 25))
        j = torch.arange(25).roll(1)[None]
        q = torch.randn_like(p)
        pair = torch.randn(1, 25, 5, 5)
        v, adv = credit_terms(q, pair, q, a, p, j)
        ref = (
            sum(
                p[0, i, k] * p[0, i - 1, r] * (q[0, i, k] + pair[0, i, k, r])
                for i in range(25)
                for k in range(5)
                for r in range(5)
            )
            / 25
        )
        torch.testing.assert_close(v[..., 2] - adv[..., 2], ref.expand_as(a))

    def test_formal(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace

        from experiment import METHODS, prepare
        from report import legacy, prior

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            p = prepare(d, "train", "cuda")
            cfg = p["config"]
            self.assertEqual(cfg["training"]["networks"], [dict(name="grid_network_5_5", workers=6)])
            self.assertEqual(cfg["max_episodes"], 1500)
            self.assertEqual(cfg["validation"]["interval"], 50)
            self.assertEqual(cfg["validation"]["seeds"], list(range(2000, 3000, 100)))
            self.assertEqual(cfg["evaluation"]["seeds"], list(range(1000, 2000, 100)))
            self.assertEqual(set(METHODS), set(SHAPES))
            self.assertEqual(prepare(d, "train", "cuda"), p)
            self.assertAlmostEqual(
                legacy.reference(p, SimpleNamespace(until=1500, endpoint="best_att"))["aggregate"][
                    "ATT"
                ]["mean"],
                366.928957,
                places=5,
            )
            for method in METHODS:
                ref = prior(method, p)
                if ref is not None:
                    old, record, metrics = ref
                    self.assertEqual(old, "m1" if method == "f1" else method)
                    self.assertGreater(record["best_update"], 0)
                    self.assertEqual(
                        [e["seed"] for e in metrics["episodes"]], cfg["evaluation"]["seeds"]
                    )
            with self.assertRaises(ValueError):
                prepare(d, "smoke", "cuda")

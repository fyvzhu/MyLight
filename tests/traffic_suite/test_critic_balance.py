"""CPU contract checks for traffic-group scalar value conditioning."""
import copy
import json
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from critic_balance import Balancer


class BalancerTests(unittest.TestCase):
    def test_conditioning_reduces_scale_domination_without_changing_predictions(self):
        # Correlated traffic roles share an intercept and have role-specific load.
        p = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
        x = torch.tensor([[[1., 1., 0.], [1., 0., 1.]],
                          [[1., 1., 0.], [1., 0., 1.]]], dtype=p.dtype)
        values = (x @ p).unsqueeze(-1)
        targets = torch.tensor([[0., 0.], [2., 200.]], dtype=p.dtype)
        groups = torch.tensor([[0, 1], [0, 1]])
        original = values.detach().clone()
        plain = (values.squeeze(-1) - targets).square().mean()
        plain_grad, = torch.autograd.grad(plain, p, retain_graph=True)
        rng = torch.random.get_rng_state().clone()
        module = Balancer()
        loss = module.loss(values, targets, groups, iter([p]))
        grad, = torch.autograd.grad(loss, p)
        self.assertTrue(torch.equal(values.detach(), original))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertIsNone(p.grad)
        self.assertEqual(loss.dtype, values.dtype)
        self.assertEqual(loss.device, values.device)
        self.assertEqual(loss.ndim, 0)
        self.assertLess(abs(float(grad[2] / grad[1])),
                        abs(float(plain_grad[2] / plain_grad[1])) / 5.)
        self.assertGreaterEqual(float(grad.norm() / plain_grad.norm()), .5 - 1e-10)
        self.assertLessEqual(float(grad.norm() / plain_grad.norm()), 2. + 1e-10)
        self.assertAlmostEqual(module.stats['native_loss'], float(plain.detach()))
        self.assertAlmostEqual(module.stats['weighted_loss'], float(loss.detach()))
        self.assertEqual(module.stats['group_sizes'], [2, 2])
        self.assertEqual(module.stats['solver_status'], 'solved')
        self.assertEqual(len(module.stats['gradient_cosines']), 2)
        self.assertTrue(all(w > 0 for w in module.stats['weights']))
        json.dumps(module.stats, allow_nan=False)

    def test_running_moments_resume_exactly_and_missing_groups_are_stable(self):
        cfg = {'num_groups': 3, 'scale_floor': .25}
        uninterrupted = Balancer(cfg)
        p = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
        g = torch.tensor([[0, 1], [0, 1]])
        first = torch.tensor([[1., 10.], [3., 30.]], dtype=p.dtype)
        uninterrupted.loss(p.expand_as(first), first, g, [p])
        state = copy.deepcopy(uninterrupted.state_dict())
        resumed = Balancer(cfg)
        resumed.load_state_dict(state)
        second = torch.tensor([[5., 20.], [7., 40.]], dtype=p.dtype)
        a = uninterrupted.loss(p.expand_as(second), second, g, [p])
        b = resumed.loss(p.expand_as(second), second, g, [p])
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(uninterrupted.stats, resumed.stats)
        for key, value in uninterrupted.state_dict().items():
            self.assertTrue(torch.equal(value, resumed.state_dict()[key]), key)
        # Population std of [1,3,5,7] is sqrt(5); unseen role uses the floor.
        self.assertAlmostEqual(resumed.stats['scales'][0], 5. ** .5)
        self.assertEqual(resumed.stats['scales'][2], .25)
        self.assertEqual(resumed.stats['group_sizes'], [2, 2, 0])

    def test_constant_targets_and_unused_parameters_have_finite_backward(self):
        p = torch.nn.Parameter(torch.tensor(1.))
        unused_aux = torch.nn.Parameter(torch.tensor(7.))
        targets = torch.zeros(3, 2)
        groups = torch.tensor([[0, 1], [0, 1], [0, 1]])
        module = Balancer({'scale_floor': .1})
        result = module.loss(p.expand(3, 2), targets, groups, [p, unused_aux])
        result.backward()
        self.assertTrue(torch.isfinite(p.grad))
        self.assertIsNone(unused_aux.grad)
        self.assertEqual(module.stats['scales'], [.1, .1])
        self.assertIn('singular', module.stats['solver_status'])
        json.dumps(module.stats, allow_nan=False)

    def test_conflicting_and_zero_gradient_grams_fall_back_finitely(self):
        for target, expected in [([1., -1.], 'conflicting'), ([0., 0.], 'zero')]:
            with self.subTest(expected=expected):
                p = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
                module = Balancer()
                loss = module.loss(p.expand(1, 2), torch.tensor([target], dtype=p.dtype),
                                   torch.tensor([[0, 1]]), [p])
                grad, = torch.autograd.grad(loss, p)
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(float(grad), 0.)
                self.assertIn(expected, module.stats['solver_status'])
                json.dumps(module.stats, allow_nan=False)

    def test_all_empty_nan_invalid_entries_return_differentiable_finite_zero(self):
        cases = [(torch.empty(0, 2), torch.empty(0, 2), torch.empty(0, 2, dtype=torch.long)),
                 (torch.full((1, 2), float('nan')), torch.zeros(1, 2), torch.zeros(1, 2, dtype=torch.long)),
                 (torch.ones(1, 2), torch.full((1, 2), float('nan')), torch.zeros(1, 2, dtype=torch.long)),
                 (torch.ones(1, 2), torch.zeros(1, 2), torch.tensor([[-1, 99]]))]
        for initial, target, group in cases:
            with self.subTest(shape=tuple(initial.shape), group=group.tolist()):
                values = initial.requires_grad_()
                module = Balancer()
                result = module.loss(values, target, group, [values])
                self.assertTrue(result.requires_grad)
                self.assertEqual(float(result), 0.)
                result.backward()
                self.assertTrue(torch.isfinite(values.grad).all())
                self.assertTrue((values.grad == 0).all())
                self.assertEqual(module.stats['valid_count'], 0)
                json.dumps(module.stats, allow_nan=False)

    def test_partial_invalid_entries_do_not_poison_valid_gradient_or_moments(self):
        values = torch.tensor([[1., float('nan')], [2., 3.]], requires_grad=True)
        targets = torch.tensor([[0., 8.], [float('inf'), 1.]])
        groups = torch.tensor([[0, 1], [0, 1]])
        module = Balancer()
        loss = module.loss(values, targets, groups, [values])
        loss.backward()
        self.assertTrue(torch.isfinite(values.grad).all())
        self.assertEqual(values.grad[0, 1].item(), 0.)
        self.assertEqual(values.grad[1, 0].item(), 0.)
        self.assertEqual(module.stats['group_sizes'], [1, 1])
        self.assertEqual(module.stats['valid_count'], 2)
        json.dumps(module.stats, allow_nan=False)

    def test_rejects_bad_shapes_and_noninteger_groups(self):
        module = Balancer()
        for values, targets, groups in [
            (torch.ones(1, 2, 2), torch.zeros(1, 2), torch.zeros(1, 2, dtype=torch.long)),
            (torch.ones(1, 2), torch.zeros(2, 1), torch.zeros(1, 2, dtype=torch.long)),
            (torch.ones(1, 2), torch.zeros(1, 2), torch.zeros(1, 2))]:
            with self.subTest(shape=tuple(values.shape)):
                with self.assertRaises((ValueError, TypeError)):
                    module.loss(values, targets, groups, [])

    def test_overflow_invalid_entries_return_zero_before_reduction(self):
        values = torch.full((4, 2), torch.finfo(torch.float32).max, requires_grad=True)
        module = Balancer()
        loss = module.loss(values, torch.zeros_like(values), torch.zeros(4, 2, dtype=torch.long), [values])
        self.assertEqual(float(loss), 0.)
        loss.backward()
        self.assertTrue((values.grad == 0).all())
        json.dumps(module.stats, allow_nan=False)

    def test_nonfinite_native_derivatives_do_not_escape_fallback(self):
        p = torch.nn.Parameter(torch.tensor(0.))
        values = (p * 2e38 + 1.).expand(1, 2)
        module = Balancer()
        result = module.loss(values, torch.zeros(1, 2), torch.tensor([[0, 1]]), [p])
        result.backward()
        self.assertTrue(torch.isfinite(result))
        self.assertTrue(torch.isfinite(p.grad))
        self.assertIn('nonfinite', module.stats['solver_status'])
        json.dumps(module.stats, allow_nan=False)


if __name__ == '__main__':
    unittest.main()

"""Zero-simulator, CPU mathematical mechanism checks."""
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent


def risk_module():
    path = HERE / 'risk_math.py'
    if not path.exists():
        raise AssertionError('Risk mechanism implementation is missing')
    spec = importlib.util.spec_from_file_location('followup_risk_math', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RiskMathTests(unittest.TestCase):
    def test_weighted_tail_takes_partial_boundary_mass(self):
        m = risk_module()
        self.assertAlmostEqual(m.upper_tail([0, 4, 10], .25, [.6, .3, .1]), 6.4)
        self.assertAlmostEqual(m.upper_tail([0, 4, 10], 1, [.6, .3, .1]), 2.2)
        self.assertAlmostEqual(m.tail_threshold([0, 4, 10], .25, [.6, .3, .1]), 4)
        for alpha in [0, -1, 1.01, float('nan')]:
            with self.assertRaises(ValueError):
                m.upper_tail([1, 2], alpha)
        for weights in [[0, 0], [-1, 2], [float('nan'), 1]]:
            with self.assertRaises(ValueError):
                m.upper_tail([1, 2], .5, weights)

    def test_counterfactual_uses_policy_mixture_eta_and_one_frozen_score(self):
        m = risk_module()
        costs = np.array([[[0, 0], [0, 0]], [[10, 10], [10, 10]]])
        r = m.counterfactual_credit(costs, [.9, .1], [.4, .6], [.7, .3], .2)
        self.assertEqual(r['eta'], 0)
        np.testing.assert_allclose(r['scores'], [0, 50])
        np.testing.assert_allclose(r['advantages'], [-5, 45])
        self.assertAlmostEqual(np.dot([.9, .1], r['advantages']), 0)
        # The baseline depends on the old policy, never the sampled own action.
        self.assertEqual(r['baseline'], 5)
        self.assertAlmostEqual(m.tail_threshold(costs.ravel(), .2), 10)
        np.testing.assert_allclose(m.ru_score([0, 10], 0, .2), [0, 50])
        reward = np.array([2., -3.])
        np.testing.assert_array_equal(m.penalized_advantage(reward, r['advantages'], 0), reward)
        self.assertLess(m.penalized_advantage([0], [45], 1)[0], 0)
        joint = [[[0, 4], [8, 12]], [[2, 6], [10, 14]]]
        weighted = m.counterfactual_credit(joint, [.5, .5], [.8, .2], [.75, .25], .25)
        self.assertEqual(weighted['eta'], 6)
        np.testing.assert_allclose(weighted['scores'], [8.4, 10])

    def test_direct_joint_tail_and_risk_of_difference_are_distinct(self):
        m = risk_module()
        x, y = np.array([0., 10.]), np.array([10., 0.])
        self.assertEqual(m.upper_tail(x + y, .5), 10)
        self.assertEqual(m.upper_tail(x, .5) + m.upper_tail(y, .5), 20)
        self.assertEqual(m.upper_tail(x, .5) - m.upper_tail(y, .5), 0)
        self.assertEqual(m.upper_tail(x - y, .5), 10)

    def test_augmented_trajectory_bellman_and_gradients_match_direct_objective(self):
        r = risk_module().trajectory_check()
        self.assertEqual(r['eta'], 6)
        self.assertAlmostEqual(r['objective'], 11.296)
        self.assertLess(r['bellman_error'], 1e-12)
        self.assertLess(r['gradient_error'], 1e-12)
        self.assertGreater(r['naive_gradient_error'], .1)
        self.assertEqual(r['gamma_utility'], 1)
        np.testing.assert_allclose(r['terminal_utility'], [[6, 6], [6, 22], [22, 22], [6, 46]])
        np.testing.assert_allclose(r['past_cost_action_values'], [[6, 9.2], [22, 14]])
        self.assertEqual(r['preferred_actions_by_past'], [0, 1])
        self.assertEqual(len(r['direct_gradient']), 6)
        np.testing.assert_allclose(r['direct_gradient'], [-2.2968, 2.2968, -.4004, .4004, .756, -.756])

    def test_report_is_json_serializable_and_pure_and_cli_rejects_outside_output(self):
        m = risk_module()
        before = set(HERE.rglob('*'))
        report = m.run_checks()
        json.dumps(report, allow_nan=False)
        self.assertEqual(before, set(HERE.rglob('*')))
        self.assertLess(report['r2']['gradient_error'], 1e-12)
        self.assertLess(report['r1']['risky_logit_ascent_gradient'], 0)
        self.assertIn('interpretation', report['r1'])
        self.assertIn('interpretation', report['r2'])
        with self.assertRaises(ValueError):
            m.main(['--output', '/tmp/forbidden-risk-output.json'])


if __name__ == '__main__':
    unittest.main()

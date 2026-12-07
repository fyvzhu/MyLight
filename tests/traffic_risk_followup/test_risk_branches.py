"""Pure branch protocol/analysis tests: never imports or launches SUMO."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent


def module():
    path = HERE / 'risk_branches.py'
    if not path.exists():
        raise AssertionError('Risk branch implementation is missing')
    spec = importlib.util.spec_from_file_location('followup_risk_branches', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class BranchTests(unittest.TestCase):
    def test_protocol_rejects_reserved_seeds_bad_windows_and_output_escape(self):
        m = module()
        m.validate(HERE / 'results' / 'synthetic', [910001], [900], 6, .25)
        for seeds, times, reps, alpha in [([1], [900], 6, .25), ([910001.0], [900], 6, .25),
                ([910001, 910001], [900], 6, .25), ([910001], [901], 6, .25),
                ([910001], [3495], 6, .25), ([910001], [900], 5, .25),
                ([910001], [900], 6, 0), ([910001], [900], 6, float('nan'))]:
            with self.assertRaises(ValueError):
                m.validate(HERE / 'results' / 'synthetic', seeds, times, reps, alpha)
        with self.assertRaises(ValueError):
            m.validate('/tmp/branch-escape', [910001], [900], 6, .25)

    def test_focal_categories_are_deterministic_and_use_physical_receiving_score(self):
        m = module()
        features = [dict(tls='a', queue=2, receiving=1), dict(tls='b', queue=9, receiving=3),
                    dict(tls='c', queue=5, receiving=8)]
        self.assertEqual(m.select_focal(features, 'normal')['tls'], 'c')
        self.assertEqual(m.select_focal(features, 'highqueue')['tls'], 'b')
        self.assertEqual(m.select_focal(features, 'receiving')['tls'], 'c')

    def test_global_cost_integrates_poststep_demand_and_keeps_teleports_separate(self):
        m = module()
        rows = [[10, 4, 2, 8, 1], [11, 5, 1, 7, 0], [12, 5, 3, 10, 2]]
        costs = m.summarize_seconds(rows, horizons=(2, 3))
        self.assertEqual(costs['2']['unfinished_vehicle_seconds'], 15)
        self.assertEqual(costs['3']['unfinished_vehicle_seconds'], 25)
        self.assertEqual(costs['3']['teleports'], 3)
        with self.assertRaises(ValueError):
            m.summarize_seconds(rows, horizons=(4,))
        with self.assertRaises(ValueError):
            m.summarize_seconds([[1, 0, 0, 5, 0]], horizons=(1,))
        with self.assertRaises(ValueError):
            m.summarize_seconds(rows, horizons=(1.5,))

    def test_split_ranking_does_not_choose_using_test_replicates(self):
        m = module()
        # Training favors phase 0; test favors 1. Test-oracle selection would leak.
        values = np.array([[0, 0, 0, 10, 10, 10], [5, 5, 5, 0, 0, 0]], float)
        r = m.analyze_costs(values, [5, 5, 5, 0, 0, 0], np.tile([.5, .5], (6, 1)), .25)
        self.assertEqual(r['selected_phase'], 0)
        self.assertEqual(r['train_eta'], 5)
        self.assertEqual(r['test_selected_mean'], 10)
        self.assertEqual(r['test_baseline_mean'], 0)
        self.assertEqual(r['test_mean_potential_reduction'], -10)
        self.assertEqual(r['train_repetitions'], [0, 1, 2])
        self.assertEqual(r['test_repetitions'], [3, 4, 5])
        self.assertIn('conditional', r['interpretation'])
        self.assertFalse(r['learned_policy_gain'])

    def test_analysis_weights_eta_by_old_policy_and_rejects_bad_shapes(self):
        m = module()
        values = np.array([[0] * 6, [10] * 6], float)
        r = m.analyze_costs(values, [0] * 6, np.tile([.9, .1], (6, 1)), .2)
        self.assertEqual(r['train_eta'], 0)
        np.testing.assert_allclose(r['train_scores'], [0, 50])
        for bad in [values[:, :5], np.full((2, 6), np.nan)]:
            with self.assertRaises(ValueError):
                m.analyze_costs(bad, [0] * 6, np.tile([.9, .1], (6, 1)), .2)


if __name__ == '__main__':
    unittest.main()

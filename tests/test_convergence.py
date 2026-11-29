"""Numerical protocol, durable raw data and standalone PNG regeneration checks."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import convergence as c


def measurements(name, att, count=10):
    return {'network': name, 'episodes': [
        {'seed': seed, 'ATT': att, 'completed_vehicles': count,
         'Queue Length': 1., 'Trip Completion Rate': .5} for seed in [1, 2]]}


def fixture(joint=False):
    networks = ['grid_network_5_5', 'arterial_network_4_4'] if joint else ['grid_network_5_5']
    history = []
    values = [700., 600., 550.]+[400.]*22
    for i, att in enumerate(values, 1):
        leaf = measurements(networks[0], att)
        report = {'networks': {networks[0]: leaf, networks[1]: measurements(networks[1], att*2)}} if joint else leaf
        history.append({'completed_updates': 100*i, 'report': report, 'reason': None})
    selection = {'history': history}
    metadata = {'algorithm': 'Unicorn', 'run_name': 'controlled_example', 'training_seed': 0,
                'training_mode': 'joint' if joint else 'single', 'networks': networks,
                'completed_updates': 2500, 'budget_updates': 2500,
                'validation_interval': 100, 'validation_seeds': [1, 2],
                'training_status': 'budget_exhausted', 'stop_reason': 'max_episodes'}
    return selection, metadata


class ConvergenceTests(unittest.TestCase):
    def curve(self, values, **options):
        return c.analyze_curve(list(range(100, len(values)*100+1, 100)), values,
                               dict(c.DEFAULT_CONFIG, **options))

    def test_known_plateau_requires_full_smoothing_and_real_confirmation_span(self):
        r = self.curve([700, 600, 550]+[400]*22)
        self.assertEqual(r['smoothed_att'][:2], [None, None])
        self.assertEqual(r['estimated_convergence_update'], 600)
        self.assertEqual(r['confirmation_update'], 1100)
        self.assertEqual(r['analysis_end_update'], 2500)
        self.assertEqual(r['initial_reference_update'], 300)
        self.assertAlmostEqual(r['CR'], 1/600)
        self.assertEqual(r['FPD'], 0)

    def test_short_or_empty_series_never_claims_convergence(self):
        for values in [[], [400], [400]*6, [400]*7]:
            r = self.curve(values)
            self.assertEqual(r['status'], 'insufficient_data')
            self.assertIsNone(r['estimated_convergence_update'])
        self.assertEqual(self.curve([400]*8)['status'], 'converged')

    def test_oscillation_and_terminal_excursion_cannot_hide_behind_best_scores(self):
        for values in [[400, 600]*12+[400], [400]*24+[1000]]:
            r = self.curve(values)
            self.assertEqual(r['status'], 'not_converged')
            self.assertIsNone(r['CR'])
        r = self.curve([800]*3+[400]*10+[800]*3+[400]*9)
        self.assertEqual(r['estimated_convergence_update'], 1900)

    def test_gap_is_not_interpolated_or_silently_removed(self):
        for bad in [None, float('nan'), float('inf'), True, 0, -1]:
            r = self.curve([400]*10+[bad]+[400]*14)
            self.assertEqual(r['status'], 'invalid_measurements')
            self.assertIsNone(r['estimated_convergence_update'])
            self.assertIsNone(r['smoothed_att'][12])

    def test_degraded_stability_has_negative_cr_and_endpoint_fpd(self):
        r = self.curve([200]*3+[400]*22)
        self.assertEqual(r['status'], 'converged')
        self.assertLess(r['CR'], 0)
        self.assertEqual(r['FPD'], 1.)
        r = self.curve([400]*25)
        self.assertEqual(r['CR'], 0.)

    def test_duration_uses_actual_updates_not_point_count(self):
        values = [400]*10
        r = c.analyze_curve(list(range(1, 11)), values, c.DEFAULT_CONFIG)
        self.assertEqual(r['status'], 'insufficient_data')
        r = c.analyze_curve(list(range(100, 1100, 100)), values, c.DEFAULT_CONFIG)
        self.assertEqual(r['status'], 'converged')
        for indices in [[1, 2, 2], [2, 1, 3], [0, 1, -2]]:
            with self.assertRaises(ValueError): c.analyze_curve(indices, [400]*3, c.DEFAULT_CONFIG)

    def test_protocol_validation(self):
        for key, bad in [('smoothing_window', True), ('smoothing_window', 0),
                         ('final_window', 1.2), ('minimum_stable_updates', -1),
                         ('relative_tolerance', 0), ('relative_tolerance', float('nan')),
                         ('relative_tolerance', 1)]:
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                c.validate_config(dict(c.DEFAULT_CONFIG, **{key: bad}))
        with self.assertRaises(ValueError): c.validate_config({'window': 3})

    def test_macro_mean_is_equal_network_and_seed_weighted_and_empty_trips_invalid(self):
        selection, metadata = fixture(joint=True)
        row = selection['history'][0]
        row['report']['networks']['grid_network_5_5']['episodes'][0]['completed_vehicles'] = 999
        result = c.compact_validation([row], metadata['networks'], [1, 2])[0]
        self.assertEqual(result['metrics']['ATT'], 1050.)
        row['report']['networks']['arterial_network_4_4']['episodes'][0]['completed_vehicles'] = 0
        result = c.compact_validation([row], metadata['networks'], [1, 2])[0]
        self.assertFalse(result['valid'])
        self.assertIsNone(result['metrics']['ATT'])
        self.assertIsNotNone(result['metrics']['Trip Completion Rate'])

    def test_missing_seed_or_network_rejected(self):
        selection, metadata = fixture()
        with self.assertRaises(ValueError): c.compact_validation(selection['history'], metadata['networks'], [1])
        with self.assertRaises(ValueError): c.compact_validation(selection['history'], ['other'], [1, 2])

    def test_reward_journal_rolls_back_uncommitted_and_truncated_appends(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'rewards.jsonl'
            c.prepare_reward_log(path, 0)
            for i in range(1, 4): c.append_reward(path, i, -i, {'grid': -i})
            with path.open('a') as stream: stream.write('{partial')
            c.prepare_reward_log(path, 2)
            c.append_reward(path, 3, -3, {'grid': -3})
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([row['completed_updates'] for row in rows], [1, 2, 3])

    def test_running_job_has_no_final_convergence_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            selection, metadata = fixture()
            metadata['training_status'] = 'running'
            data = c.build_data(tmp, selection, c.DEFAULT_CONFIG, metadata)
            result = c.analyze_data(data)['overall']
            self.assertEqual(result['status'], 'incomplete_training')
            self.assertIsNone(result['estimated_convergence_update'])

    def test_standalone_regeneration_is_identical_without_config_models_or_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection, metadata = fixture(joint=True)
            journal = root/'convergence/training_rewards.jsonl'
            c.prepare_reward_log(journal, 0)
            for step in range(1, 2501):
                c.append_reward(journal, step, -step/100, {name: -step/100 for name in metadata['networks']})
            c.finish(root, selection, c.DEFAULT_CONFIG, metadata)
            folder = root/'convergence'
            original = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in folder.iterdir() if p.suffix == '.png' or p.name == 'summary.json'}
            self.assertEqual(len([n for n in original if n.endswith('.png')]), 3)
            for name in original:
                if name.endswith('.png'):
                    self.assertEqual((folder/name).read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            isolated = root/'standalone';isolated.mkdir()
            shutil.copy2(ROOT/'convergence.py', isolated/'convergence.py')
            shutil.copy2(folder/'learning_data.json', isolated/'learning_data.json')
            for name in original: (folder/name).unlink()
            result = subprocess.run([sys.executable, '-B', str(isolated/'convergence.py'),
                '--input', str(isolated/'learning_data.json'), '--output', str(folder)],
                cwd=isolated, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(original, {name: hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in original})
            report = json.loads((folder/'summary.json').read_text())
            self.assertEqual(report['overall']['estimated_convergence_update'], 600)
            self.assertEqual(report['networks']['arterial_network_4_4']['final_reference_att'], 800.)


if __name__ == '__main__': unittest.main(verbosity=2)

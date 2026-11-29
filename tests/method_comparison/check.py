"""Exercise selector boundaries, five real arms, frozen input and exact recovery."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

from common import METHODS, best_record, inventory, queue_score, read, write
from run import HERE, ROOT, execute, invoke, pairing, prepare, verify


def equal(left, right):
    import numpy as np
    import torch
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError('State dictionary keys differ')
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise AssertionError('State sequence lengths differ')
        for a, b in zip(left, right):
            equal(a, b)
    elif left != right:
        raise AssertionError(f'{left!r} != {right!r}')


class SelectorChecks(unittest.TestCase):
    def test_both_objectives_and_tie(self):
        history = [{'update': 50, 'att': 300., 'queue': 2.},
                   {'update': 100, 'att': 350., 'queue': 1.},
                   {'update': 150, 'att': 300., 'queue': 1.}]
        self.assertEqual(best_record(history, 'att')['update'], 50)
        self.assertEqual(best_record(history, 'queue')['update'], 100)

    def test_each_seed_flow_constraint_and_empty_trips(self):
        reference = {'episodes': [dict(seed=1, **{'Trip Completion Rate': .8}),
                                  dict(seed=2, **{'Trip Completion Rate': 1.})]}
        report = {'episodes': [dict(seed=1, completed_vehicles=10,
                                   **{'Trip Completion Rate': .9, 'Queue Length': 1.}),
                               dict(seed=2, completed_vehicles=10,
                                   **{'Trip Completion Rate': 1., 'Queue Length': 3.})]}
        self.assertEqual(queue_score(report, reference), (2., None))
        broken = copy.deepcopy(report)
        broken['episodes'][1]['Trip Completion Rate'] = .99
        self.assertIsNone(queue_score(broken, reference)[0])
        broken['episodes'][1]['Trip Completion Rate'] = 1.
        broken['episodes'][1]['completed_vehicles'] = 0
        self.assertIsNone(queue_score(broken, reference)[0])
        broken['episodes'].reverse()
        with self.assertRaises(ValueError):
            queue_score(broken, reference)
        self.assertIsNone(best_record([{'att': None, 'update': 1}], 'att'))


def last_checkpoint(case):
    import torch
    path = sorted((case / 'train/models/checkpoints').glob('checkpoint_*.pkl'))[-1]
    return torch.load(path, map_location='cpu')


def main():
    import torch
    started = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SelectorChecks)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    before = inventory(ROOT)
    results = {'selector_boundary_tests': 2}
    output = HERE / 'checks'
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='runtime_', dir=output) as temp:
        study = Path(temp) / 'continuous'
        study.mkdir()
        protocol = prepare(study, [59], updates=2, seconds=600, interval=1, smoke=True)
        execute(study, protocol)
        results['five_methods_real_six_worker_two_updates'] = True
        results['paired_initialization_and_first_rollout'] = pairing(study, [59])
        for method in METHODS:
            case = study / 'cases' / f'{method}_seed_59'
            saved = last_checkpoint(case)
            state = saved['training_state']
            self_selection = read(case / 'selection.json')
            self_history = self_selection['history']
            for endpoint, key in [('best_att', 'att'), ('best_queue', 'queue')]:
                best = best_record(self_history, key)
                if best is None:
                    assert endpoint not in self_selection['endpoints']
                else:
                    assert self_selection['endpoints'][endpoint]['update'] == best['update']
            assert saved['completed_updates'] == 2
            assert saved['advantage_normalization'] == 'centered_std_v1'
            assert (saved['ppo']['variant'] == 'disppo') == (method == 'disppo')
            assert ('advanced_vae' in state) == (method == 'joint')
            assert ('aes' in state) == (method == 'aes')
            if 'aes' in state:
                assert state['aes']['step'] == 12
            if 'advanced_vae' in state:
                assert state['advanced_vae']['actor_steps'] == 12
            assert not list(case.rglob('ild.out'))
        results['available_endpoints_and_no_eligible_queue_paths_verified'] = True
        results['method_switches_clocks_and_no_ild_verified'] = True

        resumed = Path(temp) / 'resumed'
        resumed.mkdir()
        prepare(resumed, [59], updates=2, seconds=600, interval=1, smoke=True)
        # Copy the independently evaluated rule reference, without changing seeds.
        import shutil
        shutil.copytree(study / 'reference', resumed / 'reference')
        case = resumed / 'cases/joint_seed_59'
        invoke(resumed, case, 'train', stop_after=1, timeout=420)
        invoke(resumed, case, 'train', timeout=420)
        actual = last_checkpoint(case)
        expected = last_checkpoint(study / 'cases/joint_seed_59')
        equal(expected['model_state_dict'], actual['model_state_dict'])
        for key in ('optimizers', 'rng', 'workers', 'advanced_vae', 'comparison', 'selection'):
            equal(expected['training_state'][key], actual['training_state'][key])
        # Simulate a crash after committing but before endpoint materialization.
        (case / 'endpoints/final.pkl').unlink()
        invoke(resumed, case, 'train', timeout=420)
        recovered = torch.load(case / 'endpoints/final.pkl', map_location='cpu')
        equal(recovered['model_state_dict'], expected['model_state_dict'])
        results['resume_model_adam_rng_ema_and_both_selectors_exact'] = True
        results['completed_resume_repairs_missing_final_export'] = True
        # The same fixed budget is used before and after the intermediate stage.
        continuous4 = Path(temp) / 'continuous4'
        staged4 = Path(temp) / 'staged4'
        for folder in (continuous4, staged4):
            folder.mkdir()
            prepare(folder, [59], updates=4, seconds=600, interval=1, smoke=True)
            shutil.copytree(study / 'reference', folder / 'reference')
        straight = continuous4 / 'cases/joint_seed_59'
        stages = staged4 / 'cases/joint_seed_59'
        invoke(continuous4, straight, 'train', stop_after=4, timeout=420)
        invoke(staged4, stages, 'train', stop_after=2, timeout=420)
        assert last_checkpoint(stages)['completed_updates'] == 2
        stage2_before = {p.name: p.read_bytes() for p in (stages / 'stages/2/endpoints').glob('*.pkl')}
        invoke(staged4, stages, 'train', stop_after=4, timeout=420)
        continuous_state, staged_state = last_checkpoint(straight), last_checkpoint(stages)
        equal(continuous_state['model_state_dict'], staged_state['model_state_dict'])
        for key in ('optimizers', 'rng', 'workers', 'advanced_vae', 'comparison', 'selection'):
            equal(continuous_state['training_state'][key], staged_state['training_state'][key])
        assert stage2_before == {p.name: p.read_bytes() for p in (stages / 'stages/2/endpoints').glob('*.pkl')}
        assert read(stages / 'stages/2/selection.json')['completed_updates'] == 2
        assert read(stages / 'stages/4/selection.json')['completed_updates'] == 4
        invoke(staged4, stages, 'evaluate', 'final', stage=2, timeout=420)
        assert (stages / 'stages/2/evaluation/final/data/metrics.json').exists()
        results['fixed_budget_intermediate_stage_resume_matches_continuous'] = True
        results['earlier_stage_weights_and_evaluation_preserved'] = True
        verify(study)
        bad = study / 'cases/baseline_seed_59/config.json'
        text = bad.read_text()
        bad.write_text(text + ' ')
        try:
            verify(study)
            raise AssertionError('Mutated config accepted')
        except ValueError:
            pass
        bad.write_text(text)
        results['frozen_configuration_tamper_rejected'] = True
        # Preserve small outputs for review, then remove temporary simulation/model trees.
        shutil.copytree(study / 'reports', output / 'smoke_report', dirs_exist_ok=True)
        for method in METHODS:
            original = study / 'cases' / f'{method}_seed_59'
            for name in ('train.log', 'initialization.json', 'first_rollout.json',
                         'frozen_policy_ratio.json', 'selection.json'):
                shutil.copyfile(original / name, output / f'{method}_{name}')
    results['production_inputs_unchanged'] = inventory(ROOT) == before
    assert results['production_inputs_unchanged']
    results['performance_evidence'] = False
    results['wall_seconds'] = time.monotonic() - started
    write(output / 'verification.json', results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""Bounded checks for E's real-SUMO teacher (no training)."""
import importlib.util
from pathlib import Path
import random
import os
import json
import tempfile
import sys
import unittest
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('traffic_teacher', HERE / 'teacher.py')
teacher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(teacher)


class TeacherTests(unittest.TestCase):
    def test_alternatives_are_legal_distinct_and_exclude_reference(self):
        self.assertEqual(teacher.candidate_phases(1, 4, 2, 0), [0, 2])
        self.assertEqual(teacher.candidate_phases(0, 2, 2, 13), [1])
        self.assertEqual(teacher.candidate_phases(0, 1, 2, 0), [])
        self.assertEqual(teacher.candidate_phases(1, 4, 1, 1), [2])

    def test_label_requires_strict_real_relative_cost_margin(self):
        self.assertEqual(teacher.choose_label({0: 100., 1: 95., 2: 80.}, 0, .1), (2, .2))
        self.assertEqual(teacher.choose_label({0: 100., 1: 90.}, 0, .1), (-1, .1))
        self.assertEqual(teacher.choose_label({0: 100., 1: 110.}, 0, .01), (-1, 0.))
        self.assertEqual(teacher.choose_label({0: 0., 1: 0.}, 0, .01), (-1, 0.))
        self.assertEqual(teacher.choose_label({0: 100., 1: float('nan')}, 0, .01), (-1, 0.))

    def test_private_rng_repeats_noise_without_advancing_global_streams(self):
        python_before = random.getstate()
        numpy_before = np.random.get_state()
        torch_before = torch.random.get_rng_state().clone()
        with teacher.private_rng(311):
            first = (random.random(), np.random.rand(), torch.rand(4))
        with teacher.private_rng(311):
            second = (random.random(), np.random.rand(), torch.rand(4))
        self.assertEqual(first[:2], second[:2])
        torch.testing.assert_close(first[2], second[2])
        self.assertEqual(random.getstate(), python_before)
        self.assertEqual(np.random.get_state()[0], numpy_before[0])
        np.testing.assert_array_equal(np.random.get_state()[1], numpy_before[1])
        self.assertEqual(np.random.get_state()[2:], numpy_before[2:])
        torch.testing.assert_close(torch.random.get_rng_state(), torch_before)

    def test_frozen_policy_does_not_execute_main_collector_hooks(self):
        model = torch.nn.Linear(2, 2)
        observed = []
        model.register_forward_hook(lambda *_: observed.append('main'))
        frozen = teacher.freeze_model(model)
        frozen(torch.ones(2))
        self.assertEqual(observed, [])
        model(torch.ones(2))
        self.assertEqual(observed, ['main'])

    def test_evaluation_rejects_teacher_before_creating_output_or_connection(self):
        with self.assertRaisesRegex(ValueError, 'training-only'):
            teacher.BranchTeacher(SimpleNamespace(test=True), None, {}, '/unused')

    def test_budget_rejects_incomplete_paired_branch_comparison(self):
        env = SimpleNamespace(test=False, _teacher_snapshot_enabled=True)
        with self.assertRaisesRegex(ValueError, 'cover every paired branch'):
            teacher.BranchTeacher(env, None, dict(horizon=60, alternatives=2, max_simseconds=179), '/unused')

    def test_snapshot_hook_is_local_idempotent_and_does_not_change_other_args(self):
        class Simulator:
            def start(self, command, port=None):
                self.command, self.port = command, port
        class Env:
            test = False
            simulator = Simulator()
        env = Env()
        teacher.enable_snapshot(env)
        teacher.enable_snapshot(env)
        env.simulator.start(['sumo', '--seed', '3'], port=6000)
        self.assertEqual(env.simulator.command, ['sumo', '--seed', '3', '--save-state.rng', 'true', '--save-state.precision', '17'])
        self.assertEqual(env.simulator.port, 6000)
        self.assertEqual(env._teacher_start_command, env.simulator.command)


@unittest.skipUnless(os.environ.get('TRAFFIC_TEACHER_SUMO_SMOKE') == '1', 'opt-in real SUMO smoke')
class RealSumoTeacherTests(unittest.TestCase):
    def test_private_branches_pair_rng_preserve_main_and_keep_future_demand(self):
        sys.path.insert(0, str(HERE.parents[1]))
        from run_paths import RunPaths
        from env.matsc import MATSC_Env
        from models.Unicorn import Unicorn
        torch.set_num_threads(1)
        (HERE / 'results').mkdir(exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix='teacher_smoke_', dir=HERE / 'results'))
        torch.manual_seed(0)
        run = RunPaths(output, 'train', 'Unicorn')
        env = MATSC_Env(0, run, test=False, network='grid_network_5_5')
        teacher.enable_snapshot(env)
        branch = None
        try:
            env.random_seed = False
            env.reset()
            actions = OrderedDict((tls, 0) for tls in env.rl_tls_list)
            for _ in range(19):
                env.step(actions)
            model = Unicorn(input_dim=env.tls_obs_space, agent_dim=env.tls_agent_space,
                            int_vec_dim=env.tls_int_attr_space, actor_lr=1e-4, critic_lr=1e-4)
            actions, hidden = teacher.BranchTeacher._policy_actions(env, model, None)
            weights = {key: value.clone() for key, value in model.state_dict().items()}
            hidden_before = hidden.clone()
            rng_before = torch.random.get_rng_state().clone()
            branch = teacher.BranchTeacher(env, model, dict(horizon=30, alternatives=1, margin=.01, max_simseconds=60), output)
            original_load = branch._load
            load_count = [0]
            def audit_load(command):
                original_load(command)
                branch.connection.simulation.saveState(str(output / ('loaded_%s.xml' % load_count[0])))
                load_count[0] += 1
            branch._load = audit_load
            first = branch.label(actions, hidden, 7163)
            second = branch.label(actions, hidden, 7163)
            for labels, margins, diagnostic in (first, second):
                self.assertNotIn('error', diagnostic, diagnostic)
                self.assertTrue(diagnostic['main_state_unchanged'])
                self.assertEqual(diagnostic['simseconds'], 60)
                self.assertEqual(len(diagnostic['branches']), 2)
                self.assertEqual(diagnostic['branches'][0]['end_time'], diagnostic['main_time'] + 30)
                self.assertGreater(diagnostic['branches'][0]['cost_vehicle_seconds'], 0.)
                self.assertGreater(diagnostic['branches'][0]['min_expected_end'], 0)
                self.assertTrue(np.all(labels == -1))
                self.assertFalse(diagnostic['restore_verified'])
                self.assertIn('rerouting', diagnostic['disabled_reason'])
                self.assertEqual(labels.dtype, np.int64)
                self.assertEqual(margins.dtype, np.float32)
            self.assertEqual(first[2]['branches'], second[2]['branches'])
            np.testing.assert_array_equal(first[0], second[0])
            self.assertEqual(first[2]['starts'], 1)
            self.assertEqual(second[2]['starts'], 0)
            torch.testing.assert_close(hidden, hidden_before)
            torch.testing.assert_close(torch.random.get_rng_state(), rng_before)
            for key, value in weights.items():
                torch.testing.assert_close(model.state_dict()[key], value)
            self.assertFalse((output / 'teacher' / 'main_before.xml').exists())
            # Main advances only here, after non-perturbation assertions. This
            # independently verifies the snapshot reference against native SUMO.
            main_cost = []
            original_second = env.step_a_sumo_step
            def second_step():
                result = original_second()
                main_cost.append(len(env.simulator.vehicle.getIDList()) + len(env.simulator.simulation.getPendingVehicles()))
                return result
            env.step_a_sumo_step = second_step
            with teacher.private_rng(7163):
                env.step(actions)
                next_actions, _ = teacher.BranchTeacher._policy_actions(env, model, hidden.clone())
                env.step(next_actions)
            env.simulator.simulation.saveState(str(output / 'main_continuation.xml'))
            branch.connection.simulation.saveState(str(output / 'private_continuation.xml'))
            reference = first[2]['branches'][0]
            import xml.etree.ElementTree as ET
            main_state = ET.parse(output / 'main_continuation.xml').getroot()
            private_state = ET.parse(output / 'teacher' / 'query_00000001' / ('phase_%s_end.xml' % first[2]['reference_phase'])).getroot()
            main_vehicles = {node.get('id'): node.attrib for node in main_state.findall('vehicle')}
            private_vehicles = {node.get('id'): node.attrib for node in private_state.findall('vehicle')}
            # Record the actual physical mismatch which requires failing closed.
            differing = {}
            for vehicle_id in main_vehicles.keys() & private_vehicles.keys():
                fields = {key: [value, private_vehicles[vehicle_id].get(key)]
                          for key, value in main_vehicles[vehicle_id].items()
                          if key != 'state' and value != private_vehicles[vehicle_id].get(key)}
                if fields:
                    differing[vehicle_id] = fields
            first[2]['native_reference_check'] = dict(
                main_cost_vehicle_seconds=sum(main_cost),
                private_cost_vehicle_seconds=reference['cost_vehicle_seconds'],
                vehicle_ids_equal=main_vehicles.keys() == private_vehicles.keys(),
                physical_differences=differing,
                active_main=len(env.simulator.vehicle.getIDList()), active_private=reference['active_end'],
                future_flow_boundary_crossed=True)
            self.assertTrue(np.all(first[0] == -1))
            self.assertFalse(first[2]['restore_verified'])
            (output / 'diagnostics.json').write_text(json.dumps([first[2], second[2]], indent=2))
            print('Teacher real SUMO smoke evidence:', output)
        finally:
            if branch is not None:
                branch.close()
            env.simulator.close()


if __name__ == '__main__':
    unittest.main()

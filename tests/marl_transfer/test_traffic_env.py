"""Option execution checks without launching SUMO or modifying native sources."""
from collections import OrderedDict
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np

try:
    from .traffic_env import TrafficEnv, option_update
except ImportError:
    from traffic_env import TrafficEnv, option_update


class Signal:
    def __init__(self):
        self.phase = 0
        self.yellow = False

    def set_green_phase(self, action, duration):
        self.phase = action
        self.yellow = False

    def set_yellow_phase(self, pre_action, duration):
        self.phase = pre_action
        self.yellow = True


class ClockNative:
    """Minimal native simulator dependency; records physical signal exposure."""
    sumo_steps_yellow_phase = 5
    sumo_steps_green_phase = 15

    def __init__(self):
        self.tls_dict = OrderedDict(a=Signal(), b=Signal())
        self.rl_step = 0
        self.exposure = []

    def step_a_sumo_step(self):
        self.exposure.append([(s.phase, s.yellow) for s in self.tls_dict.values()])

    def calculate_reward(self):
        return OrderedDict(a=-3., b=-6.)

    def observe(self):
        # Native observe_ma2c_network maps real signal through action_space.index.
        if any(s.yellow for s in self.tls_dict.values()):
            raise ValueError("yellow signal has no green action_space index")
        obs = np.zeros((2, 8), np.float32)
        obs[:, 1] = [2., 0.]
        obs[:, 2] = [9., 9.]  # Outgoing stopped must not define incoming emptiness.
        obs[:, 4] = [99., 99.]  # Moving out must not be interpreted as occupancy.
        obs[:, 6] = [.9, .2]
        return OrderedDict((key, obs.copy()) for key in self.tls_dict)

    def check_terminal(self):
        return False


def adapter():
    env = TrafficEnv.__new__(TrafficEnv)
    env.env = ClockNative()
    env.method, env.n, env.ids = 'acac', 2, ['a', 'b']
    env.durations = np.array([10, 15, 20])
    env.remaining = np.zeros(2)
    env.held = np.full(2, -1, np.int64)
    env.green_elapsed = np.zeros(2)
    env.yellow_left = np.zeros(2)
    env.previous_physical = np.full(2, -1, np.int64)
    env.time = 0
    env.phase = np.tile(np.eye(2, dtype=np.float32), (2, 1, 1))
    env.valid = np.ones((2, 2), bool)
    env.move_valid = np.ones((2, 2), bool)
    env.adj = np.zeros((2, 2), np.float32)
    env.obs = np.array(list(env.env.observe().values()))
    env.ledger = dict(option_histogram=[0, 0, 0], switches=0, decisions=0,
                      node_queues=[], queue_samples=[], empty_service=0,
                      blocked_service=0, departed=0, completed=0, pending=0, teleports=0)
    env.step_rows = []
    return env


class OptionExecutionTests(unittest.TestCase):
    def test_pure_clocks_charge_yellow_only_for_a_changed_existing_phase(self):
        held, remaining, changed = option_update(np.array([-1, 2, 3]), np.array([4, 1, 0]),
                                                np.array([0., 0., 3.]), np.array([10, 15, 20]),
                                                np.array([True, True, False]))
        np.testing.assert_array_equal(held, [4, 1, 3])
        np.testing.assert_array_equal(remaining, [15, 15, 3])
        np.testing.assert_array_equal(changed, [False, False, False])
        held, remaining, changed = option_update(np.array([0]), np.array([5]),
                                                np.zeros(1), np.array([10, 15, 20]), np.ones(1, bool))
        np.testing.assert_array_equal(remaining, [25])
        self.assertTrue(changed[0])

    def test_first_selection_matches_native_no_clearance_and_all_durations_are_effective_green(self):
        for duration_index, duration in enumerate([10, 15, 20]):
            env = adapter()
            action = np.array([duration_index + 3, duration_index])
            for index in range(duration // 5):
                frame, reward, done, dt, events = env.step(action)
                np.testing.assert_allclose(reward, [-1., -2.])
                self.assertEqual(dt, 5.)
                self.assertFalse(done)
                np.testing.assert_array_equal(events, index == 0)
                np.testing.assert_allclose(frame['context'][:, 0], (index + 1) * 5 / 60)
                np.testing.assert_array_equal(frame['context'][:, 3], index == duration // 5 - 1)
            self.assertEqual(len(env.env.exposure), duration)
            self.assertTrue(all(not agent[1] for row in env.env.exposure for agent in row))
            self.assertEqual(env.ledger['switches'], 0)

    def test_changed_phase_gets_five_yellow_then_exact_green_before_next_event(self):
        env = adapter()
        env.step(np.array([0, 0])); env.step(np.array([0, 0]))
        frame, _, _, _, event = env.step(np.array([3, 0]))
        np.testing.assert_array_equal(event, True)
        np.testing.assert_allclose(frame['context'][:, 0], [0., 15 / 60])
        np.testing.assert_allclose(frame['context'][:, 1], [10 / 60, 5 / 60])
        # Observation at yellow's endpoint must already have a known next green.
        self.assertFalse(env.env.tls_dict['a'].yellow)
        frame, _, _, _, event = env.step(np.array([3, 0]))
        np.testing.assert_array_equal(event, False)
        np.testing.assert_array_equal(frame['context'][:, 3], [False, True])
        frame, _, _, _, event = env.step(np.array([3, 0]))
        np.testing.assert_array_equal(event, [False, True])
        self.assertTrue(frame['context'][0, 3])
        exposure = [row[0] for row in env.env.exposure[10:]]
        self.assertEqual(exposure, [(0, True)] * 5 + [(1, False)] * 10)
        self.assertEqual(env.ledger['switches'], 1)

    def test_held_macro_cannot_change_or_restart_before_its_own_expiry(self):
        env = adapter()
        env.step(np.array([2, 0]))
        with self.assertRaisesRegex(ValueError, 'held'):
            env.step(np.array([1, 0]))
        np.testing.assert_array_equal(env.remaining, [15., 5.])

    def test_negative_and_out_of_range_actions_raise_a_clear_error(self):
        env = adapter()
        for action in [np.array([-1, 0]), np.array([6, 0])]:
            with self.assertRaisesRegex(ValueError, 'action.*range|phase'):
                env.step(action)

    def test_diagnostics_use_incoming_stopped_and_outgoing_occupancy_channels(self):
        env = adapter()
        env._record(np.array([0, 1]))
        self.assertEqual(env.ledger['node_queues'], [[2., 2.]])
        self.assertEqual(env.ledger['empty_service'], 1)
        self.assertEqual(env.ledger['blocked_service'], 1)


@unittest.skipUnless(os.environ.get('MARL_TEST_SUMO') == '1', 'explicit real SUMO smoke only')
class NativeOptionSmokeTests(unittest.TestCase):
    def test_real_signal_exposure_and_native_fifteen_second_metric_sampling(self):
        root = Path(__file__).resolve().parents[2]
        baseline = root / 'tests/traffic_suite/results/screen_v1'
        os.environ['MARL_NATIVE_ROOT'] = str(baseline / 'native')
        os.environ['UNICORN_SETTINGS_JSON'] = json.dumps(json.loads((baseline / 'protocol.json').read_text())['config'])
        output = Path(tempfile.mkdtemp(prefix='acac_adapter_sumo_'))
        env = TrafficEnv(output, 'grid_network_5_5', 0, 'acac', 50, evaluate=True)
        try:
            env.reset(seed=2000)
            observed = []
            original = env.env.step_a_sumo_step
            def record():
                observed.append([env.env.simulator.trafficlight.getRedYellowGreenState(tls) for tls in env.ids])
                original()
            env.env.step_a_sumo_step = record
            for macro, count in [(5, 4), (0, 3), (1, 3)]:
                for _ in range(count):
                    frame, reward, done, dt, event = env.step(np.full(env.n, macro, np.int64))
                    self.assertTrue(np.isfinite(reward).all())
            self.assertTrue(done)
            self.assertEqual(env.time, 50)
            for agent in range(env.n):
                yellow = [t + 1 for t, signals in enumerate(observed) if 'y' in signals[agent]]
                self.assertEqual(yellow, [21, 22, 23, 24, 25])
            queue_samples = [row['time_sec'] for row in env.env.traffic_data if row['AQL'] is not None]
            self.assertEqual(queue_samples, [15., 30., 45.])
            summary = env.finish()
            self.assertEqual(summary['option_histogram'], [25, 25, 25])
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()

"""Deterministic signal/controller checks with the native TLS signal setters."""
from collections import OrderedDict
from pathlib import Path
import importlib.util

import numpy as np
import unittest


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).parent
native_tls = _load('timing_native_tls', HERE.parents[1] / 'env/tls.py')
timing = _load('traffic_timing', HERE / 'timing.py')


class SignalSimulator:
    def __init__(self):
        self.now = 0
        self.signal = {}
        self.history = []
        self.closed = False
        self.trafficlight = self
        self.simulation = self

    def setRedYellowGreenState(self, tls, code):
        self.signal[tls] = code

    def getRedYellowGreenState(self, tls):
        return self.signal[tls]

    def setPhaseDuration(self, tls, duration):
        pass

    def simulationStep(self):
        self.history.append((self.now, dict(self.signal)))
        self.now += 1

    def getTime(self):
        return self.now

    def close(self):
        self.closed = True


class TinyEnv:
    def __init__(self, schema=None, horizon=100):
        self.simulator = SignalSimulator()
        self.representation_schema = schema
        self.test = False
        self.max_sumo_step = horizon
        self.max_test_step = horizon
        self.tls_list = self.rl_tls_list = ['a', 'b']
        self.tls_max_movement_dim = 2
        self.tls_agent_space = 2
        self.sumo_steps_green_phase = 15
        self.sumo_steps_yellow_phase = 5
        self.initialization()
        self.reset()

    def initialization(self):
        self.tls_max_phase_dim = self.representation_schema['max_phases'] if self.representation_schema else 2
        self.tls_dict = OrderedDict()
        self.tls_action_space_n = OrderedDict()
        for key in self.tls_list:
            tls = native_tls.Tls.__new__(native_tls.Tls)
            tls.simulator = self.simulator
            tls.tls_id = key
            tls.action_space = ['Gr', 'rG']
            tls.valid_phase_list = ['Gr', 'rG']
            tls.action_space_n = 2
            tls.phase_movement_dict = OrderedDict(Gr=[1., 0.], rG=[0., 1.])
            tls.int_attr_vec = [1., 2.]
            self.tls_dict[key] = tls
            self.tls_action_space_n[key] = 2
        self._phase_features = None
        self._attribute_features = {}

    def reset_vars(self):
        self.rl_step = self.sumo_step = 0
        self.start_simulation_step = self.simulator.now
        self.pre_actions_dict = dict.fromkeys(self.tls_list)

    def reset(self):
        for tls in self.tls_dict.values():
            tls.set_green_phase(0, 15)
        self.reset_vars()
        return self.observe()

    def reset_test(self, episode, seed):
        return self.reset()

    def get_phase_vec_mask_dict(self):
        return ({k: np.eye(2) for k in self.tls_list}, {k: np.zeros(2) for k in self.tls_list})

    def get_int_attr_vec_dict(self, padding=True):
        return {k: np.tile(v.int_attr_vec, (self.tls_max_phase_dim, 1)) if padding else v.int_attr_vec for k, v in self.tls_dict.items()}

    def observe(self):
        # This is the native lookup which fails if a yellow state leaks through.
        return {k: np.array([v.action_space.index(self.simulator.trafficlight.getRedYellowGreenState(k))]) for k, v in self.tls_dict.items()}

    def calculate_reward(self):
        return {'a': -float(self.simulator.now), 'b': -2.}

    def step_a_sumo_step(self):
        self.sumo_step += 1
        self.simulator.simulationStep()

    def check_terminal(self):
        done = self.simulator.now - self.start_simulation_step >= self.max_sumo_step
        if done:
            self.simulator.close()
        return done


def installed(**kwargs):
    env = TinyEnv(**kwargs)
    timing.install_env(env, {})
    return env


class TimingTests(unittest.TestCase):
    def test_expands_phase_vectors_masks_and_safety_metadata_once(self):
        env = installed()
        vec, mask = env.get_phase_vec_mask_dict()
        assert vec['a'].shape == (6, 2)
        np.testing.assert_array_equal(vec['a'], [[1, 0]] * 3 + [[0, 1]] * 3)
        assert mask['a'].tolist() == [0] * 6
        assert env.tls_dict['a'].action_space == ['Gr'] * 3 + ['rG'] * 3
        assert env.tls_dict['a'].valid_phase_list == ['Gr'] * 3 + ['rG'] * 3
        assert env.tls_action_space_n['a'] == 6
        assert env.get_int_attr_vec_dict()['a'].shape == (6, 2)
        timing.install_env(env, {})
        assert env.tls_max_phase_dim == 6
        assert env.tls_max_movement_dim == env.tls_agent_space == 2


    def test_selected_green_duration_is_locked_and_integrates_reward_each_second(self):
        env = installed()
        _, rewards, done, info = env.step({'a': 0, 'b': 2})
        assert not done
        assert rewards['a'] == -1.
        assert np.isclose(rewards['b'], -2 / 3)
        assert env.sumo_step == 5
        mask = env.get_phase_vec_mask_dict()[1]
        assert mask['a'].tolist() == [0, 1, 1, 1, 1, 1]
        assert mask['b'].tolist() == [1, 1, 0, 1, 1, 1]
        with self.assertRaises(ValueError):
            env.step({'a': 3, 'b': 2})
        assert env.sumo_step == 5
        env.step({'a': 0, 'b': 2})
        assert env.get_phase_vec_mask_dict()[1]['a'].tolist() == [0] * 6
        assert env.get_phase_vec_mask_dict()[1]['b'].tolist() == [1, 1, 0, 1, 1, 1]


    def test_phase_change_has_five_yellow_then_ten_effective_green_seconds(self):
        env = installed()
        obs, _, _, info = env.step({'a': 3, 'b': 0})
        assert env.simulator.history == [(t, {'a': 'yr', 'b': 'Gr'}) for t in range(5)]
        assert env.simulator.signal['a'] == 'rG'
        assert obs['a'][0] == 3
        assert info[1] == .5
        env.step({'a': 3, 'b': 0})
        assert env.get_phase_vec_mask_dict()[1]['a'].tolist() == [1, 1, 1, 0, 1, 1]
        env.step({'a': 3, 'b': 0})
        assert env.get_phase_vec_mask_dict()[1]['a'].tolist() == [0] * 6
        assert all(row[1]['a'] == 'rG' for row in env.simulator.history[5:15])
        # Changing duration for the same physical phase never creates yellow.
        env.step({'a': 5, 'b': 0})
        assert all(row[1]['a'] == 'rG' for row in env.simulator.history[15:])


    def test_reset_and_reinitialization_clear_options_without_double_expansion(self):
        env = installed()
        env.step({'a': 5, 'b': 2})
        env.reset_test(1, 9)
        assert env.get_phase_vec_mask_dict()[1]['a'].tolist() == [0] * 6
        assert timing.context(env, None, None)[0, 0, 1:].tolist() == [0., 0.]
        env.initialization()
        assert env.tls_max_phase_dim == 6
        assert len(env.tls_dict['a'].action_space) == 6
        eval_env = installed(schema={'max_phases': 9})
        assert eval_env.tls_max_phase_dim == 9
        assert eval_env.get_phase_vec_mask_dict()[1]['a'].tolist() == [0] * 6 + [1] * 3


    def test_context_distinguishes_duration_candidates_and_preserves_causal_lock_state(self):
        env = installed()
        c = timing.context(env, None, None)
        assert c.shape == (2, 6, 3) and c.dtype == np.float32
        assert c[0, :, 0].tolist() == [0, .5, 1, 0, .5, 1]
        env.step({'a': 5, 'b': 2})
        c = timing.context(env, None, None)
        np.testing.assert_allclose(c[0, :, 1], .8)  # 20 green left after yellow
        np.testing.assert_allclose(c[0, :, 2], 0.)
        np.testing.assert_allclose(c[1, :, 1], .6)  # 15 green left
        np.testing.assert_allclose(c[1, :, 2], .25)


    def test_partial_final_tick_respects_horizon_even_during_yellow(self):
        env = installed(horizon=3)
        obs, rewards, done, _ = env.step({'a': 3, 'b': 0})
        assert done and env.simulator.closed
        assert env.sumo_step == 3
        assert np.isclose(rewards['a'], -6 / 15)
        assert obs['a'][0] == 0  # Yellow maps to the previous physical phase for terminal observation.
        assert env.simulator.signal['a'] == 'yr'  # Observation never edits actual simulator state.


class TimingCriticTests(unittest.TestCase):
    def inputs(self, torch):
        state = torch.arange(16, dtype=torch.float32).reshape(2, 2, 2, 2)
        phase = torch.zeros((2, 2, 9, 2))
        phase[:, :, :3, 0] = 1
        phase[:, :, 3:6, 1] = 1
        attrs = torch.ones((2, 2, 9, 2))
        neighbors = torch.zeros((2, 2, 2))
        free = torch.ones((2, 2, 9)); free[:, :, :6] = 0
        locked = torch.ones_like(free); locked[:, :, 4] = 0
        return state, phase, attrs, neighbors, free, locked

    def test_critic_reduces_physical_phases_with_equal_scale_when_free_or_locked(self):
        import torch
        native = _load('timing_native_model', HERE.parents[1] / 'models/Unicorn.py')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(81)
            critic = native.CriticNet([2, 2], 2, 2, hidden_dim=8, vae_hidden_dim=2)
            with torch.no_grad():
                critic.value_layer[2].weight.zero_()
                critic.value_layer[2].bias.fill_(2.)
            timing.install_critic(critic)
            timing.install_critic(critic)  # Never divide a second time.
            state, phase, attrs, neighbors, free, locked = self.inputs(torch)
            for mask in (free, locked):
                critic.zero_grad()
                result = critic(state, phase, attrs, mask, None, neighbors, 1)
                # Two physical candidates, value=2 each; padded phase excluded.
                torch.testing.assert_close(result[0], torch.full((2, 2, 1), 4.))
                result[0].sum().backward()
                torch.testing.assert_close(critic.value_layer[2].bias.grad, torch.tensor([8.]))

    def test_critic_keeps_joint_vae_indices_and_original_nonconstant_value_head(self):
        import torch
        native = _load('timing_native_model_vae', HERE.parents[1] / 'models/Unicorn.py')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(83)
            critic = native.CriticNet([2, 2], 2, 2, hidden_dim=8, vae_hidden_dim=2)
            state, phase, attrs, neighbors, free, locked = self.inputs(torch)
            torch.manual_seed(19)
            native_result = critic(state, phase, attrs, free, None, neighbors, 1, return_features=True)
            timing.install_critic(critic)
            torch.manual_seed(19)
            result = critic(state, phase, attrs, locked, None, neighbors, 1, return_features=True)
            torch.testing.assert_close(result[0], native_result[0] / 3)
            assert result[2].shape == (2, 2, 9, 4)
            assert result[3].shape == result[4].shape == (2, 2, 9, 2)
            # Native auxiliary tensors retain every duration joint, including
            # padding slots, for existing chosen-action auxiliary-loss indexing.
            for actual, expected in zip(result[1:], native_result[1:]):
                torch.testing.assert_close(actual, expected)


if __name__ == '__main__':
    unittest.main()

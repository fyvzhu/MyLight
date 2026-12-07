"""CPU behavioral checks for the test-only traffic Sable adaptation."""
import copy
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import torch

MODULE = Path(__file__).with_name('sable.py')
if MODULE.exists():
    _spec = importlib.util.spec_from_file_location('traffic_sable_under_test', MODULE)
    sable = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sable)
else:
    sable = None


def frame(n=3, m=4, a=3):
    rng = np.random.default_rng(18)
    phase = np.zeros((n, a, m), np.float32)
    for i in range(a):
        phase[:, i, i % m] = 1
    valid = np.ones((n, a), bool)
    valid[-1, -1] = False
    return dict(obs=rng.normal(size=(n, m, 8)).astype(np.float32),
                phase=phase, valid=valid, move_valid=np.ones((n, m), bool),
                adj=np.eye(n, dtype=np.float32), context=np.zeros((n, 4), np.float32))


class SableTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(sable, 'Sable learner has not been implemented')
        torch.set_num_threads(1)
        self.config = dict(hidden_dim=16, heads=2, ppo_epochs=2, chunk_length=2,
                           learning_rate=0.002, seed=3)
        self.learner = sable.Learner({}, self.config)

    def episode(self, length=5, terminated=False, epsilon=0.):
        frames, actions, infos, rewards = [frame()], [], [], []
        memory = None
        for t in range(length):
            action, memory, info = self.learner.act(frames[-1], memory, epsilon=epsilon)
            actions.append(action)
            infos.append(info)
            rewards.append(np.array([0.2 + t, -0.1, .3], np.float32))
            next_frame = frame()
            next_frame['obs'] = next_frame['obs'] + (t + 1) / 10
            frames.append(next_frame)
        return dict(frames=frames, actions=actions, infos=infos, rewards=rewards,
                    dt=[15.] * length, terminated=[False] * (length-1) + [terminated])

    def test_legal_actions_exact_mixture_logprob_and_retention_memory(self):
        f = frame()
        action, mem, info = self.learner.act(f, epsilon=.3)
        self.assertTrue(f['valid'][np.arange(3), action].all())
        self.assertAlmostEqual(info['joint_logprob'], sum(info['conditional_logprob']), places=5)
        replay = self.learner.evaluate_actions(f, action, None, epsilon=.3)
        np.testing.assert_allclose(replay['conditional_logprob'].detach().numpy(), info['conditional_logprob'], atol=1e-6)
        self.assertEqual(mem['step'], 1)
        self.assertEqual(np.asarray(mem['encoder']).ndim, 3)
        _, mem2, _ = self.learner.act(f, mem)
        self.assertEqual(mem2['step'], 2)
        self.assertFalse(np.allclose(mem['encoder'], mem2['encoder']))
        self.assertFalse(any(isinstance(m, torch.nn.GRU) for m in self.learner.model.modules()))
        self.assertTrue(all(not torch.is_tensor(v) or v.grad_fn is None for v in mem.values()))

    def test_chosen_movement_prefix_changes_only_later_conditionals(self):
        f = frame()
        original = np.array([0, 0, 0])
        changed = np.array([1, 0, 0])
        a = self.learner.evaluate_actions(f, original)['logits'].detach().numpy()
        b = self.learner.evaluate_actions(f, changed)['logits'].detach().numpy()
        np.testing.assert_allclose(a[0], b[0], atol=1e-7)
        self.assertGreater(np.abs(a[1] - b[1]).max(), 1e-5)
        future = self.learner.evaluate_actions(f, [0, 1, 0])['logits'].detach().numpy()
        np.testing.assert_allclose(a[:2], future[:2], atol=1e-7)

    def test_truncation_bootstrap_and_terminal_are_distinct(self):
        rewards = torch.tensor([1., 2.])
        values = torch.tensor([.2, .4, 5.])
        adv_trunc, target_trunc = sable.gae(rewards, values, [False, False], .9, .95)
        adv_term, target_term = sable.gae(rewards, values, [False, True], .9, .95)
        self.assertAlmostEqual(float(target_trunc[-1]), 6.5, places=5)
        self.assertAlmostEqual(float(target_term[-1]), 2., places=5)
        self.assertGreater(float(adv_trunc[0]), float(adv_term[0]))

    def test_ppo_updates_retention_decoder_and_restores_exactly(self):
        ep = self.episode(epsilon=.2)
        before = {k: v.clone() for k, v in self.learner.model.state_dict().items()}
        metrics = self.learner.learn([ep])
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertAlmostEqual(metrics['initial_ratio'], 1., places=5)
        self.assertGreater(metrics['grad_norm'], 0.)
        after = self.learner.model.state_dict()
        for prefix in ['encoder_retention', 'decoder_retention', 'action_embedding', 'value_head']:
            self.assertTrue(any(not torch.equal(v, after[k]) for k, v in before.items() if k.startswith(prefix)), prefix)
        state = copy.deepcopy(self.learner.state_dict())
        restored = sable.Learner({}, self.config)
        restored.load_state_dict(state)
        for learner in [self.learner, restored]:
            learner.act(frame(), state['last_memory'])
        a = self.learner.act(frame(), state['last_memory'])
        b = restored.act(frame(), state['last_memory'])
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(a[2], b[2])
        next_ep = self.episode(length=3)
        x = self.learner.learn([next_ep])
        y = restored.learn([next_ep])
        self.assertEqual(x, y)
        for k, v in self.learner.model.state_dict().items():
            torch.testing.assert_close(v, restored.model.state_dict()[k], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.learner.learn([ep])

    def test_configured_zero_clip_reports_changed_joint_policy(self):
        self.config.update(clip_ratio=0., entropy_coef=.01)
        self.learner = sable.Learner({}, self.config)
        metrics = self.learner.learn([self.episode(length=6)])
        self.assertGreater(metrics['clip_fraction'], .9)
        self.assertIn('conditional_ratio', metrics)
        self.assertIn('conditional_clip_fraction', metrics)

    def test_padding_and_action_memory_do_not_reset_at_chunk_boundaries(self):
        f = frame()
        f['move_valid'][:, -1] = False
        a, memory, _ = self.learner.act(f, evaluate=True)
        changed = copy.deepcopy(f)
        changed['obs'][:, -1, :] = 10000.
        original_logits = self.learner.evaluate_actions(f, a)['logits']
        changed_logits = self.learner.evaluate_actions(changed, a)['logits']
        torch.testing.assert_close(original_logits, changed_logits)
        fresh = self.learner.evaluate_actions(f, a)
        recurrent = self.learner.evaluate_actions(f, a, memory)
        self.assertGreater(float((fresh['logits']-recurrent['logits']).abs().max()), 1e-5)
        altered = copy.deepcopy(memory)
        altered['decoder'][:] = 0
        cleared = self.learner.evaluate_actions(f, a, altered)
        self.assertGreater(float((cleared['logits']-recurrent['logits']).abs().max()), 1e-5)

    def test_source_conditional_ppo_surrogate_and_joint_control(self):
        new = torch.log(torch.tensor([[1.5, .5], [1.1, 1.1]]))
        old = torch.zeros_like(new)
        advantages = torch.tensor([1., -1.])
        conditional = sable.ppo_actor_loss(new, old, advantages, .2)
        joint = sable.ppo_actor_loss(new, old, advantages, .2, mode='joint')
        expected = -torch.minimum(new.exp()*advantages[:, None],
                                  new.exp().clamp(.8, 1.2)*advantages[:, None]).mean()
        torch.testing.assert_close(conditional, expected)
        self.assertGreater(float((conditional-joint).abs()), .01)
        metrics = self.learner.learn([self.episode(length=3)])
        self.assertEqual(metrics['clip_mode_joint'], 0.)

    def test_eval_samples_reproducibly_and_determinism_is_opt_in(self):
        f = frame()
        self.learner.generator.manual_seed(2026)
        first = [self.learner.act(f, evaluate=True)[0].tolist() for _ in range(12)]
        self.assertGreater(len(set(tuple(x) for x in first)), 1)
        self.learner.generator.manual_seed(2026)
        second = [self.learner.act(f, evaluate=True)[0].tolist() for _ in range(12)]
        self.assertEqual(first, second)
        deterministic = sable.Learner({}, dict(self.config, deterministic_eval=True))
        actions = [deterministic.act(f, evaluate=True)[0].tolist() for _ in range(8)]
        self.assertEqual(len(set(tuple(x) for x in actions)), 1)

    def test_gradient_clip_alias_matches_explicit_setting(self):
        config = dict(self.config, grad_clip=.03)
        alias = sable.Learner({}, config)
        explicit = sable.Learner({}, dict(self.config, max_grad_norm=.03))
        ep = self.episode(length=3)
        alias.learn([ep]); explicit.learn([ep])
        for key, value in alias.model.state_dict().items():
            torch.testing.assert_close(value, explicit.model.state_dict()[key], rtol=0, atol=0)

    def test_variable_traffic_dt_uses_fifteen_second_discount_reference(self):
        ep = self.episode(length=1)
        ep['dt'] = [30.]
        _, targets, _, _ = self.learner._prepare(ep)
        with torch.no_grad():
            r = self.learner.evaluate_actions(ep['frames'][0], ep['actions'][0])
            _, _, bootstrap, _ = self.learner.model.encode(
                self.learner._frame(ep['frames'][1]), r['memory'])
        expected = np.asarray(ep['rewards'][0]).mean() + .99**2*float(bootstrap)
        self.assertAlmostEqual(float(targets[0]), expected, places=6)

    def test_sampling_generator_is_portable_cpu_state(self):
        self.assertEqual(str(self.learner.generator.device), 'cpu')
        state = copy.deepcopy(self.learner.state_dict())
        restored = sable.Learner({}, self.config, device='cpu')
        restored.load_state_dict(state)
        np.testing.assert_array_equal(self.learner.act(frame())[0], restored.act(frame())[0])

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_cpu_checkpoint_transfer_and_sampling_both_directions(self):
        cpu = sable.Learner({}, self.config, device='cpu')
        gpu = sable.Learner({}, self.config, device='cuda')
        self.assertEqual(str(gpu.generator.device), 'cpu')
        gpu.load_state_dict(cpu.state_dict())
        gpu.act(frame())
        ep = self.episode(length=3)
        gpu.learn([ep])
        state = gpu.state_dict()
        cpu.load_state_dict(state)
        action, _, _ = cpu.act(frame())
        self.assertTrue(frame()['valid'][np.arange(3), action].all())
        cpu_state = cpu.state_dict()
        gpu.load_state_dict(cpu_state)
        action, memory, info = gpu.act(frame())
        self.assertTrue(frame()['valid'][np.arange(3), action].all())
        self.assertTrue(np.isfinite(info['joint_logprob']))
        self.assertEqual(memory['step'], 1)

    def test_invalid_actions_and_missing_rollout_data_fail_loudly(self):
        f = frame()
        f['valid'][0] = False
        with self.assertRaisesRegex(ValueError, 'legal'):
            self.learner.act(f)
        ep = self.episode()
        ep['infos'][0].pop('conditional_logprob')
        with self.assertRaisesRegex(ValueError, 'rollout'):
            self.learner.learn([ep])


if __name__ == '__main__':
    unittest.main()

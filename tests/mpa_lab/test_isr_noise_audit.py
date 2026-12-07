"""Small CPU-only checks; no simulator, Ray, training, or checkpoint writes."""
import importlib.util
from pathlib import Path
import unittest
import torch

HERE = Path(__file__).resolve().parent


class AuditTests(unittest.TestCase):
    def setUp(self):
        path = HERE / 'isr_noise_audit.py'
        self.assertTrue(path.exists(), 'ISR noise audit helper has not been implemented')
        spec = importlib.util.spec_from_file_location('audit_under_test', path)
        self.audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.audit)

    def test_identical_policies_with_masked_phase(self):
        p = torch.tensor([[.7, .3, 0.], [.2, .8, 0.]])
        arrays = self.audit.metric_arrays(p, p, torch.tensor([0, 1]), torch.tensor([1., -1.]))
        result = self.audit.summarize(arrays)
        self.assertEqual(result['ratio_mean'], 1.)
        for key in ('ratio_std', 'ratio_abs_error', 'outside_fraction', 'policy_tv',
                    'full_policy_kl', 'surrogate_truncation_fraction'):
            self.assertEqual(result[key], 0., key)

    def test_outside_bounds_is_not_actual_surrogate_truncation(self):
        p = torch.tensor([[.8, .2], [.8, .2]])
        q = torch.tensor([[.4, .6], [.4, .6]])
        actions = torch.tensor([0, 1])
        result = self.audit.summarize(self.audit.metric_arrays(p, q, actions, torch.tensor([1., -1.])))
        self.assertAlmostEqual(result['ratio_mean'], 1.75, places=5)
        self.assertAlmostEqual(result['ratio_std'], 1.25, places=5)
        self.assertEqual(result['outside_fraction'], 1.)
        self.assertEqual(result['surrogate_truncation_fraction'], 0.)
        result = self.audit.summarize(self.audit.metric_arrays(p, q, actions, torch.tensor([-1., 1.])))
        self.assertEqual(result['surrogate_truncation_fraction'], 1.)

    def test_bad_probability_and_action_rejected(self):
        p = torch.tensor([[.8, .2]])
        for bad in (torch.tensor([[float('nan'), 0.]]), torch.tensor([[-.1, 1.1]]),
                    torch.tensor([[0., 0.]]), torch.tensor([[.3, .3]])):
            with self.assertRaises(ValueError):
                self.audit.metric_arrays(p, bad, torch.tensor([0]))
        with self.assertRaises(ValueError):
            self.audit.metric_arrays(p, p, torch.tensor([2]))

    def test_inverse_cdf_respects_mask_and_boundary(self):
        p = torch.tensor([[0., .2, .8], [0., .2, .8], [0., .2, .8]])
        actions = self.audit.sample_actions(p, torch.tensor([0., .2, .99999]))
        self.assertEqual(actions.tolist(), [1, 2, 2])

    def test_native_full_history_replay_and_all_phase_noise(self):
        # Use the real native Actor, not an imitation of its reparameterization.
        spec = importlib.util.spec_from_file_location('native_audit_test', HERE.parents[1] / 'models/Unicorn.py')
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        with torch.random.fork_rng():
            torch.manual_seed(17)
            actor = native.ActorNet([12, 8], 2, 55).eval()
            bank = dict(observations=torch.randn(6, 2, 12, 8), phase=torch.randn(2, 3, 12),
                        attrs=torch.randn(2, 3, 55), masks=torch.zeros(2, 3))
            e1 = torch.randn(6, 2, 3, 20)
            e2 = torch.randn_like(e1)
            before = {k: v.clone() for k, v in actor.state_dict().items()}
            rng = torch.get_rng_state().clone()
            with torch.no_grad():
                old = self.audit.forward_history(actor, bank, e1, stepwise=True)
                reused = self.audit.forward_history(actor, bank, e1, stepwise=False)
                fresh = self.audit.forward_history(actor, bank, e2, stepwise=False)
                # Chosen phase has identical latent noise, competitors do not.
                partial = e2.clone(); partial[:, :, 0] = e1[:, :, 0]
                partial_p = self.audit.forward_history(actor, bank, partial, stepwise=False)
            self.assertLess(float((old - reused).abs().max()), 2e-6)
            self.assertGreater(float((old - fresh).abs().max()), 1e-6)
            self.assertGreater(float((old[:, :, 0] - partial_p[:, :, 0]).abs().max()), 1e-6)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(all(torch.equal(before[k], v) for k, v in actor.state_dict().items()))
            with self.assertRaises(ValueError):
                self.audit.forward_history(actor, bank, e1[:, :, :1], stepwise=False)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

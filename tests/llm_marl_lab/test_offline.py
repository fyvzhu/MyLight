"""Behavior tests for the test-only MAICC/DoF traffic adaptations."""
import copy
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import torch

MODULE = Path(__file__).with_name('offline.py')


def fixture(seed=0, length=5):
    rng = np.random.default_rng(seed)
    frames = []
    for t in range(length + 1):
        obs = rng.uniform(0, 2, (2, 3, 8)).astype('float32')
        phase = np.array([[[1, 0, 0], [0, 1, 1], [1, 1, 0]]] * 2, dtype='float32')
        frames.append(dict(obs=obs, phase=phase, valid=np.array([[1, 1, 0], [0, 1, 1]], bool),
                           move_valid=np.ones((2, 3), bool), adj=np.eye(2, dtype='float32'),
                           context=np.full((2, 4), t / 10, dtype='float32')))
    return dict(frames=frames, actions=np.tile([[0, 1]], (length, 1)),
                rewards=rng.normal(size=(length, 2)).astype('float32'),
                infos=[{} for _ in range(length)], dt=np.ones(length),
                terminated=np.array([False] * (length-1) + [True]), split='train')


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MODULE.exists(), 'offline learners have not been implemented')
        spec = importlib.util.spec_from_file_location('lab_offline_test', MODULE)
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        self.data = [fixture(0), fixture(1), fixture(2)]
        self.config = dict(hidden_dim=12, embedding_updates=1, memory_capacity=20,
                           sequence_length=4, diffusion_horizon=3, diffusion_steps=3, seed=7, deterministic_eval=True)
        torch.set_num_threads(1)

    def make(self, cls):
        return cls(dict(n_agents=2, n_actions=3), self.config)

    def test_both_learn_and_resume_the_next_update_exactly(self):
        # Missing optimizer/RNG/bank/stage state breaks continuation equivalence.
        for cls in (self.mod.MAICCLearner, self.mod.DoFLearner):
            a = self.make(cls)
            a.ingest_dataset(self.data)
            initial = {k: v.detach().clone() for k, v in a.model.named_parameters()}
            for _ in range(4):
                metrics = a.learn(self.data[:2])
                self.assertTrue(all(np.isfinite(float(v)) for v in metrics.values()))
            self.assertTrue(any(not torch.equal(v, initial[k]) for k, v in a.model.named_parameters()))
            state = copy.deepcopy(a.state_dict())
            b = self.make(cls)
            b.load_state_dict(state)
            ma, mb = a.learn(self.data[1:]), b.learn(self.data[1:])
            self.assertEqual(ma, mb)
            for pa, pb in zip(a.model.parameters(), b.model.parameters()):
                self.assertTrue(torch.equal(pa, pb))
            frame = copy.deepcopy(self.data[0]['frames'][0])
            frame['valid'] = np.array([[0, 1, 0], [0, 0, 1]], bool)
            actions, memory, info = a.act(frame, epsilon=1.0)
            np.testing.assert_array_equal(actions, [1, 2])
            self.assertTrue(all(np.isfinite(float(v)) for v in info.values()))
            self.assertIsNotNone(memory)

    def test_maicc_retrieval_excludes_query_episode_and_heldout(self):
        a = self.make(self.mod.MAICCLearner)
        a.ingest_dataset(self.data)
        for _ in range(3):
            metrics = a.learn(self.data[:1])
        self.assertGreater(metrics['retrieval_count'], 0)
        self.assertEqual(metrics['retrieval_self_matches'], 0)
        state = copy.deepcopy(a.state_dict())
        heldout = fixture(99)
        heldout['split'] = 'validation'
        with self.assertRaises(ValueError):
            a.ingest_dataset([heldout])
        b = self.make(self.mod.MAICCLearner)
        b.load_state_dict(state)
        frame = copy.deepcopy(self.data[0]['frames'][0])
        action, memory, info = a.act(frame, evaluate=True)
        frame['future_return'] = 1e12
        frame['future_actions'] = np.full((20, 2), 2)
        action2, memory2, info2 = b.act(frame, evaluate=True)
        np.testing.assert_array_equal(action, action2)
        self.assertEqual(info, info2)
        np.testing.assert_allclose(memory['history'], memory2['history'])

    def test_maicc_alignment_and_retrieved_policy_have_distinct_gradients(self):
        a = self.make(self.mod.MAICCLearner)
        a.ingest_dataset(self.data)
        m0 = a.learn(self.data)
        central = copy.deepcopy(a.model.central.state_dict())
        m1 = a.learn(self.data)
        self.assertGreater(m0['central_grad_norm'], 0)
        self.assertGreater(m1['alignment_grad_norm'], 0)
        for k, v in central.items():
            self.assertTrue(torch.equal(v, a.model.central.state_dict()[k]))
        m2 = a.learn(self.data)
        self.assertGreater(m2['policy_grad_norm'], 0)
        self.assertGreater(m2['retrieval_count'], 0)

    def test_dof_diffusion_denoises_multistep_factors_and_inverse_model(self):
        a = self.make(self.mod.DoFLearner)
        a.ingest_dataset(self.data)
        m = a.learn(self.data)
        self.assertGreater(m['diffusion_loss'], 0)
        self.assertGreater(m['diffusion_grad_norm'], 0)
        self.assertGreater(m['inverse_grad_norm'], 0)
        # Cross-agent inputs cannot alter a decentralized noise factor.
        x = torch.zeros((1, 3, 2, 20))
        other = x.clone()
        other[:, :, 1] = 100
        r = torch.ones((1, 2, 1))
        with torch.no_grad():
            e1 = a.predict_noise(x, torch.tensor([1]), r)
            e2 = a.predict_noise(other, torch.tensor([1]), r)
        self.assertTrue(torch.equal(e1[:, :, 0], e2[:, :, 0]))
        self.assertFalse(torch.equal(e1[:, :, 1], e2[:, :, 1]))
        _, _, info = a.act(self.data[0]['frames'][0], evaluate=True)
        self.assertEqual(info['denoising_steps'], 3)
        self.assertGreaterEqual(info['planned_realizability_error'], 0)
        frame = self.data[0]['frames'][1]
        _, memory, _ = a.act(self.data[0]['frames'][0], evaluate=True)
        _, _, info = a.act(frame, memory, evaluate=True)
        self.assertGreaterEqual(info['executed_prediction_error'], 0)

    def test_phase_permutation_changes_indices_not_served_movements(self):
        for cls in (self.mod.MAICCLearner, self.mod.DoFLearner):
            a = self.make(cls)
            a.ingest_dataset(self.data)
            b = self.make(cls)
            b.load_state_dict(copy.deepcopy(a.state_dict()))
            frame = copy.deepcopy(self.data[0]['frames'][0])
            perm = np.array([2, 0, 1])
            modified = copy.deepcopy(frame)
            modified['phase'] = frame['phase'][:, perm]
            modified['valid'] = frame['valid'][:, perm]
            acts, _, _ = a.act(frame, evaluate=True)
            acts2, _, _ = b.act(modified, evaluate=True)
            np.testing.assert_array_equal(acts, perm[acts2])

    def test_maicc_policy_only_supervises_causal_prefix_final_action(self):
        a = self.make(self.mod.MAICCLearner)
        a.ingest_dataset(self.data)
        a.learn(self.data)
        a.learn(self.data)
        outputs = []
        def retain(module, inputs, output):
            output.retain_grad()
            outputs.append(output)
        handle = a.model.policy_query.register_forward_hook(retain)
        a.learn(self.data)
        handle.remove()
        for output in outputs:
            self.assertEqual(float(output.grad[:, :-1].abs().sum()), 0.)
            self.assertGreater(float(output.grad[:, -1].abs().sum()), 0.)

    def test_central_encoder_retains_agent_specific_context(self):
        a = self.make(self.mod.MAICCLearner)
        seen = []
        handle = a.model.central.register_forward_pre_hook(lambda module, args: seen.append(args[0].detach().clone()))
        a.learn(self.data)
        handle.remove()
        self.assertTrue(all(x.shape[0] == 2 for x in seen))
        self.assertTrue(any(not torch.equal(x[0], x[1]) for x in seen))

    def test_bank_covers_later_corpus_and_empirical_negative_return_target(self):
        data = [fixture(i) for i in range(30)]
        for ep in data:
            ep['rewards'] = -np.ones_like(ep['rewards'])
        cfg = dict(self.config, target_return=None, target_return_quantile=.9)
        for cls in (self.mod.MAICCLearner, self.mod.DoFLearner):
            a = cls(dict(n_agents=2, n_actions=3), cfg)
            a.ingest_dataset(data)
            identities = {r['identity'] for r in a.bank}
            self.assertIn(self.mod._episode_id(data[-1]), identities)
            if cls is self.mod.DoFLearner:
                _, _, info = a.act(data[0]['frames'][0], evaluate=True)
                self.assertLess(info['target_return'], 0.)
                metrics = a.learn(data)
                self.assertGreater(metrics['data_factor_grad_norm'], 0)
                self.assertGreater(metrics['data_factor_loss'], 0)

    def test_heldout_diagnosis_preserves_models_bank_and_private_rng(self):
        for cls in (self.mod.MAICCLearner, self.mod.DoFLearner):
            a = self.make(cls)
            a.ingest_dataset(self.data)
            a.learn(self.data)
            heldout = fixture(91)
            heldout['split'] = 'validation'
            b = self.make(cls)
            b.load_state_dict(copy.deepcopy(a.state_dict()))
            metrics = a.diagnose([heldout])
            self.assertGreater(metrics['diagnostic_samples'], 0)
            self.assertTrue(all(np.isfinite(float(v)) for v in metrics.values()))
            self.assertEqual(a.state_dict()['seen'], b.state_dict()['seen'])
            self.assertEqual(a.learn(self.data), b.learn(self.data))
            a.reset_sampling_seed(190)
            b.reset_sampling_seed(190)
            frame = self.data[0]['frames'][0]
            for _ in range(3):
                aa, _, _ = a.act(frame, evaluate=False)
                ba, _, _ = b.act(frame, evaluate=False)
                np.testing.assert_array_equal(aa, ba)

    def test_maicc_transformer_is_causal_and_gaussian_reconstruction_trains(self):
        a = self.make(self.mod.MAICCLearner)
        a.ingest_dataset(self.data)
        self.assertIsInstance(a.model.local.encoder, torch.nn.TransformerEncoder)
        inputs = torch.zeros((2, 4, 31))
        future = inputs.clone()
        future[:, 2:] = 100
        before = a.model.local(inputs)[0]
        after = a.model.local(future)[0]
        torch.testing.assert_close(before[:, :2], after[:, :2], atol=1e-6, rtol=1e-6)
        self.assertFalse(torch.allclose(before[:, 2:], after[:, 2:]))
        metrics = a.learn(self.data)
        self.assertGreater(metrics['central_gaussian_nll'], 0.)
        self.assertGreater(metrics['central_variance_grad_norm'], 0.)

    def test_maicc_retrieved_demonstration_tokens_change_policy_conditioning(self):
        a = self.make(self.mod.MAICCLearner)
        a.ingest_dataset(self.data[:1])
        frame = self.data[0]['frames'][0]
        outputs = []
        handle = a.model.policy_query.register_forward_hook(lambda module, args, output: outputs.append(output.detach().clone()))
        a.act(frame, evaluate=True)
        # This historical reward is absent from the CEM key's causal inputs,
        # but must be present as a retrieved demonstration token in the policy.
        for record in a.bank:
            record['rewards'][-1] += 30
        a.act(frame, evaluate=True)
        handle.remove()
        self.assertFalse(torch.allclose(outputs[0], outputs[1]))
        self.assertIsInstance(a.model.policy.encoder, torch.nn.TransformerEncoder)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cross_device_checkpoint_preserves_portable_noise_stream_and_legal_actions(self):
        for cls in (self.mod.MAICCLearner, self.mod.DoFLearner):
            cuda = cls(dict(n_agents=2, n_actions=3), self.config, 'cuda')
            cuda.ingest_dataset(self.data)
            cuda.learn(self.data)
            cpu = self.make(cls)
            cpu.load_state_dict(copy.deepcopy(cuda.state_dict()))
            expected_rng = torch.Generator(device='cpu').get_state().numel()
            self.assertEqual(cuda.state_dict()['torch_rng'].numel(), expected_rng)
            frame = self.data[0]['frames'][0]
            actions, _, _ = cpu.act(frame, evaluate=True)
            self.assertTrue(frame['valid'][np.arange(2), actions].all())
            cuda.load_state_dict(copy.deepcopy(cpu.state_dict()))
            actions, _, _ = cuda.act(frame, evaluate=True)
            self.assertTrue(frame['valid'][np.arange(2), actions].all())
            # The advancing GPU inference noise stream remains loadable on CPU.
            cpu.load_state_dict(copy.deepcopy(cuda.state_dict()))
            metrics = cpu.learn(self.data)
            self.assertTrue(all(np.isfinite(float(v)) for v in metrics.values()))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_constructing_offline_models_does_not_reseed_global_cuda_rng(self):
        torch.cuda.manual_seed_all(937)
        state = torch.cuda.get_rng_state().clone()
        for cls in (self.mod.MAICCLearner, self.mod.DoFLearner):
            cls(dict(n_agents=2, n_actions=3), self.config, 'cuda')
            self.assertTrue(torch.equal(state, torch.cuda.get_rng_state()))

    def test_rejects_missing_legal_phase_and_bounds_bank(self):
        for cls in (self.mod.MAICCLearner, self.mod.DoFLearner):
            a = self.make(cls)
            a.ingest_dataset([fixture(i) for i in range(30)])
            self.assertLessEqual(len(a.bank), 20)
            frame = copy.deepcopy(self.data[0]['frames'][0])
            frame['valid'][0] = False
            with self.assertRaises(ValueError):
                a.act(frame)


if __name__ == '__main__':
    unittest.main()

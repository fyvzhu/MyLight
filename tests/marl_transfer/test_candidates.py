"""Short CPU contract/algorithm checks; no SUMO or training jobs are launched."""
import copy
import json
import numpy as np
import unittest
import torch

try:
    from .candidate_learners import S2QLearner, TRAMALearner
except ImportError:
    from candidate_learners import S2QLearner, TRAMALearner

SPEC = dict(n_agents=2, n_movements=3, n_actions=3, feature_dim=8, hidden_dim=12)
CFG = dict(hidden_dim=12, lr=1e-3, target_interval=2, seed=7,
           warmup_updates=0, n_classes=2, n_codes=4, latent_dim=6)


def frame(seed=0):
    rng = np.random.RandomState(seed)
    return dict(obs=rng.randn(2, 3, 8).astype('float32'),
                phase=np.tile(np.eye(3, dtype='float32'), (2, 1, 1)),
                valid=np.array([[True, False, True], [False, True, False]]),
                move_valid=np.array([[True, True, False], [True, True, True]]),
                adj=np.array([[0, 1], [0, 0]], dtype='float32'),
                context=np.zeros((2, 4), dtype='float32'))


def episode(seed=0, terminal=False):
    return dict(frames=[frame(seed+i) for i in range(4)],
                actions=np.array([[0, 1], [2, 1], [0, 1]]),
                rewards=-np.ones((3, 2), dtype='float32'),
                terminated=np.array([False, False, terminal]),
                dt=np.array([15., 5., 20.]), infos=[{}, {}, {}])


def test_legal_actions_recurrence_and_complete_resume(cls):
    torch.manual_seed(1)
    learner = cls(SPEC, CFG)
    actions, memory, _ = learner.act(frame(), epsilon=1)
    assert frame()['valid'][np.arange(2), actions].all()
    _, memory2, _ = learner.act(frame(1), memory, epsilon=0)
    assert memory2 is not memory
    frames = [learner._frame(f) for f in episode()['frames']]
    executed = torch.as_tensor(episode()['actions'])
    with torch.no_grad():
        unrolled = learner._unroll(learner.model, frames, executed)
        if cls is S2QLearner:
            h = [learner._zero() for _ in range(3)]
            for t, f in enumerate(frames):
                previous = learner._previous(None if t == 0 else executed[t-1])
                outputs = [net(f, state, previous) for net, state in zip(learner.model.agents, h)]
                h = [o[1] for o in outputs]
                assert all(torch.equal(o[0], unrolled[t][0][k][0]) for k, o in enumerate(outputs))
        else:
            h = learner._zero()
            for t, f in enumerate(frames):
                q, h, _, _ = learner.model.agent(f, h, learner._previous(None if t == 0 else executed[t-1]))
                assert torch.equal(q, unrolled[t][0])
    before = copy.deepcopy(learner.model.state_dict())
    metrics = learner.learn([episode(), episode(20, True)])
    json.dumps(metrics, allow_nan=False)
    assert any(not torch.equal(before[k], v) for k, v in learner.model.state_dict().items())
    rng_before_eval = copy.deepcopy(learner.rng.get_state())
    learner.act(frame(3), evaluate=True)
    rng_after_eval = learner.rng.get_state()
    assert np.array_equal(rng_before_eval[1], rng_after_eval[1])
    assert rng_before_eval[2:] == rng_after_eval[2:]
    state = copy.deepcopy(learner.state_dict())
    restored = cls(SPEC, CFG)
    restored.load_state_dict(state)
    assert np.array_equal(learner.act(frame(3), evaluate=True)[0],
                          restored.act(frame(3), evaluate=True)[0])
    assert np.array_equal(learner.act(frame(4), epsilon=1)[0],
                          restored.act(frame(4), epsilon=1)[0])
    first = learner.learn([episode(2), episode(22)])
    second = restored.learn([episode(2), episode(22)])
    assert all(abs(first[k] - second[k]) < 1e-6 for k in first)
    for k, value in learner.model.state_dict().items():
        assert torch.equal(value, restored.model.state_dict()[k]), k
    for k, value in learner.target.state_dict().items():
        assert torch.equal(value, restored.target.state_dict()[k]), k


def test_padding_mask_and_empty_legal_error(cls):
    learner = cls(SPEC, CFG)
    a = frame()
    b = copy.deepcopy(a)
    b['obs'][0, 2] = 1e6
    assert np.array_equal(learner.act(a, evaluate=True)[0], learner.act(b, evaluate=True)[0])
    b['valid'][0] = False
    with unittest.TestCase().assertRaisesRegex(ValueError, 'legal'):
        learner.act(b)


def test_s2q_rank_suppression_positive_and_three_independent_targets():
    learner = S2QLearner(SPEC, CFG)
    suppression = learner._suppression(torch.tensor([-100., 0., 20.]))
    assert (suppression > 0).all()
    assert suppression.max() <= learner.suppression_alpha * learner.suppression_cap
    assert len(learner.model.agents) == len(learner.target.agents) == 3
    assert len({id(next(a.parameters())) for a in learner.model.agents}) == 3
    _, memory, info = learner.act(frame(), evaluate=True)
    assert info['candidate'] == 0
    assert memory['q0_episode']
    metrics = learner.learn([episode()])
    assert all(f'candidate_{i}_loss' in metrics for i in range(3))
    assert metrics['selector_loss'] >= 0


def test_trama_vq_clustering_and_class_embedding_td_gradient():
    learner = TRAMALearner(SPEC, CFG)
    metrics = learner.learn([episode(), episode(30)])
    assert metrics['vq_loss'] >= 0
    assert metrics['cluster_ready'] == 1
    assert metrics['class_embedding_grad'] > 0
    assert 'class_collapse' in metrics
    assert len(learner.trajectory_bank) >= 2
    # Deployment uses only local prefix recurrence, never a pseudo-label in infos.
    f = frame()
    _, _, info = learner.act(f, evaluate=True)
    assert 'predicted_classes' in info and 'trajectory_label' not in info
    # Local execution cannot read another junction's observation or global graph.
    changed = copy.deepcopy(f)
    changed['obs'][1] = 999
    changed['adj'][:] = 42
    with torch.no_grad():
        first = learner.model.agent(learner._frame(f), learner._zero(), learner._previous())
        second = learner.model.agent(learner._frame(changed), learner._zero(), learner._previous())
    assert torch.equal(first[0][0], second[0][0])
    assert torch.equal(first[3][0], second[3][0])


def test_physical_time_discount_and_terminal_bootstrap(cls):
    learner = cls(SPEC, dict(CFG, gamma=.81))
    result = learner._td_target(torch.tensor(-2.), torch.tensor(10.), False, 5.)
    assert abs(result.item() - (-2 + .81**(5/15)*10)) < 1e-5
    assert learner._td_target(torch.tensor(-2.), torch.tensor(10.), True, 15.).item() == -2


class CandidateTests(unittest.TestCase):
    def test_recurrence_resume_masks_and_discount(self):
        for cls in (S2QLearner, TRAMALearner):
            for test in (test_legal_actions_recurrence_and_complete_resume,
                         test_padding_mask_and_empty_legal_error,
                         test_physical_time_discount_and_terminal_bootstrap):
                with self.subTest(learner=cls.__name__, check=test.__name__):
                    test(cls)

    def test_s2q_objectives(self):
        test_s2q_rank_suppression_positive_and_three_independent_targets()

    def test_trama_objectives(self):
        test_trama_vq_clustering_and_class_embedding_td_gradient()


if __name__ == '__main__':
    unittest.main()

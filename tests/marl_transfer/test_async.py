"""ACAC's observable option and on-policy contracts, without a simulator."""
import copy
from types import SimpleNamespace

import numpy as np
import unittest
import torch

try:
    from .async_learner import ACACLearner, event_gae
except ImportError:
    from async_learner import ACACLearner, event_gae


def fixture(n=2, h=16):
    spec = SimpleNamespace(n_agents=n, n_movements=3, n_actions=6,
                           feature_dim=8, hidden_dim=h)
    phase = np.zeros((n, 6, 3), dtype=np.float32)
    phase[:, :3, 0] = 1
    phase[:, 3:, 1:] = 1
    frame = SimpleNamespace(obs=np.ones((n, 3, 8), np.float32), phase=phase,
                            valid=np.ones((n, 6), bool),
                            move_valid=np.ones((n, 3), bool),
                            adj=np.eye(n, dtype=np.float32),
                            context=np.tile([0., 0., 0., 1.], (n, 1)).astype(np.float32))
    return spec, frame


def episode(learner, length=4, terminal=False):
    _, base = fixture(learner.n_agents, learner.hidden_dim)
    frames, actions, infos = [], [], []
    memory = None
    for t in range(length + 1):
        frame = copy.deepcopy(base)
        frame.context[:, 2] = t * 5 / 3600
        frame.context[:, 3] = t % 2 == 0
        frame.context[:, 1] = 0 if t % 2 == 0 else 5 / 60
        frames.append(frame)
        if t < length:
            action, memory, info = learner.act(frame, memory)
            actions.append(action)
            infos.append(info)
    done = np.zeros(length, bool)
    done[-1] = terminal
    return SimpleNamespace(frames=frames, actions=np.array(actions),
                           rewards=np.full((length, learner.n_agents), -1., np.float32),
                           dt=np.full(length, 5.), terminated=done, infos=infos,
                           events=np.stack([f.context[:, 3] > .5 for f in frames[:-1]]))


def test_nondecision_keeps_action_and_local_history_despite_new_observations():
    spec, frame = fixture()
    learner = ACACLearner(spec, {"seed": 7})
    action, memory, _ = learner.act(frame)
    held = copy.deepcopy(frame)
    held.context[:, 3] = [0, 1]
    held.obs[:] = 100
    action2, memory2, _ = learner.act(held, memory)
    assert action2[0] == action[0]
    np.testing.assert_array_equal(memory2["hidden"][0], memory["hidden"][0])
    assert not np.array_equal(memory2["hidden"][1], memory["hidden"][1])


def test_sampling_and_replayed_logprob_use_identical_legal_epsilon_distribution():
    spec, frame = fixture()
    learner = ACACLearner(spec, {"seed": 8})
    frame.valid[:] = False
    frame.valid[:, [1, 5]] = True
    action, _, info = learner.act(frame, epsilon=.35)
    assert np.all(np.isin(action, [1, 5]))
    replay = learner.evaluate_episode(SimpleNamespace(frames=[frame], actions=action[None],
                                                     infos=[info]))
    np.testing.assert_allclose(replay["logp"].detach().numpy()[0], info["old_logp"], atol=1e-7)
    np.testing.assert_allclose(np.exp(replay["logp"].detach().numpy()[0] - info["old_logp"]), 1., atol=1e-7)
    assert torch.isfinite(replay["entropy"]).all()
    assert (replay["entropy"] <= np.log(2) + 1e-6).all()


def test_option_credit_integrates_held_rewards_and_seconds_then_bootstraps():
    rewards = np.array([[1.], [2.], [3.], [4.]])
    events = np.array([[1], [0], [1], [0]], bool)
    values = np.array([[0.], [0.], [0.], [0.], [10.]])
    for terminal, expected in [(False, [2.9375, 7.5]), (True, [2.625, 5.])]:
        advantages, returns = event_gae(rewards, values, events,
                                       np.array([False, False, False, terminal]),
                                       np.full(4, 5.), gamma=.125, lam=.5)
        np.testing.assert_allclose(advantages[[0, 2], 0], expected)
        np.testing.assert_array_equal(advantages[[1, 3]], 0.)
        np.testing.assert_allclose(returns, advantages)


def test_longer_elapsed_time_changes_discount_without_extra_actor_samples():
    r = np.array([[1.], [2.]])
    v = np.array([[0.], [0.], [8.]])
    event = np.array([[True], [False]])
    a, _ = event_gae(r, v, event, np.zeros(2, bool), np.array([5., 10.]), gamma=.125, lam=.5)
    np.testing.assert_allclose(a[:, 0], [3., 0.])


def test_update_is_finite_event_masked_and_consumes_only_current_policy():
    spec, _ = fixture()
    learner = ACACLearner(spec, {"seed": 4, "ppo_epochs": 2})
    ep = episode(learner)
    metrics = learner.learn([ep])
    assert metrics["actor_events"] == 4
    assert metrics["critic_events"] == 4
    assert all(np.isfinite(value) for value in metrics.values())
    assert learner.learn([ep])["actor_events"] == 0


def test_changed_collection_mask_is_rejected_before_update():
    spec, _ = fixture()
    learner = ACACLearner(spec, {"seed": 5})
    ep = episode(learner)
    ep.frames[0].valid[0, 0] = False
    with unittest.TestCase().assertRaisesRegex(ValueError, "mask"):
        learner.learn([ep])


def test_checkpoint_preserves_next_sample_optimizer_and_next_update():
    spec, frame = fixture()
    learner = ACACLearner(spec, {"seed": 9, "ppo_epochs": 1})
    learner.learn([episode(learner)])
    state = copy.deepcopy(learner.state_dict())
    restored = ACACLearner(spec, {"seed": 99})
    restored.load_state_dict(state)
    a, _, _ = learner.act(frame)
    b, _, _ = restored.act(frame)
    np.testing.assert_array_equal(a, b)
    ep = episode(learner)
    m1, m2 = learner.learn([ep]), restored.learn([ep])
    assert m1 == m2
    for key, tensor in learner.model.state_dict().items():
        torch.testing.assert_close(tensor, restored.model.state_dict()[key], rtol=0, atol=0)


def test_critic_is_causal_and_sees_other_agents_latest_history():
    spec, frame = fixture()
    learner = ACACLearner(spec, {"seed": 11})
    _, memory, _ = learner.act(frame)
    held = copy.deepcopy(frame)
    held.context[:, 3] = 0
    _, _, first = learner.act(held, memory)
    held.obs[:] = 999
    _, _, same = learner.act(held, memory)
    np.testing.assert_array_equal(first["value"], same["value"])
    changed = copy.deepcopy(memory)
    changed["hidden"][1] += 3
    _, _, other = learner.act(held, changed)
    assert first["value"][0] != other["value"][0]


def test_only_latest_six_current_policy_episodes_enter_update():
    spec, _ = fixture()
    learner = ACACLearner(spec, {"seed": 13, "ppo_epochs": 1})
    episodes = [episode(learner) for _ in range(7)]
    # A stale seventh-from-last episode must not even be evaluated.
    episodes[0].frames[0].valid[:] = False
    result = learner.learn(episodes)
    assert result["episodes"] == 6
    assert result["actor_events"] == 24
    assert learner.learn(episodes)["episodes"] == 0


def test_padded_movements_cannot_change_actor_or_critic_and_empty_legal_is_rejected():
    spec, frame = fixture()
    learner = ACACLearner(spec, {"seed": 14})
    frame.move_valid[:, 2] = False
    changed = copy.deepcopy(frame)
    changed.obs[:, 2] = 1e8
    sampling_state = learner.generator.get_state()
    first, _, info = learner.act(frame, evaluate=True)
    learner.generator.set_state(sampling_state)
    second, _, other = learner.act(changed, evaluate=True)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(info["old_logp"], other["old_logp"])
    np.testing.assert_array_equal(info["value"], other["value"])
    changed.valid[0] = False
    with unittest.TestCase().assertRaisesRegex(ValueError, "legal"):
        learner.act(changed)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
def test_cuda_checkpoint_can_load_cpu_rollout_sampler_and_reproduce_next_sample():
    spec, frame = fixture()
    gpu = ACACLearner(spec, {"seed": 27}, device="cuda")
    gpu.act(frame)
    state = copy.deepcopy(gpu.state_dict())
    cpu = ACACLearner(spec, {"seed": 99}, device="cpu")
    cpu.load_state_dict(state)
    for _ in range(8):
        a, _, _ = gpu.act(frame)
        b, _, _ = cpu.act(frame)
        np.testing.assert_array_equal(a, b)


def load_tests(loader, tests, pattern):
    torch.set_num_threads(1)
    return unittest.TestSuite(unittest.FunctionTestCase(value) for name, value in globals().items()
                              if name.startswith("test_") and callable(value))


if __name__ == "__main__":
    unittest.main()

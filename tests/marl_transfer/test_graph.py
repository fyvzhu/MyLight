"""Short CPU contract checks for the two traffic coordination graph learners."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch


MODULE_PATH = Path(__file__).with_name("graph_learners.py")


def module():
    if not MODULE_PATH.exists():
        return None
    spec = importlib.util.spec_from_file_location("traffic_graph", MODULE_PATH)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def frame(n=3):
    return dict(obs=np.arange(n * 3 * 8, dtype=np.float32).reshape(n, 3, 8) / 100,
                phase=np.tile(np.eye(3, dtype=np.float32)[None], (n, 1, 1)),
                valid=np.tile([True, False, True], (n, 1)),
                move_valid=np.ones((n, 3), dtype=bool),
                adj=np.eye(n, k=1, dtype=np.float32),
                context=np.zeros((n, 4), dtype=np.float32))


class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def api(self):
        result = module()
        self.assertIsNotNone(result, "the graph learner implementation is missing")
        return result

    def learners(self):
        mod = self.api()
        spec = SimpleNamespace(n_agents=3, n_movements=3, n_actions=3,
                               feature_dim=8, hidden_dim=12)
        return [cls(spec, dict(hidden_dim=12, seed=23, lr=0.003, gamma=.9,
                               target_interval=2, batch_size=2, graph_entropy=0.), "cpu")
                for cls in (mod.DDFGLearner, mod.DMCGLearner)]

    def episode(self, learner, terminal=False):
        frames = [frame() for _ in range(4)]
        actions, infos, memory = [], [], None
        for f in frames[:-1]:
            a, memory, info = learner.act(f, memory, epsilon=.5)
            actions.append(a)
            infos.append(info)
        return dict(frames=frames, actions=np.array(actions), infos=infos,
                    rewards=-np.arange(1, 10, dtype=np.float32).reshape(3, 3),
                    terminated=np.array([False, False, terminal]), dt=np.array([15., 5., 20.]))

    def test_masked_actions_recurrent_history_and_finite_learning(self):
        for learner in self.learners():
            a, memory, _ = learner.act(frame(), epsilon=1)
            self.assertTrue(np.all(np.isin(a, [0, 2])))
            _, memory2, _ = learner.act(frame(), memory)
            self.assertFalse(np.array_equal(memory["hidden"], memory2["hidden"]))
            before = copy.deepcopy(learner.model.state_dict())
            metrics = learner.learn([self.episode(learner)])
            self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
            self.assertTrue(any(not torch.equal(before[k], v)
                                for k, v in learner.model.state_dict().items()))

    def test_factor_message_passing_handles_signed_nonmonotonic_tables(self):
        mod = self.api()
        # Independent argmax chooses (0,0); the joint optimum is (1,1).
        utilities = torch.tensor([[2., 0.], [2., 0.]])
        groups = [(torch.tensor([[0, 1]]), torch.tensor([[[-5., -4.], [-4., 8.]]]))]
        actions = mod.max_sum(utilities, groups, torch.ones(2, 2, dtype=torch.bool), 5)
        self.assertEqual(actions.tolist(), [1, 1])
        self.assertAlmostEqual(mod.joint_q(utilities, groups, actions).item(), 8.)

    def test_physical_time_discount_and_true_terminal_only(self):
        mod = self.api()
        target = mod.td_targets(torch.tensor([-1., -1., -1.]), torch.tensor([10., 10., 10.]),
                                torch.tensor([False, True, False]), torch.tensor([15., 15., 30.]), .9)
        torch.testing.assert_close(target, torch.tensor([8., -1., 7.1]))

    def test_true_terminal_does_not_require_a_next_legal_action(self):
        for learner in self.learners():
            episode = self.episode(learner, terminal=True)
            episode["frames"][-1]["valid"][:] = False
            metrics = learner.learn([episode])
            self.assertTrue(np.isfinite(metrics["td_loss"]))

    def test_triple_factor_messages_and_legal_phase_constraint(self):
        mod = self.api()
        utility = torch.tensor([[2., 0.], [2., 0.], [2., 0.]])
        table = torch.full((1, 2, 2, 2), -1.)
        table[0, 1, 1, 1] = 9.
        factors = [(torch.tensor([[0, 1, 2]]), table)]
        valid = torch.ones(3, 2, dtype=torch.bool)
        self.assertEqual(mod.max_sum(utility, factors, valid, 8).tolist(), [1, 1, 1])
        valid[0, 1] = False
        self.assertEqual(mod.max_sum(utility, factors, valid, 8).tolist(), [0, 0, 0])

    def test_padded_movements_do_not_change_actions_or_recurrent_state(self):
        for learner in self.learners():
            original = frame()
            original["move_valid"][:, -1] = False
            changed = copy.deepcopy(original)
            changed["obs"][:, -1] = 1e8
            a, m, info = learner.act(original, evaluate=True)
            b, other, other_info = learner.act(changed, evaluate=True)
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(m["hidden"], other["hidden"])
            self.assertEqual(info["joint_q"], other_info["joint_q"])

    def test_dmcg_td_updates_directional_relation_composition(self):
        learner = self.learners()[1]
        before = learner.model.encoder.relation_logits.detach().clone()
        gates_before = learner.model.encoder.edge_gates.detach().clone()
        learner.learn([self.episode(learner)])
        self.assertFalse(torch.equal(before, learner.model.encoder.relation_logits))
        self.assertFalse(torch.equal(gates_before, learner.model.encoder.edge_gates))
        # The second time slice must be independent of a different first road graph.
        adjacency = torch.stack([torch.tensor(frame()["adj"])] * 2)
        baseline = learner.model.encoder.relations(adjacency)
        adjacency[0] = adjacency[0].T.clone()
        result = learner.model.encoder.relations(adjacency)
        torch.testing.assert_close(baseline[1], result[1])
        self.assertFalse(torch.allclose(baseline[0], result[0]))

    def test_complete_resume_repeats_next_learning_and_exploration(self):
        for learner in self.learners():
            episode = self.episode(learner)
            learner.learn([episode])
            state = copy.deepcopy(learner.state_dict())
            expected = learner.learn([episode])
            actions = learner.act(frame(), epsilon=.7)[0]
            learner.load_state_dict(state)
            actual = learner.learn([episode])
            self.assertEqual(expected, actual)
            np.testing.assert_array_equal(actions, learner.act(frame(), epsilon=.7)[0])
            self.assertEqual(learner.updates, 2)

    def test_no_graph_messages_cross_episode_boundaries(self):
        for learner in self.learners():
            one = self.episode(learner)
            state = copy.deepcopy(learner.state_dict())
            reference = learner.learn([one])
            learner.load_state_dict(state)
            duplicated = learner.learn([one, copy.deepcopy(one)])
            self.assertAlmostEqual(reference["td_loss"], duplicated["td_loss"], places=5)

    def test_ddfg_graph_policy_receives_reward_advantage_gradient(self):
        learner = self.learners()[0]
        episode = self.episode(learner)
        before = copy.deepcopy(learner.model.graph_policy.state_dict())
        metrics = learner.learn([episode])
        self.assertGreater(metrics["graph_grad_norm"], 0.)
        self.assertTrue(any(not torch.equal(before[k], value)
                            for k, value in learner.model.graph_policy.state_dict().items()))
        for info in episode["infos"]:
            for scope in info["graph_scopes"]:
                self.assertLessEqual(len(scope), 3)
                for member in scope[1:]:
                    self.assertEqual(abs(member - scope[0]), 1)


if __name__ == "__main__":
    unittest.main()

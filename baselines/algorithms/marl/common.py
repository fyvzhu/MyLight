"""One episode per synchronous set of SUMO environments."""

import numpy as np


def neighbor_actions(actions, neighbors):
    return np.where(neighbors < 0, 5, actions[neighbors])


def region(local, neighbors, factor=1.0):
    return local + factor * np.where(neighbors < 0, 0, local[neighbors]).sum(-1)


def with_neighbors(local, neighbors):
    others = np.where(neighbors[..., None] < 0, 0, local[neighbors])
    return np.concatenate((local[:, None], others), axis=1)


def discount(x, gamma):
    result = x.copy()
    for t in range(len(x) - 2, -1, -1):
        result[t] += gamma * result[t + 1]
    return result


class Episodic:
    def reset(self):
        self.rollout = []
        self.hidden = self.mask = self.pending = None

    def act(self, obs, training):
        return self.act_batch([obs], training)[0]

    def learn(self, obs, actions, next_obs, done):
        return self.learn_batch([obs], actions[None], [next_obs], done)

    def learn_batch(self, obs, actions, next_obs, done):
        reward, record = self.transition(obs, actions, next_obs)
        self.rollout.append(record)
        info = {"reward": float(reward.mean())}
        if done:
            info.update(self.update())
            self.reset()
        return info

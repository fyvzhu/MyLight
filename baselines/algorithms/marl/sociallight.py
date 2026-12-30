"""SocialLight's shared COMA MLP, trained with per-intersection gradients."""

import numpy as np
import tensorflow as tf

from .common import Episodic, discount, neighbor_actions, region, with_neighbors


def targets(rewards, policy, q, gamma, beta):
    # Marginalize only this light's action. Other lights' actions stay fixed.
    baseline = (policy * q).sum(-1)
    next_value = np.zeros_like(baseline)
    next_value[:-1] = baseline[1:]
    delta = rewards + gamma * next_value - baseline
    return discount(delta, gamma), baseline + discount(delta, gamma * beta)


def observation(obs):
    phases = np.eye(6, dtype=np.float32)[obs["phase"]]
    local = np.concatenate(
        (
            phases[..., None],
            obs["first_wait"][..., None] / 500,
            obs["out_count"][..., None] / 24,
            np.clip(obs["segments"] / 8, 0.0, 1.0),
        ),
        axis=2,
    )
    return with_neighbors(local.reshape(-1, 36), obs["neighbors"]).reshape(-1, 180)


def head(scale):
    def initializer(shape, dtype=None):
        weights = tf.random.normal(shape, dtype=dtype)
        return tf.math.l2_normalize(weights, axis=0) * scale

    return tf.keras.layers.Dense(5, use_bias=False, kernel_initializer=initializer)


class SocialLight(Episodic):
    def __init__(self, config, seed):
        self.config = config
        self.updates = 0
        self.rng = np.random.default_rng(seed)
        tf.keras.utils.set_random_seed(seed)
        with tf.device("/GPU:0" if config.get("device") == "cuda" else "/CPU:0"):
            x = tf.keras.Input((180,))
            others = tf.keras.Input((4,), dtype=tf.int32)
            flat = tf.nn.relu(x)
            state = flat
            for width in [64, 128, 128]:
                state = tf.keras.layers.Dense(width, activation="relu")(state)
            logits = head(0.2)(state)
            actions = tf.keras.layers.Flatten()(tf.one_hot(others, 6))
            joint = tf.concat([state, actions, flat], axis=-1)
            q = head(1.0)(tf.keras.layers.Dense(128, activation="relu")(joint))
            self.actor = tf.keras.Model(x, logits)
            self.network = tf.keras.Model([x, others], [logits, q])
            # tf.contrib.opt.NadamOptimizer uses Adam's native Nesterov flag.
            # Keras Nadam implements a different time-varying momentum schedule.
            self.beta1_power = tf.Variable(0.9, trainable=False)
            self.beta2_power = tf.Variable(0.999, trainable=False)
            self.moments = [
                (
                    tf.Variable(tf.zeros_like(v), trainable=False),
                    tf.Variable(tf.zeros_like(v), trainable=False),
                )
                for v in self.network.trainable_variables
            ]
            self.slots = [self.beta1_power, self.beta2_power] + [
                v for pair in self.moments for v in pair
            ]
        self.reset()

    def act_batch(self, obs_list, training):
        x = np.stack([observation(o) for o in obs_list]).astype(np.float32)
        logits = self.actor(x.reshape(-1, 180))
        if not training:
            return tf.argmax(logits, -1).numpy().reshape(len(x), -1)
        self.pending = x
        probs = tf.nn.softmax(logits).numpy().astype(np.float64)
        cdf = np.cumsum(probs / probs.sum(-1, keepdims=True), axis=-1)
        actions = (self.rng.random((len(cdf), 1)) > cdf).sum(-1)
        return actions.reshape(len(x), -1)

    def transition(self, obs, actions, next_obs):
        others = np.stack(
            [neighbor_actions(a, o["neighbors"]) for a, o in zip(actions, obs)]
        )
        rewards = np.stack(
            [
                region(
                    -o["near_queue"].mean(-1) / 7,
                    o["neighbors"],
                    self.config["neighbor_factor"],
                )
                for o in next_obs
            ]
        )
        return rewards, (self.pending, others, actions, rewards)

    @tf.function(reduce_retracing=True)
    def gradients(self, x, others, actions, advantages, targets_q):
        with tf.GradientTape() as tape:
            logits, q = self.network([x, others])
            logp = tf.nn.log_softmax(logits)
            policy_loss = -tf.reduce_sum(
                tf.gather(logp, actions, batch_dims=1) * advantages
            )
            q_loss = tf.reduce_sum(
                tf.square(tf.gather(q, actions, batch_dims=1) - targets_q)
            )
            entropy = -tf.reduce_sum(tf.exp(logp) * logp)
            loss = (
                policy_loss
                + self.config["q_weight"] * q_loss
                - self.config["entropy_weight"] * entropy
            )
        gradients = tape.gradient(loss, self.network.trainable_variables)
        return loss, tf.clip_by_global_norm(gradients, self.config["grad_clip"])[0]

    @tf.function(reduce_retracing=True)
    def apply(self, gradients):
        for var, (m, v), grad in zip(
            self.network.trainable_variables, self.moments, gradients
        ):
            tf.raw_ops.ResourceApplyAdam(
                var=var.handle,
                m=m.handle,
                v=v.handle,
                beta1_power=self.beta1_power,
                beta2_power=self.beta2_power,
                lr=self.config["lr"],
                beta1=0.9,
                beta2=0.999,
                epsilon=1e-8,
                grad=grad,
                use_locking=True,
                use_nesterov=True,
            )
        self.beta1_power.assign(self.beta1_power * 0.9)
        self.beta2_power.assign(self.beta2_power * 0.999)

    def update(self):
        x, others, actions, rewards = (np.stack(items) for items in zip(*self.rollout))
        t = len(x)
        logits, q = self.network([x.reshape(-1, 180), others.reshape(-1, 4)])
        p = tf.nn.softmax(logits).numpy().reshape(t, -1, 5)
        adv, y = targets(
            rewards.reshape(t, -1),
            p,
            q.numpy().reshape(t, -1, 5),
            self.config["gamma"],
            self.config["beta"],
        )
        # Workers compute all gradients at the same policy snapshot. The
        # central learner then applies each gradient in worker/node order.
        batch = [
            x.reshape(t, -1, 180),
            others.reshape(t, -1, 4),
            actions.reshape(t, -1),
            adv.astype(np.float32),
            y.astype(np.float32),
        ]
        results = [self.gradients(*(v[:, i] for v in batch)) for i in range(p.shape[1])]
        for _, gradients in results:
            self.apply(gradients)
            self.updates += 1
        return {"loss": float(np.mean([loss.numpy() for loss, _ in results]))}

    def state_dict(self, training=True):
        if not training:
            return {"actor": self.actor.get_weights(), "updates": self.updates}
        return {
            "network": self.network.get_weights(),
            "updates": self.updates,
            "optimizer": [v.numpy() for v in self.slots],
            "rng": self.rng.bit_generator.state,
            "rollout": self.rollout,
            "pending": self.pending,
        }

    def load_state_dict(self, state, training=True):
        self.reset()
        self.updates = state["updates"]
        if "network" in state:
            self.network.set_weights(state["network"])
        else:
            self.actor.set_weights(state["actor"])
        if training:
            for slot, data in zip(self.slots, state["optimizer"], strict=True):
                slot.assign(data)
            self.rng.bit_generator.state = state["rng"]
            self.rollout, self.pending = state["rollout"], state["pending"]

"""Keras ports of the XLight networks for five grid5 actions (GPL-3.0)."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras import layers as L


def _phase_attention(phases):
    x = L.MultiHeadAttention(4, 8, attention_axes=1, name="phase_attention")(
        phases, phases
    )
    x = L.Dense(20, activation="relu")(x)
    x = L.Dense(20, activation="relu")(x)
    return L.Dense(1, name="phase_value")(x)[..., 0]


def _attendlight():
    lanes = L.Input((12, 4), name="segment_and_queue")
    mask = L.Input((5, 12), name="phase_lanes")
    x = L.Dense(32, activation="relu")(lanes)
    # The original repeated one MHA layer over phases. Batched, masked queries
    # allow a different number of served physical lanes in every phase.
    means = tf.math.divide_no_nan(mask @ x, tf.reduce_sum(mask, axis=-1, keepdims=True))
    phases = L.MultiHeadAttention(4, 8, attention_axes=1, name="lane_attention")(
        means, x, attention_mask=tf.cast(mask, tf.bool)
    )
    return Model([lanes, mask], _phase_attention(phases), name="attendlight")


def _competition(phases, mask):
    # Ordered pairs i != j, grouped by first phase for the final sum.
    i, j = np.where(~np.eye(5, dtype=bool))
    pairs = np.stack([i, j], axis=-1).reshape(5, 4, 2)
    demand = tf.gather(phases, pairs, axis=1)
    demand = L.Reshape((5, 4, 2 * phases.shape[-1]))(demand)
    overlap = tf.matmul(mask, mask, transpose_b=True)
    related = tf.gather(L.Reshape((25,))(overlap), (5 * i + j).reshape(5, 4), axis=1)
    relation = L.Embedding(2, 4, name="relation_embedding")(
        tf.cast(related > 0, tf.int32)
    )
    x = L.Conv2D(20, 1, activation="relu", name="lane_conv")(demand)
    y = L.Conv2D(20, 1, activation="relu", name="relation_conv")(relation)
    combined = L.Conv2D(20, 1, activation="relu", name="combine_conv")(x * y)
    scores = L.Conv2D(1, 1, name="competition_scores")(combined)
    return tf.reduce_sum(scores[..., 0], axis=2)


def _movement_network(name):
    advanced = name == "advanced_mplight"
    x = L.Input((8, 3 if advanced else 2), name="movement")
    mask = L.Input((5, 8), name="phase_movements")
    phase = L.Embedding(2, 4, name="phase_embedding")(tf.cast(x[..., 0], tf.int32))
    pressure = L.Dense(4, activation="sigmoid", name="demand_embedding")(x[..., 1:2])
    fields = [pressure, tf.sigmoid(phase)]
    if advanced:
        fields.append(
            L.Dense(4, activation="sigmoid", name="running_embedding")(x[..., 2:3])
        )
    lanes = L.Dense(24 if advanced else 16, activation="relu", name="lane_embedding")(
        L.Concatenate()(fields)
    )
    phases = mask @ lanes
    q = (
        _phase_attention(phases)
        if name == "attentionlight"
        else _competition(phases, mask)
    )
    return Model([x, mask], q, name=name)


def _colight(name):
    width = {"colight": 14, "efficient_colight": 20, "advanced_colight": 26}[name]
    features = L.Input((25, width), name="features")
    neighbors = L.Input((25, 5), dtype="int32", name="neighbors")

    def project(x, size, label):
        return L.Dense(
            size, activation="relu", kernel_initializer="random_normal", name=label
        )(x)

    x = project(features, 32, "embed_0")
    x = project(x, 32, "embed_1")
    nearby = tf.gather(x, tf.maximum(neighbors, 0), batch_dims=1)

    def heads(values, label):
        # CoLight interleaves five heads on the innermost axis before permuting.
        z = project(values, 32 * 5, label)
        return tf.transpose(L.Reshape((25, values.shape[2], 32, 5))(z), [0, 1, 4, 2, 3])

    q = heads(x[:, :, None, :], "agent_repr")
    k = heads(nearby, "neighbor_repr")
    v = heads(nearby, "neighbor_hidden_repr")
    logits = tf.matmul(q, k, transpose_b=True)
    weights = tf.nn.softmax(tf.where(neighbors[:, :, None, None, :] >= 0, logits, -1e9))
    # CoLight uses unscaled dot products and the mean of the five heads.
    out = tf.reduce_mean(weights @ v, axis=2)[:, :, 0]
    h = project(out, 32, "after_relation")
    q_values = L.Dense(5, kernel_initializer="random_normal", name="action_layer")(h)
    return Model([features, neighbors], q_values, name=name)


def build(name):
    if name.endswith("colight"):
        return _colight(name)
    if name == "attendlight":
        return _attendlight()
    return _movement_network(name)

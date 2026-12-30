"""Map the 12 SUMO grid5 connections to XLight observations (GPL-3.0)."""

import numpy as np

# Each approach has right, through and left link indices in that order.
MOVEMENTS = [1, 2, 4, 5, 7, 8, 10, 11]


def _receiving_lanes(obs):
    """Indicator for every lane on a movement's destination road, counted once."""
    # In grid5, links i, i+4 and i+8 fan into the same outgoing road.
    exits = np.eye(6, dtype=np.float32)[obs["links"][:, :, 1]]
    roads = exits.reshape(-1, 3, 4, 6).max(axis=1)
    return np.tile(roads, (1, 3, 1))


def context(name, obs):
    """Static SUMO geometry for attention or phase aggregation."""
    if name.endswith("colight"):
        indices = np.arange(len(obs["neighbors"]), dtype=np.int32)
        return np.column_stack([indices, obs["neighbors"]]).astype(np.int32)
    green = obs["green"][:, :, MOVEMENTS].astype(np.float32)
    if name != "attendlight":
        return green
    incoming = np.eye(6, dtype=np.float32)[obs["links"][:, MOVEMENTS, 0]]
    outgoing = _receiving_lanes(obs)[:, MOVEMENTS]
    served = green @ np.concatenate([incoming, outgoing], axis=-1)
    return (served > 0).astype(np.float32)


def _pressure(obs, efficient):
    field = "queue" if efficient else "count"
    incoming = np.take_along_axis(obs[field], obs["links"][:, :, 0], axis=1)
    lanes = _receiving_lanes(obs)
    outgoing = (lanes @ obs["out_" + field][..., None])[..., 0]
    if efficient:
        outgoing /= lanes.sum(axis=-1)
    return incoming - outgoing


def features(name, obs):
    """Dynamic input per intersection, including the current phase where used."""
    if name == "attendlight":
        cells = np.concatenate(
            [obs["moving_segments"], obs["out_moving_segments"]], axis=1
        )
        queues = np.concatenate([obs["queue"], obs["out_queue"]], axis=1)
        return np.concatenate([cells, queues[..., None]], axis=-1).astype(np.float32)
    phase = obs["green"][np.arange(len(obs["phase"])), obs["phase"]][:, MOVEMENTS]
    if name.endswith("colight"):
        demand = obs["count"] if name == "colight" else _pressure(obs, True)
        fields = [phase, demand]
        if name == "advanced_colight":
            fields.append(obs["running"])
        return np.concatenate(fields, axis=-1).astype(np.float32)

    lanes = obs["links"][:, MOVEMENTS, 0]
    if name == "attentionlight":
        demand = np.take_along_axis(obs["queue"], lanes, axis=1)
    else:
        demand = _pressure(obs, name == "advanced_mplight")[:, MOVEMENTS]
    fields = [phase, demand]
    if name == "advanced_mplight":
        fields.append(np.take_along_axis(obs["running"], lanes, axis=1))
    return np.stack(fields, axis=-1).astype(np.float32)


def rewards(name, next_obs):
    """Decision-interval mean of the per-second cost, including its native scale."""
    pressure = name in ("mplight", "advanced_mplight", "attendlight")
    return -0.25 * next_obs["mean_pressure" if pressure else "mean_queue"]

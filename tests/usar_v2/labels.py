import numpy as np


def horizons(cost):
    cost = np.asarray(cost, np.float32)
    out = np.zeros((*cost.shape, 2), np.float32)
    if len(cost) >= 4:
        out[:-3, ..., 0] = sum(cost[i : len(cost) - 3 + i] for i in range(4))
        out[:-3, ..., 1] = 1
    return out


def first_arrivals(events, eligible):
    first = {}
    for sec, _, v, _, kind in events:
        if kind in ("out", "near") and v in eligible:
            first.setdefault(v, sec)
    return first

"""Grid5 candidate observations. No future or same-step joint actions in context."""

from collections import Counter, deque
from types import SimpleNamespace

import numpy as np


def queue_features(state, length):
    bands = [0.0] * 4
    for _, d, speed, *_ in state["cars"]:
        if speed < 0.1:
            bands[int(d > 50) + int(d > 100) + int(d > 150)] += 0.1
    return [*bands, state["tail_ratio"], state["q"] * 7.5 / length, state["dq"] / 10]


def permission(order, signal):
    bits = [0 if j is None else (1 if signal[j] in "Gg" else -1) for j in order]
    n = bits.count(1)
    front = next((k for k, b in enumerate(bits) if b != 1), len(bits))
    return n, front, int(bool(n) and bits[0] == -1 and 0 not in bits), (bits + [0] * 8)[:8]


def future_cost(q):
    # Training labels only. Truncate the last three windows at episode end.
    return np.stack([q[i : i + 4].mean(0) for i in range(len(q))])


class Traffic:
    def __init__(self, env, method, detail=False):
        self.env = env
        self.method = method
        self.detail = detail
        self.data = None
        self.count = Counter()
        self.history = deque(maxlen=3)
        self.actions = []
        self.rewards = []
        self.policies = []
        self.latents = []
        self.contexts = []
        self.groups = []
        self.labels = []
        self.teacher_labels = []
        self.teacher_margins = []
        self.teacher_diagnostics = []
        self.seconds = []
        self.queue = []
        self.physical = []
        self.telemetry = method in ("e6", "m14", "s123")

    def setup(self):
        from collect import Collector

        env = self.env
        s = env.simulator
        ids = list(env.rl_tls_list)
        lanes = sorted(l for l in s.lane.getIDList() if not l.startswith(":"))
        incoming = [sorted(set(env.tls_dict[t].incoming_lane_list)) for t in ids]
        regions = [
            sorted({i} | {ids.index(n) for n in env.neighbor_dict[t] if n in ids})
            for i, t in enumerate(ids)
        ]
        measure = SimpleNamespace(
            ids=ids,
            incoming=incoming,
            regions=regions,
            lanes=lanes,
            length={l: s.lane.getLength(l) for l in lanes},
        )
        self.data = Collector(env, measure)
        self.ids = ids
        self.layout = self.data.layout
        self.regions = regions
        self.incoming = incoming
        self.edges = {}
        self.green = np.zeros((25, 5, 6), np.float32)
        self.signals = np.zeros((25, 5, 12), np.float32)
        self.group = np.array([len(r) - 1 for r in regions])
        if len(ids) != 25 or any(len(ls) != 6 for ls in incoming):
            raise ValueError("Expected Grid5 with six unique entry lanes per junction")
        for i, t in enumerate(ids):
            moves = self.layout["moves"][t]
            for a, signal in enumerate(self.layout["signals"][t]):
                self.signals[i, a] = [1 if b == "G" else 0.5 if b == "g" else 0 for b in signal]
                for k, l in enumerate(incoming[i]):
                    js = [j for j, (il, _) in enumerate(moves) if il == l]
                    self.green[i, a, k] = sum(signal[j] in "Gg" for j in js) / len(js)
                    self.edges[l] = (i, k, js)
        self.links = []
        for i, t in enumerate(ids):
            for j, (l, out) in enumerate(self.layout["moves"][t]):
                self.links.append((i, j, l, out, self.edges.get(out)))
        self.previous = None
        self.last_dq = np.zeros((25, 6), np.float32)

    def second(self):
        s = self.env.simulator.simulation
        c = self.count
        c["departed"] += s.getDepartedNumber()
        c["completed"] += s.getArrivedNumber()
        c["pending"] = len(s.getPendingVehicles())
        c["teleports"] += s.getStartingTeleportNumber()
        c["outstanding"] = c["departed"] - c["completed"] + c["pending"]
        c["unfinished_vehicle_seconds"] += c["outstanding"]
        if self.telemetry:
            self.data.observe((self.env.sumo_step - 1) % 15 + 1)
        if self.detail:
            self.seconds.append([c[k] for k in ("departed", "completed", "pending", "teleports")])

    def capture(self, phase):
        if self.data is None:
            self.setup()
        self.lanes = lanes = self.data.snapshot()
        if self.telemetry:
            self.data.begin(lanes, self.ids)
        self.groups.append(self.group)
        if phase.shape[:2] != (25, 5):
            raise ValueError("Phase layout changed")
        c = self.count
        self.q = np.array([[lanes[l]["q"] for l in ls] for ls in self.incoming], np.float32)
        c["queued"] += int(self.q.sum())
        c["hidden"] += sum(lanes[l]["hidden"] for l in self.edges)
        c["unknown"] += sum(lanes[l]["order"].count(None) for l in self.edges)
        c["mixed"] += sum(lanes[l]["mixed"] for l in self.edges)
        c["queued_lanes"] += int((self.q > 0).sum())
        c["blocked"] += sum(lanes[l]["blocked"] for l in self.edges if not l.startswith("np"))
        c["busy"] += sum(lanes[l]["near"] >= 6 for l in self.edges)
        c["continuous_over_50"] += sum(lanes[l]["tail_m"] > 50 for l in self.edges)
        c["internal_lanes"] += sum(not l.startswith("np") for l in self.edges)
        self.queue.append(self.q.sum(-1))
        if self.detail:
            self.physical.append(
                [
                    [
                        lanes[l][k]
                        for k in (
                            "q",
                            "near",
                            "hidden",
                            "tail_ratio",
                            "free_ratio",
                            "entry_m",
                            "blocked",
                            "dq",
                        )
                    ]
                    for l in self.edges
                ]
            )

    def actor_context(self, obs, phase):
        lanes = self.lanes
        keep = np.zeros((25, 5), np.float32)
        if self.previous is not None:
            keep[np.arange(25), self.previous] = 1

        def expand(x):
            return np.broadcast_to(x[:, None], (25, 5, *x.shape[1:]))

        if self.method in ("e3", "e6"):
            features = np.asarray(
                [
                    [queue_features(lanes[l], self.layout["lengths"][l]) for l in ls]
                    for ls in self.incoming
                ],
                np.float32,
            )
            if self.method == "e3":
                # First and second differences of queue length, normalized by 10 vehicles.
                dq = features[..., 6]
                acc = dq - self.last_dq
                self.last_dq = dq.copy()
                x = np.concatenate(
                    [
                        expand(features),
                        expand(acc)[..., None],
                        self.green[..., None],
                        (self.green * (dq[:, None] + 0.5 * acc[:, None]))[..., None],
                    ],
                    -1,
                )
            else:
                dynamics = []
                for l in self.edges:
                    lane = lanes[l]
                    group = lane["platoon"]
                    lead = next((v for v in lane["cars"] if group and v[0] == group[0]), None)
                    dynamics.append(
                        [
                            len(group) / 10,
                            min(2.0, lane["eta"] / 15) if group else 2.0,
                            lead[1] / 200 if lead else 0.0,
                            lead[2] / 20 if lead else 0.0,
                            lane["past"].get("in", 0) / 10,
                            lane["past"].get("out", 0) / 10,
                        ]
                    )
                now = np.concatenate([features, np.array(dynamics, np.float32).reshape(25, 6, 6)], -1)
                self.history.append(now)
                seq = np.concatenate(
                    [np.zeros_like(now)] * (3 - len(self.history)) + list(self.history), -1
                )
                x = np.concatenate(
                    [
                        expand(seq),
                        self.green[..., None],
                        np.broadcast_to(keep[:, :, None, None], (25, 5, 6, 1)),
                    ],
                    -1,
                )
        elif self.method == "m14":
            x = np.zeros((25, 5, 6, 14), np.float32)
            for l, (i, k, _) in self.edges.items():
                order = lanes[l]["order"]
                for a, signal in enumerate(self.layout["signals"][self.ids[i]]):
                    eligible, prefix, hol, bits = permission(order, signal)
                    x[i, a, k] = [
                        len(order) / 10,
                        eligible / 10,
                        prefix / 10,
                        hol,
                        self.green[i, a, k],
                        keep[i, a],
                        *bits,
                    ]
        else:
            rows = []
            for _, j, l, out, down in self.links:
                src, dst = lanes[l], lanes[out]
                if self.method == "m1":
                    n = src["order"].count(j)
                    rows.append(
                        [
                            src["q"] / 10,
                            n / 10,
                            n / max(1, src["q"]),
                            src["order"].count(None) / 10,
                            sum(v[5] == j and v[2] >= 0.1 for v in src["cars"]) / 10,
                        ]
                    )
                else:
                    demand = src["q"] / len(self.edges[l][2])
                    release = dst["past"].get("out", 0)
                    open_before = (
                        self.green[down[0], self.previous[down[0]], down[1]]
                        if down and self.previous is not None
                        else 0.0
                    )
                    rows.append(
                        [
                            demand / 10,
                            dst["q"] / 10,
                            dst["free_ratio"],
                            min(1, dst["entry_m"] / 50),
                            float(dst["blocked"]),
                            dst["dq"] / 10,
                            release / 10,
                            open_before,
                            float(down is not None),
                        ]
                    )
            inputs = expand(np.asarray(rows, np.float32).reshape(25, 12, -1))
            x = np.concatenate([inputs, self.signals[..., None]], -1)
            if self.method == "s123":
                # Split shared receiving space among competing green movements.
                bid = x[..., 0] * self.signals
                loads = np.zeros((25, 5, 12), np.float32)
                for i, t in enumerate(self.ids):
                    out = [ol for _, ol in self.layout["moves"][t]]
                    share = np.equal.outer(out, out)
                    loads[i] = bid[i] @ share
                x = np.concatenate(
                    [x, loads[..., None], (bid / np.maximum(loads, 0.1) * x[..., 2])[..., None]], -1
                )
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite candidate observations")
        if self.method == "m14":
            self.count["candidate_hol"] += int(x[..., 3].sum())
        self.contexts.append(x)
        return x

    def after_action(self, action, result):
        a = np.asarray([action[t] for t in self.ids])
        self.actions.append(a)
        self.rewards.append(list(result[1].values()))
        if self.previous is not None:
            self.count["switches"] += int((self.previous != a).sum())
        old = self.previous
        self.previous = a
        target = np.zeros((25, 6, 2), np.float32)
        if self.telemetry:
            passed = set()
            near = set()
            for _, l, v, _, kind in self.data.events:
                if kind == "out":
                    passed.add((self.edges[l][0], v))
                if kind == "near":
                    near.add((self.edges[l][0], v))
            self.count["passed"] += len(passed)
            if old is not None:
                active = {i for i, _ in passed}
                self.count["idle_switch"] += sum(i not in active for i in np.flatnonzero(old != a))

            if self.method == "s123":
                target = np.zeros((25, 12), np.float32)
                for i, j, _, _, down in self.links:
                    if down:
                        target[i, j] = self.green[down[0], a[down[0]], down[1]]
            else:
                for l, (i, k, _) in self.edges.items():
                    lane = self.lanes[l]
                    if self.method == "e6":
                        group = lane["platoon"]
                        hits = sum((i, v) in passed or (i, v) in near for v in group)
                        target[i, k] = [hits / 10, float(bool(group))]
                        if len(group) >= 2 and lane["eta"] <= 15 and old is not None:
                            lead = next(v[5] for v in lane["cars"] if v[0] == group[0])
                            if lead is not None and self.signals[i, old[i], lead] > 0:
                                self.count["approaching"] += 1
                                self.count["lost_green"] += int(self.signals[i, a[i], lead] == 0)
                        self.count["group_size"] += len(group)
                        self.count["group_near"] += hits
                        self.count["group_passed"] += sum((i, v) in passed for v in group)
                    else:
                        prefix = 0
                        for v in lane["cars"]:
                            if v[2] >= 0.1:
                                continue
                            if (i, v[0]) not in passed:
                                break
                            prefix += 1
                        target[i, k] = [prefix / 10, float(lane["q"] > 0)]
                        self.count["served_prefix"] += prefix
                        self.count["chosen_hol"] += int(self.contexts[-1][i, a[i], k, 3])
        self.labels.append(target)

    def supervision(self):
        if self.method != "s123":
            return self.labels
        q = np.asarray(self.queue, np.float32)
        local = future_cost(q[1:] / 30)
        area = np.stack([local[:, r].mean(1) for r in self.regions], 1)
        # Joint action and cost labels stay outside actor_context. Last transition is discarded.
        costs = np.pad(np.stack([local, area], -1), ((0, 1), (0, 0), (0, 0)))
        return np.concatenate([np.asarray(self.labels), costs], -1)

    def arrays(self):
        return dict(
            context=np.asarray(self.contexts, dtype=np.float16),
            actions=self.actions,
            policy=self.policies,
            rewards=self.rewards,
            lanes=np.asarray(self.physical, dtype=np.float16),
            seconds=self.seconds,
            targets=self.supervision(),
            lane_ids=list(self.edges),
            tls_ids=self.ids,
        )

    def summary(self):
        c = dict(self.count)
        n = len(self.actions)
        return dict(
            **c,
            traffic_seed=int(getattr(self, "seed", self.env.seed)),
            method=self.method,
            decisions=n,
            sim_seconds=int(self.env.sumo_step - self.env.start_simulation_step),
            mean_queue=float(np.mean(self.queue)),
            hidden_share=c["hidden"] / max(c["queued"], 1),
            switch_rate=c.get("switches", 0) / max((n - 1) * 25, 1),
            reward=float(np.sum(np.mean(self.rewards, axis=1))),
            context_abs_mean=float(np.abs(self.contexts).mean()),
        )

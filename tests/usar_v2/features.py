"""Pre-action inputs, executed-action measurements, and time-aligned diagnostics."""

import time

import numpy as np
from base_features import Traffic as Original
from base_features import permission

from labels import first_arrivals, horizons
from networks import SHAPES


class Traffic(Original):
    def __init__(self, env, method, detail=False):
        super().__init__(env, method, detail)
        self.telemetry |= method == "f1"
        self.raw_pred = []
        self.cost = []
        self.tick = 0
        self.started = time.monotonic()
        self.period = np.zeros(25, np.float32)

    def setup(self):
        super().setup()
        self.src = np.asarray([self.edges[l][1] for _, _, l, _, _ in self.links]).reshape(25, 12)
        self.dst = np.asarray(
            [
                [
                    sorted(set(o for _, o in self.layout["moves"][t])).index(o)
                    for _, o in self.layout["moves"][t]
                ]
                for t in self.ids
            ]
        )
        self.down = np.asarray([d[0] if d else -1 for *_, d in self.links], np.float32).reshape(25, 12)
        self.region = np.zeros((25, 25), np.float32)
        for i, neighbors in enumerate(self.regions):
            self.region[i, neighbors] = 1

    def second(self):
        super().second()
        self.tick += 1
        # check_terminal() closes libsumo before env.step returns on the final decision.
        if self.method == "e3" and self.tick % 15 == 0:
            get = self.env.simulator.lane.getLastStepHaltingNumber
            self.end_queue = np.asarray([[get(l) for l in ls] for ls in self.incoming], np.float32)
        self.count["pending_vehicle_seconds"] += self.count["pending"]
        if self.method == "f1":
            get = self.env.simulator.lane.getLastStepHaltingNumber
            self.period += np.asarray([sum(get(l) for l in ls) for ls in self.incoming])

    def actor_context(self, obs, phase):
        # Reuse the V1 snapshot, never its saved model or its labels as observations.
        method = self.method
        if method == "f1":
            self.method = "m1"
        try:
            x = super().actor_context(obs, phase)
        finally:
            self.method = method
        keep = np.zeros((25, 5), np.float32)
        if self.previous is not None:
            keep[np.arange(25), self.previous] = 1

        def expand(a):
            return np.broadcast_to(a[:, None], (25, 5, *a.shape[1:]))

        def append(*fields):
            return np.concatenate(
                (x, *[np.broadcast_to(v, x.shape[:-1])[..., None] for v in fields]), -1
            )

        if method in ("m1", "f1"):
            x = append(obs[:, None, :, 1], obs[:, None, :, 5], keep[..., None], self.src[:, None])
            if method == "f1":
                tail = np.asarray([self.lanes[l]["tail_ratio"] for l in self.edges]).reshape(25, 6)
                gap = np.asarray(
                    [
                        self.lanes[o]["entry_m"] / self.layout["lengths"][o]
                        for _, _, _, o, _ in self.links
                    ]
                ).reshape(25, 12)
                prefix = np.zeros((25, 5, 6))
                for l, (i, k, _) in self.edges.items():
                    for p, s in enumerate(self.layout["signals"][self.ids[i]]):
                        prefix[i, p, k] = permission(self.lanes[l]["order"], s)[1] / 10
                # For each receiving movement, look up the downstream junction's
                # last three pre-action queue totals. Boundary links get an explicit mask.
                self.history.append(self.q.sum(-1) / 30)
                past = [self.history[0]] * (3 - len(self.history)) + list(self.history)
                downstream = [
                    np.where(self.down >= 0, q[self.down.astype(int)], 0)[:, None] for q in past
                ]
                x = append(
                    np.take_along_axis(tail, self.src, 1)[:, None],
                    gap[:, None],
                    np.take_along_axis(prefix, self.src[:, None], 2),
                    self.dst[:, None],
                    obs[:, None, :, 2],
                    obs[:, None, :, 6],
                    *downstream,
                    (self.down >= 0)[:, None],
                    np.full((25, 1, 1), self.previous is None),
                )
        elif method == "e3":
            self.history.append(x[:, 0, :, :7])
            seq = np.concatenate(
                [np.zeros_like(self.history[0])] * (3 - len(self.history)) + list(self.history), -1
            )
            x = np.concatenate(
                (
                    expand(seq),
                    x[..., 8:9],
                    x[..., 7:8],
                    np.broadcast_to(keep[..., None, None], (25, 5, 6, 1)),
                ),
                -1,
            )
        elif method == "e6":
            self.approach = {
                v[0]: (i, k)
                for l, (i, k, _) in self.edges.items()
                for v in self.lanes[l]["cars"]
                if v[1] > 50 and v[2] >= 0.1
            }
            self.data.follow.update(self.approach)
        elif method == "m14":
            turns = np.zeros((25, 6, 6), np.float32)
            for l, (i, k, js) in self.edges.items():
                lane = self.lanes[l]
                for r, j in enumerate(js):
                    turns[i, k, r] = lane["order"].count(j) / 10
                    turns[i, k, 3 + r] = sum(v[5] == j and v[2] >= 0.1 for v in lane["cars"]) / 10
            x = np.concatenate((x, expand(turns)), -1)
        elif method == "s123":
            x = append(self.down[:, None])
        if x.shape != (25, 5, *SHAPES[method]) or not np.isfinite(x).all():
            raise ValueError((method, x.shape))
        self.contexts[-1] = x.astype(np.float32, copy=False)
        return self.contexts[-1]

    def after_action(self, action, result):
        if self.method == "f1":
            self.telemetry = False
        super().after_action(action, result)
        if self.method == "f1":
            self.telemetry = True
            crossed = {(self.edges[l][0], v) for _, l, v, _, kind in self.data.events if kind == "out"}
            y = np.zeros(25, np.float32)
            for l, (i, _, _) in self.edges.items():
                y[i] += sum((i, v[0]) in crossed and v[2] < 0.1 for v in self.lanes[l]["cars"])
            self.labels[-1] = y
            self.cost.append(self.region @ self.period)
            self.period.fill(0)
            self.count["passed"] += len(crossed)
        elif self.method == "e3":
            self.labels[-1] = self.end_queue - self.q
        elif self.method == "e6":
            y = np.zeros((25, 6, 3), np.float32)
            for v, second in first_arrivals(self.data.events, self.approach).items():
                i, k = self.approach[v]
                y[i, k] += np.array([5, 10, 15]) >= second
            self.labels[-1] = y
        elif self.method == "m14":
            self.labels[-1][..., 0] = np.rint(self.labels[-1][..., 0] * 10)
            self.labels[-1][..., 1] = self.q
        elif self.method == "s123":
            self.labels[-1] = np.asarray(self.rewards[-1], np.float32)

    def supervision(self):
        if self.method == "f1":
            return np.concatenate((np.asarray(self.labels)[..., None], horizons(self.cost)), -1)
        return np.asarray(self.labels, np.float32)

    def predictions(self):
        return {k: np.stack([r[k] for r in self.raw_pred]) for k in self.raw_pred[0]}

    def arrays(self):
        data = super().arrays()
        data.update(self.predictions())
        data["region"] = self.region
        data["movements"] = np.asarray([self.layout["moves"][t] for t in self.ids])
        if self.method == "f1":
            data["regional_cost15"] = np.asarray(self.cost)
        return data

    def summary(self):
        result = super().summary()
        result["episode_wall_s"] = time.monotonic() - self.started
        out = self.predictions()
        p = np.asarray(self.policies)
        orig = out["base_policy"]
        a = np.asarray(self.actions)

        def chosen(v):
            return v[np.arange(len(a))[:, None], np.arange(25)[None, :], a]

        result.update(
            argmax_change=float((p.argmax(-1) != orig.argmax(-1)).mean()),
            branch_tv=float(np.abs(p - orig).sum(-1).mean() / 2),
            selected_probability=float(chosen(p).mean()),
        )
        t = self.supervision()
        if self.method == "f1":
            ok = t[..., 2] > 0
            service = out["service15"]
            cost = out["cost60"]
            result.update(
                service_mae=float(abs(chosen(service) - t[..., 0]).mean()),
                service_actual=float(t[..., 0].mean()),
                cost60_samples=int(ok.sum()),
                predicted_conflict=float((service.argmax(-1) != cost.argmin(-1)).mean()),
                constrained_mean=float(chosen(out["constrained"]).mean()),
            )
            if ok.any():
                result.update(
                    cost60_mae=float(abs(chosen(cost) - t[..., 1])[ok].mean()),
                    cost60_actual=float(t[..., 1][ok].mean()),
                )
        if self.method == "m1":
            result.update(match_dispersion=float(out["match_score"].sum(-1).std(-1).mean()))
        if self.method == "e3":
            delta = chosen(out["delta_queue"])
            result.update(
                delta_mae=float(abs(delta - t).mean()),
                persistence_mae=float(abs(t).mean()),
                drift_chosen=float(chosen(out["drift"]).mean()),
            )
        if self.method == "m14":
            active = t[..., 1] > 0
            result["occupied_lane_samples"] = int(active.sum())
            if active.any():
                result["prefix_mae"] = float(
                    abs(chosen(out["expected_prefix"]) - t[..., 0].clip(max=8))[active].mean()
                )
                result["first_pass_brier"] = float(
                    ((chosen(out["conditional_pass"])[..., 0] - (t[..., 0] > 0)) ** 2)[active].mean()
                )
        if self.method == "e6":
            for k, s in enumerate((5, 10, 15)):
                result[f"arrival_{s}_mae"] = float(abs(out["arrivals"][..., k] - t[..., k]).mean())
                result[f"arrival_{s}_actual"] = float(t[..., k].mean())
            result["mean_keep_probability"] = float(out["p_keep"][1:].mean())
        if self.method == "s123":
            for k, name in enumerate(("individual", "pair", "joint")):
                result[f"{name}_adv_abs"] = float(abs(out["credit_adv"][..., k]).mean())
        return result

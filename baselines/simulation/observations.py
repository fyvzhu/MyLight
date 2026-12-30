"""Grid5 policy inputs and training-only reward sensors in SUMO lane order."""

import itertools

import numpy as np

# Policy inputs and extra training targets. Geometry is sent once at reset.
_FIELDS = {
    "ippo": ("phase drq", ""),
    "idqn": ("phase drq", ""),
    "presslight": ("phase count out_count", "avg_pressure"),
    "frap": ("phase count links green", "avg_queue"),
    "mplight": ("phase count out_count links green", "mean_pressure"),
    "advanced_mplight": ("phase queue out_queue links green running", "mean_pressure"),
    "attendlight": (
        "queue out_queue links green moving_segments out_moving_segments",
        "mean_pressure",
    ),
    "attentionlight": ("phase queue links green", "mean_queue"),
    "colight": ("phase count neighbors green", "mean_queue"),
    "efficient_colight": ("phase queue out_queue neighbors links green", "mean_queue"),
    "advanced_colight": (
        "phase queue out_queue neighbors links green running",
        "mean_queue",
    ),
    "sociallight": ("phase first_wait out_count segments neighbors", "near_queue"),
    "coordlight": (
        "queue count left entered first_distance platoon neighbors",
        "out_queue",
    ),
    "coslight": (
        "phase count queue queue_length occupancy left links green",
        "out_queue wait_delta delay_delta",
    ),
}


class Observations:
    def __init__(self, env, algorithm):
        self.sim = env.simulator
        inputs, targets = _FIELDS[algorithm]
        self.fields = set(inputs.split())
        if not env.test:
            self.fields.update(targets.split())
        self.libsignal = algorithm in ("presslight", "frap")
        ids, cfg = env.tls_list, env.config_data
        inc = [cfg[i]["incoming_lane_list"] for i in ids]
        out = [cfg[i]["outgoing_lane_list"] for i in ids]
        self.incoming = list(itertools.chain.from_iterable(inc))
        self.outgoing = list(itertools.chain.from_iterable(out))
        self.lanes = list(dict.fromkeys(self.incoming + self.outgoing))
        indices = {lane: i for i, lane in enumerate(self.lanes)}
        self.indices = np.array([[indices[l] for l in row] for row in inc + out])
        self.static = {}
        if "links" in self.fields:
            links = []
            for i, tl in enumerate(ids):
                controlled = self.sim.trafficlight.getControlledLinks(tl)
                if len(controlled) != 12 or any(len(c) != 1 for c in controlled):
                    raise ValueError(f"incompatible controlled links at {tl}")
                links.append(
                    [(inc[i].index(c[0][0]), out[i].index(c[0][1])) for c in controlled]
                )
            self.static["links"] = np.asarray(links, dtype=np.int64)
        if "green" in self.fields:
            self.static["green"] = np.array(
                [
                    [
                        [state in "Gg" for state in phase]
                        for phase in cfg[tl]["action_space"]
                    ]
                    for tl in ids
                ],
                dtype=np.float32,
            )
        if "neighbors" in self.fields:
            self.static["neighbors"] = np.array(
                [
                    [ids.index(n) if n else -1 for n in cfg[i]["neighbor_list"]]
                    for i in ids
                ]
            )
        if "avg_queue" in self.fields:
            self.weights = np.array(
                [
                    [
                        1
                        / (
                            4
                            * sum(
                                other.rsplit("_", 1)[0] == l.rsplit("_", 1)[0]
                                for other in row
                            )
                        )
                        for l in row
                    ]
                    for row in inc
                ],
                np.float32,
            )
            self.waiting = set()
        self.measure = next(
            iter(
                self.fields
                & {"mean_queue", "mean_pressure", "avg_queue", "avg_pressure"}
            ),
            None,
        )
        self.spatial = self.fields & {
            "running",
            "first_distance",
            "platoon",
            "segments",
            "first_wait",
            "near_queue",
            "moving_segments",
            "queue_length",
            "occupancy",
        }
        if self.spatial or "drq" in self.fields:
            lanes = (
                self.lanes if "out_moving_segments" in self.fields else self.incoming
            )
            self.length = {l: self.sim.lane.getLength(l) for l in lanes}
        if "drq" in self.fields:
            self.vehicles = {l: {} for l in self.incoming}
        if "left" in self.fields:
            self.prev = {l: set() for l in self.incoming}
        self.time_loss = {}
        self.clear()

    def clear(self):
        self.stats = []
        self.seen = {}
        self.flow = {
            k: np.zeros(len(self.incoming), np.float32)
            for k in ("entered", "left")
            if k in self.fields
        }
        if "delay_delta" in self.fields:
            self.deltas = np.zeros((2, len(self.lanes)), np.float32)

    def tick(self):
        """Only interval-based rewards and histories need per-second sampling."""
        sim = self.sim
        if "drq" in self.fields:
            for lane, history in self.vehicles.items():
                for car in sim.lane.getLastStepVehicleIDs(lane):
                    if self.length[lane] - sim.vehicle.getLanePosition(car) > 200:
                        continue
                    speed = sim.vehicle.getSpeed(car)
                    self.seen.setdefault(lane, set()).add(car)
                    if car in history:
                        record = history[car]
                        record[0] += 1
                        record[1] += speed
                        if speed < 0.1 or record[2]:
                            record[2] += 1
                    else:
                        history[car] = [1, speed, 0]
        if self.flow:
            cars = {
                l: sim.lane.getLastStepVehicleIDs(l)
                for l in (self.lanes if "delay_delta" in self.fields else self.incoming)
            }
            for k, l in enumerate(self.incoming):
                now = set(cars[l])
                if "entered" in self.flow:
                    self.flow["entered"][k] += len(now - self.prev[l])
                self.flow["left"][k] += len(self.prev[l] - now)
                self.prev[l] = now
            if "delay_delta" in self.fields:
                losses = {}
                for j, l in enumerate(self.lanes):
                    for v in cars[l]:
                        losses[v] = sim.vehicle.getTimeLoss(v)
                        self.deltas[0, j] += float(sim.vehicle.getWaitingTime(v) > 0)
                        self.deltas[1, j] += max(
                            0, losses[v] - self.time_loss.get(v, losses[v])
                        )
                self.time_loss = losses
        if self.measure:
            if self.libsignal:
                values = self._within_200m(waiting=self.measure == "avg_queue")
                stat = (
                    (values[:25] * self.weights).sum(1)
                    if self.measure == "avg_queue"
                    else values[:25].sum(1) - values[25:].sum(1)
                )
            else:
                pressure = self.measure == "mean_pressure"
                values = self._lane_values(
                    sim.lane.getLastStepHaltingNumber, True, pressure
                )
                stat = values[:25].sum(1)
                if pressure:
                    stat = np.abs(stat - values[25:].sum(1))
            self.stats.append(stat)

    def _within_200m(self, waiting=False):
        """LibSignal counts vehicles by distance to their next TLS, not lane length."""
        counts = np.zeros(len(self.lanes), np.float32)
        for j, l in enumerate(self.lanes):
            for v in self.sim.lane.getLastStepVehicleIDs(l):
                lights = self.sim.vehicle.getNextTLS(v)
                if lights and lights[0][2] <= 200:
                    if waiting:
                        key = (l.rsplit("_", 1)[0], v)
                        if self.sim.vehicle.getWaitingTime(v) > 0:
                            self.waiting.add(key)
                        if key not in self.waiting:
                            continue
                    counts[j] += 1
        return counts[self.indices]

    def _lane_values(self, query, incoming, outgoing):
        if incoming and outgoing:
            return np.asarray([query(l) for l in self.lanes], np.float32)[self.indices]
        lanes = self.incoming if incoming else self.outgoing
        return np.asarray([query(l) for l in lanes], np.float32).reshape(25, 6)

    def observe(self, actions):
        result = {}
        if "phase" in self.fields:
            result["phase"] = np.asarray(actions, dtype=np.int64)
        if self.measure:
            result[self.measure] = (
                np.mean(self.stats, axis=0) if self.stats else np.zeros(25, np.float32)
            )
        for field, query in (
            ("count", self.sim.lane.getLastStepVehicleNumber),
            ("queue", self.sim.lane.getLastStepHaltingNumber),
        ):
            incoming, outgoing = field in self.fields, "out_" + field in self.fields
            if incoming or outgoing:
                values = (
                    self._within_200m()
                    if self.libsignal
                    else self._lane_values(query, incoming, outgoing)
                )
                if incoming:
                    result[field] = values[:25]
                if outgoing:
                    result["out_" + field] = values[-25:]
        for field, values in self.flow.items():
            result[field] = values.reshape(25, 6)
        if "delay_delta" in self.fields:
            result["wait_delta"] = self.deltas[0, self.indices[:25]]
            delays = self.deltas[1, self.indices]
            result["delay_delta"] = np.concatenate((delays[:25], delays[25:]), axis=1)
        if "drq" in self.fields:
            drq = result["drq"] = np.zeros((25, 6, 4), np.float32)
            for k, l in enumerate(self.incoming):
                history = self.vehicles[l]
                for v in set(history) - self.seen.get(l, set()):
                    del history[v]
                for n, speed, wait in history.values():
                    drq[divmod(k, 6)] += (not wait, wait, bool(wait), speed / n)
        if self.spatial:
            self._spatial(result)
        self.clear()
        return result

    def _spatial(self, result):
        sim = self.sim
        fields = self.spatial
        for name in fields:
            shape = (25, 6, 3) if name.endswith("segments") else (25, 6)
            result[name] = np.zeros(shape, np.float32)
        if "first_distance" in fields:
            result["first_distance"].fill(-1)
        for k, l in enumerate(self.incoming):
            x = divmod(k, 6)
            if "occupancy" in fields:
                result["occupancy"][x] = sim.lane.getLastStepOccupancy(l) / 100
            moving = []
            nearest = float("inf")
            for v in sim.lane.getLastStepVehicleIDs(l):
                d = max(0, self.length[l] - sim.vehicle.getLanePosition(v))
                if "segments" in fields:
                    if d < nearest:
                        nearest = d
                        result["first_wait"][x] = sim.vehicle.getWaitingTime(v)
                    if d < 300:
                        result["segments"][x][int(d // 100)] += 1
                    if (
                        "near_queue" in fields
                        and d < 100
                        and sim.vehicle.getSpeed(v) <= 0.1
                    ):
                        result["near_queue"][x] += 1
                elif sim.vehicle.getSpeed(v) > 0.1:
                    if "platoon" in fields:
                        moving.append(d)
                    elif "running" in fields and d <= 167:
                        result["running"][x] += 1
                    elif "moving_segments" in fields and d < 300:
                        result["moving_segments"][x][int(d // 100)] += 1
                elif "queue_length" in fields:
                    result["queue_length"][x] = max(
                        result["queue_length"][x], d + sim.vehicle.getLength(v)
                    )
            if moving:
                moving.sort()
                result["first_distance"][x] = moving[0]
                result["platoon"][x] = 1
                for a, b in itertools.pairwise(moving):
                    if b - a > 20:
                        break
                    result["platoon"][x] += 1
        if "out_moving_segments" in self.fields:
            cells = result["out_moving_segments"] = np.zeros((25, 6, 3), np.float32)
            for k, l in enumerate(self.outgoing):
                for v in sim.lane.getLastStepVehicleIDs(l):
                    d = max(0, self.length[l] - sim.vehicle.getLanePosition(v))
                    if d < 300 and sim.vehicle.getSpeed(v) > 0.1:
                        cells[divmod(k, 6)][int(d // 100)] += 1

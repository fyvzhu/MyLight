"""Read-only libsumo instrumentation. Events are timestamped within the decision window."""

from collections import Counter

from diagnostics import lane_state


class Collector:
    def __init__(self, env, measure):
        s = self.s = env.simulator
        ids = measure.ids
        moves = {t: env.tls_dict[t].traffic_movement_list for t in ids}
        incoming = dict(zip(ids, measure.incoming, strict=False))
        owner = {l: t for t in ids for l in incoming[t]}
        signals = {t: env.tls_dict[t].action_space for t in ids}
        self.edges = {l: s.lane.getEdgeID(l) for l in measure.lanes}
        self.lookup = {}
        for t in ids:
            links = s.trafficlight.getControlledLinks(t)
            if len(links) != len(moves[t]) or len(signals[t]) != 5:
                raise ValueError(f"Unexpected Grid5 layout {t}")
            for j, (l, out) in enumerate(moves[t]):
                if (l, out) not in [tuple(x[:2]) for x in links[j]]:
                    raise ValueError(f"Signal and movement order differ at {t} {j}")
                key = l, self.edges[out]
                if key in self.lookup:
                    raise ValueError(f"Ambiguous route mapping {key}")
                self.lookup[key] = j
        self.layout = dict(
            ids=ids,
            incoming=incoming,
            owner=owner,
            signals=signals,
            moves=moves,
            lengths=measure.length,
            regions=dict(zip(ids, measure.regions, strict=False)),
            edges=self.edges,
            sumo=s.getVersion(),
        )
        self.last = {}
        self.previous_flow = {}
        self.previous_q = {}

    def next_edge(self, v):
        route = self.s.vehicle.getRoute(v)
        k = self.s.vehicle.getRouteIndex(v) + 1
        return route[k] if 0 < k < len(route) else None

    def snapshot(self):
        s, lanes = self.s, {}
        for l, length in self.layout["lengths"].items():
            cars = [
                [
                    v,
                    length - s.vehicle.getLanePosition(v),
                    s.vehicle.getSpeed(v),
                    s.vehicle.getLength(v),
                    s.vehicle.getMinGap(v),
                    self.lookup.get((l, edge)),
                    edge,
                ]
                for v in s.lane.getLastStepVehicleIDs(l)
                for edge in [self.next_edge(v)]
            ]
            state = lanes[l] = lane_state(cars, length)
            state["past"] = self.previous_flow.get(l, {})
            state["dq"] = state["q"] - self.previous_q.get(l, 0)
            self.previous_q[l] = state["q"]
        return lanes

    def begin(self, lanes, targets):
        self.tracked = [l for t in targets for l in self.layout["incoming"][t]]
        self.last = {c[0]: (l, c[5]) for l in self.tracked for c in lanes[l]["cars"]}
        self.follow = {v for l in self.tracked for v in lanes[l]["platoon"]}
        self.events = []
        self.flow = {l: Counter() for l in self.tracked}
        self.previous_flow = self.flow

    def observe(self, k):
        s = self.s
        current = {}
        teleported = set(s.simulation.getStartingTeleportIDList())
        for l in self.tracked:
            for v in s.lane.getLastStepVehicleIDs(l):
                prior = self.last.get(v)
                if prior and prior[0] == l:
                    current[v] = prior
                else:
                    j = self.lookup.get((l, self.next_edge(v)))
                    current[v] = l, j
                    event = "lateral_in" if prior and self.edges[prior[0]] == self.edges[l] else "in"
                    self.flow[l][event] += 1
                    self.events.append([k, l, v, j, event])
                if v in self.follow and self.layout["lengths"][l] - s.vehicle.getLanePosition(v) <= 50:
                    self.events.append([k, l, v, current[v][1], "near"])
                    self.follow.remove(v)
        for v, (l, j) in self.last.items():
            if v in current and current[v][0] == l:
                continue
            if v in teleported:
                event = "teleport"
            elif v in current and self.edges[current[v][0]] == self.edges[l]:
                event = "lateral_out"
            else:
                event = "out"
            self.flow[l][event] += 1
            self.events.append([k, l, v, j, event])
        self.last = current


def outcome(layout, lanes, tls, events, signal):
    incoming = layout["incoming"][tls]
    crossed = {v for _, l, v, _, event in events if l in incoming and event == "out"}
    near = {v for _, l, v, _, event in events if l in incoming and event == "near"}
    result = {}
    for l in incoming:
        state = lanes[l]
        queued = [c for c in state["cars"] if c[2] < 0.1]
        group = set(state["platoon"])
        served_prefix = 0
        for c in queued:
            if c[0] not in crossed:
                break
            served_prefix += 1
        result[l] = dict(
            served=sum(c[0] in crossed for c in queued),
            served_prefix=served_prefix,
            green_served=sum(
                c[0] in crossed and c[5] is not None and signal[c[5]] in "Gg" for c in queued
            ),
            group_near=len(group & (near | crossed)),
            group_passed=len(group & crossed),
            passed=sum(x[1] == l and x[4] == "out" for x in events),
        )
    return result

"""Passive measurements. All features are available before the current action."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

LAGS = (1, 2, 4, 8)


def complete_internal_owners(net_file, tls_ids, known, external=None):
    """Include secondary SUMO internal links, not just controlled-link via lanes.

    A turning movement can have several internal edges. The junction's intLanes
    names the continuation edges while getControlledLinks names the first ones.
    Use the network topology, never a prefix guess or an even allocation.
    """
    root = ET.parse(net_file).getroot()
    lane_edge = {lane.attrib['id']: edge.attrib['id']
                 for edge in root.findall('edge') for lane in edge.findall('lane')}
    owners = dict(known); tls_index = {tls: i for i, tls in enumerate(tls_ids)}
    internal = {edge.attrib['id'] for edge in root.findall('edge') if edge.attrib.get('function')=='internal'}
    external = external or {}
    junctions = root.findall('junction')
    for _ in range(len(junctions)+1):
        changed = False
        for junction in junctions:
            edges = {lane_edge[l] for l in junction.attrib.get('intLanes', '').split() if l in lane_edge}
            incoming = {lane_edge[l] for l in junction.attrib.get('incLanes', '').split() if l in lane_edge}
            edges |= incoming & internal
            candidates = {owners[e] for e in edges if e in owners}
            if junction.attrib['id'] in tls_index: candidates.add(tls_index[junction.attrib['id']])
            if not candidates: candidates = {external[e] for e in incoming if e in external}
            if len(candidates)>1: raise ValueError('Conflicting internal-junction ownership: '+junction.attrib['id'])
            if len(candidates)==1:
                owner = next(iter(candidates))
                for edge in edges:
                    if edge not in owners: owners[edge] = owner; changed = True
        if not changed: break
    return owners


class Traffic:
    def __init__(self, env, detail=False):
        self.env = env; self.detail = detail
        self.rows = []; self.states = []; self.costs = []; self.seconds = []
        self.actions = []; self.rewards = []; self.policies = []; self.latents = []
        self.lane_rows = []; self.raw_max_wait = 0.
        self.departed = self.arrived = self.pending = self.teleports = 0
        self.b_seconds = self.pending_seconds = 0
        self.previous = None; self.held = None; self.history = []; self.flows = []
        self.prior_ids = {}; self.last_owner = {}; self.active = set(); self.initialized = False

    def setup(self):
        e = self.env; s = e.simulator
        self.n = len(e.tls_list); self.held = np.zeros(self.n)
        self.lanes = sorted({l for t in e.tls_dict.values() for pair in t.traffic_movement_list for l in pair})
        self.length = {l: max(1., s.lane.getLength(l)) for l in self.lanes}
        self.edge_owner = {}; self.flow_origin = {}; self.internal_owner = {}
        for i, tls in enumerate(e.tls_list):
            light = e.tls_dict[tls]
            for lane in light.incoming_lane_list:
                self.edge_owner[s.lane.getEdgeID(lane)] = i
            for links in s.trafficlight.getControlledLinks(tls):
                for link in links:
                    if link and len(link) > 2 and link[2]:
                        self.internal_owner[s.lane.getEdgeID(link[2])] = i
        for i, tls in enumerate(e.tls_list):
            for lane in e.tls_dict[tls].outgoing_lane_list:
                self.edge_owner.setdefault(s.lane.getEdgeID(lane), i)
        config = ET.parse(e.sumo_file_path).getroot()
        network = config.find('.//net-file')
        if network is None: raise ValueError('SUMO configuration has no network input')
        net_file = Path(e.sumo_file_path).parent/network.attrib['value']
        self.internal_owner = complete_internal_owners(net_file, e.tls_list, self.internal_owner, self.edge_owner)
        self.capacity = np.ones(self.n)
        for lane in s.lane.getIDList():
            edge = s.lane.getEdgeID(lane)
            if edge in self.edge_owner: self.capacity[self.edge_owner[edge]] += s.lane.getLength(lane)/7.5
        # Source ownership uses route-file information, including vehicles waiting to enter.
        for node in config.iter('route-files'):
            for name in node.attrib['value'].split(','):
                route = Path(e.sumo_file_path).parent/name
                for flow in ET.parse(route).getroot():
                    if 'from' in flow.attrib:
                        self.flow_origin[flow.attrib['id']] = flow.attrib['from']
        self.initialized = True

    def second(self):
        s = self.env.simulator
        self.active.update(s.simulation.getDepartedIDList())
        for v in s.simulation.getArrivedIDList():
            self.active.discard(v); self.last_owner.pop(v, None)
        self.departed += int(s.simulation.getDepartedNumber())
        self.arrived += int(s.simulation.getArrivedNumber())
        self.pending = len(s.simulation.getPendingVehicles())
        self.teleports += int(s.simulation.getStartingTeleportNumber())
        b = self.departed-self.arrived+self.pending
        self.b_seconds += b; self.pending_seconds += self.pending
        if self.detail:
            self.seconds.append([self.env.sumo_step, self.departed, self.arrived, self.pending, b, self.teleports])

    def capture(self, phase):
        if not self.initialized: self.setup()
        e = self.env; s = e.simulator
        lane = {}; queues = {}; waits = {}
        for l in self.lanes:
            ids = s.lane.getLastStepVehicleIDs(l); length = self.length[l]
            occupied = sum(s.vehicle.getLength(v)+s.vehicle.getMinGap(v) for v in ids)
            tail = any(s.vehicle.getLanePosition(v)-s.vehicle.getLength(v)<7.5 and s.vehicle.getSpeed(v)<.1 for v in ids)
            q = s.lane.getLastStepHaltingNumber(l); queues[l] = q
            waits[l] = max([s.vehicle.getWaitingTime(v) for v in ids] or [0.])
            lane[l] = (min(1., q*7.5/length), max(0., 1-occupied/length), float(tail))
        self.raw_max_wait = max(self.raw_max_wait, max(waits.values(), default=0.))
        if self.detail:
            self.lane_rows.append([[queues[l], *lane[l], waits[l]] for l in self.lanes])
        inventory = np.zeros(self.n); pending = np.zeros(self.n)
        # Every inserted vehicle is assigned once. Keep the last owner for teleporting vehicles.
        visible = set(s.vehicle.getIDList())
        for v in visible:
            edge = s.vehicle.getRoadID(v)
            owner = self.edge_owner.get(edge, self.internal_owner.get(edge, self.last_owner.get(v)))
            if owner is None: raise ValueError('No physical owner for active vehicle '+v+' on '+edge)
            self.last_owner[v] = owner; inventory[owner] += 1
        expected = self.departed-self.arrived
        # SUMO temporarily removes teleporting vehicles from vehicle.getIDList().
        if inventory.sum() != expected:
            arrived = set(s.simulation.getArrivedIDList())
            for v in arrived: self.last_owner.pop(v, None)
            missing = [v for v in self.last_owner if v not in visible]
            # Remove vehicles that arrived in earlier seconds using the per-second active ledger.
            missing = [v for v in missing if v in getattr(self, 'active', set())]
            for v in missing: inventory[self.last_owner[v]] += 1
        for v in s.simulation.getPendingVehicles():
            prefix = v.rsplit('.', 1)[0]
            edge = self.flow_origin.get(prefix, self.flow_origin.get(v))
            if edge not in self.edge_owner: raise ValueError('No source owner for pending vehicle '+v)
            pending[self.edge_owner[edge]] += 1
        if inventory.sum()+pending.sum() != expected+self.pending:
            raise ValueError('Local/global outstanding-demand conservation failed')
        receiving = np.zeros((*phase.shape[:2], 8), np.float32)
        delayed = np.zeros_like(receiving); state = np.zeros((self.n, 8), np.float32)
        cost = np.zeros((self.n, 2), np.float32)
        observed_entries = {}
        for edge in self.edge_owner:
            ids = set(s.edge.getLastStepVehicleIDs(edge))
            observed_entries[edge] = len(ids-self.prior_ids.get(edge, ids))
            self.prior_ids[edge] = ids
        self.flows.append(observed_entries)
        for i, tls in enumerate(e.tls_list):
            light = e.tls_dict[tls]
            incoming = sorted(set(light.incoming_lane_list)); outgoing = sorted(set(light.outgoing_lane_list))
            q = sum(queues[l] for l in incoming)
            free = min(lane[l][1] for l in outgoing)
            tail = max(lane[l][2] for l in outgoing)
            wait = max(waits[l] for l in incoming)
            state[i] = [q/self.capacity[i], free, tail, min(wait/120., 5.),
                        inventory[i]/self.capacity[i], pending[i]/self.capacity[i],
                        min(self.held[i]/8., 1.), (inventory[i]+pending[i])/self.capacity[i]]
            cost[i] = [max(0., min(wait/120., 5.)-1), (inventory[i]+pending[i])/self.capacity[i]]
            for a, weights in enumerate(phase[i]):
                rows = []; w = []; arrival = []
                for weight, (il, ol) in zip(weights, light.traffic_movement_list):
                    if weight <= 0: continue
                    iq, _, _ = lane[il]; oq, ofree, otail = lane[ol]
                    rows.append([iq, ofree, otail, oq, iq*ofree, iq*otail]); w.append(weight)
                    edge = s.lane.getEdgeID(il)
                    travel = self.length[il]/max(s.lane.getMaxSpeed(il), .1)
                    lag = max(1, min(8, int(np.ceil(travel/e.sumo_steps_green_phase))))
                    counts = self.flows[-1-lag].get(edge, 0) if len(self.flows)>lag else 0
                    arrival.append(min(1., counts*7.5/self.length[il]))
                if not rows: continue
                r = np.asarray(rows); known = self.previous is not None
                prev = float(known and self.previous[i] == a)
                base = [np.average(r[:, 0], weights=w), r[:, 1].min(), r[:, 2].max(), r[:, 3].max(),
                        np.average(r[:, 4], weights=w), np.average(r[:, 5], weights=w), prev,
                        min(self.held[i]/8., 1.) if prev else 0.]
                receiving[i, a] = base
                delayed[i, a] = [base[0], np.average(arrival, weights=w), *base[1:4], base[5], *base[6:8]]
        current = np.stack([receiving, delayed])
        history = [current-self.history[-h] if len(self.history)>=h else np.zeros_like(current) for h in LAGS]
        feature = np.concatenate([current, *history], -1)
        self.history.append(current); self.rows.append(feature); self.states.append(state); self.costs.append(cost)
        return feature

    def after_action(self, action, result):
        now = np.array([action[t] for t in self.env.tls_list])
        self.actions.append(now); self.rewards.append(list(result[1].values()))
        self.held = np.where(now == self.previous, self.held+1, 1) if self.previous is not None else np.ones(self.n)
        self.previous = now

    def summary(self):
        states = np.asarray(self.states)
        return dict(traffic_seed=int(self.env.seed), departed=self.departed, completed=self.arrived,
                    pending=self.pending, inserted_unfinished=self.departed-self.arrived,
                    outstanding=self.departed-self.arrived+self.pending,
                    all_unfinished_vehicle_seconds=self.b_seconds, pending_vehicle_seconds=self.pending_seconds,
                    teleports=self.teleports, decision_samples=len(self.states),
                    queue_density_mean=float(states[..., 0].mean()),
                    receiving_free_mean=float(states[..., 1].mean()), entry_tail_rate=float(states[..., 2].mean()),
                    max_continuous_wait_seconds=float(self.raw_max_wait),
                    switch_rate=float((np.diff(np.asarray(self.actions), axis=0)!=0).mean()) if len(self.actions)>1 else 0.)

    def arrays(self):
        result = {k: np.asarray(v) for k, v in dict(features=self.rows, state=self.states, costs=self.costs,
                actions=self.actions, rewards=self.rewards, policies=self.policies, seconds=self.seconds,
                lane_data=self.lane_rows).items()}
        result['lane_ids'] = np.asarray(self.lanes); result['tls_ids'] = np.asarray(self.env.tls_list)
        result['lane_columns'] = np.asarray(['halting_count', 'queue_density', 'free_footprint_ratio', 'entry_tail', 'max_wait_s'])
        return result

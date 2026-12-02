"""Unique-lane measurements and fixed, untuned phase heuristics."""
import copy
import numpy as np


class Measurements:
    def __init__(self, env):
        self.env = env; self.sim = env.simulator
        self.ids = list(env.tls_list)
        self.incoming = [sorted(set(env.tls_dict[t].incoming_lane_list)) for t in self.ids]
        self.lanes = sorted(l for l in self.sim.lane.getIDList() if not l.startswith(':'))
        self.capacity = {l:self.sim.lane.getLength(l)/7.5 for l in self.lanes}
        self.length = {l:self.sim.lane.getLength(l) for l in self.lanes}
        self.regions = []
        for i,t in enumerate(self.ids):
            neighbors = [x for x in env.neighbor_dict[t] if x in self.ids]
            region = sorted(set([i]+[self.ids.index(x) for x in neighbors]))
            self.regions.append(region)
        self.previous = [self.vehicle_set(lanes) for lanes in self.incoming]
        self.departed = self.arrived = 0

    def vehicle_set(self, lanes):
        return set(v for lane in lanes for v in self.sim.lane.getLastStepVehicleIDs(lane))

    def state(self):
        return dict(previous=copy.deepcopy(self.previous), departed=self.departed, arrived=self.arrived)

    def restore(self, state):
        self.previous = copy.deepcopy(state['previous'])
        self.departed = state['departed']; self.arrived = state['arrived']

    def second(self):
        s = self.sim
        self.departed += int(s.simulation.getDepartedNumber())
        self.arrived += int(s.simulation.getArrivedNumber())
        pending = len(s.simulation.getPendingVehicles())
        teleporting = set(s.simulation.getStartingTeleportIDList())
        current = [self.vehicle_set(ls) for ls in self.incoming]
        # Union across all incoming lanes avoids counting lane changes as departures.
        discharge = [len((before-after)-teleporting) for before,after in zip(self.previous,current)]
        self.previous = current
        queues = [sum(s.lane.getLastStepHaltingNumber(l) for l in ls) for ls in self.incoming]
        global_queue = sum(s.lane.getLastStepHaltingNumber(l) for l in self.lanes)
        return [self.departed, self.arrived, pending, self.departed-self.arrived+pending,
                global_queue, int(s.simulation.getStartingTeleportNumber()), *queues, *discharge]

    def physical(self):
        s = self.sim; lane = {}
        for l in self.lanes:
            ids = s.lane.getLastStepVehicleIDs(l)
            occupied = sum(s.vehicle.getLength(v)+s.vehicle.getMinGap(v) for v in ids)
            arrival = sum(s.vehicle.getSpeed(v)>.1 and self.length[l]-s.vehicle.getLanePosition(v)
                          <=s.vehicle.getSpeed(v)*15 for v in ids)
            tail = any(s.vehicle.getSpeed(v)<.1 and s.vehicle.getLanePosition(v)-s.vehicle.getLength(v)<7.5 for v in ids)
            lane[l] = dict(queue=int(s.lane.getLastStepHaltingNumber(l)),
                arrivals_15s=arrival, free=max(0.,1-occupied/max(self.length[l],1.)),
                free_vehicles=max(0.,(self.length[l]-occupied)/7.5), tail=int(tail))
        return lane

    def receiving(self, focal):
        s=self.sim;lanes=sorted(set(self.env.tls_dict[self.ids[focal]].outgoing_lane_list))
        free=[];tails=[]
        for lane in lanes:
            vehicles=s.lane.getLastStepVehicleIDs(lane)
            footprint=sum(s.vehicle.getLength(v)+s.vehicle.getMinGap(v) for v in vehicles)
            free.append(max(0.,1-footprint/max(self.length[lane],1.)))
            tails.append(any(s.vehicle.getSpeed(v)<.1 and s.vehicle.getLanePosition(v)-s.vehicle.getLength(v)<7.5 for v in vehicles))
        return dict(downstream_free_mean=float(np.mean(free)),downstream_free_min=float(min(free)),
                    downstream_entry_tail_fraction=float(np.mean(tails)))

    def green_without_discharge(self, focal, row):
        if row[6+len(self.ids)+focal]>0:return 0
        tls=self.ids[focal];s=self.sim
        signals=s.trafficlight.getRedYellowGreenState(tls)
        return int(any(signals[k] in 'Gg' and any(link and s.lane.getLastStepHaltingNumber(link[0])>0 for link in links)
                       for k,links in enumerate(s.trafficlight.getControlledLinks(tls))))

    def heuristics(self, i, phase, previous, lane):
        light = self.env.tls_dict[self.ids[i]]; pressure=[]; queue_model=[]
        demand = sum(lane[l]['queue'] for l in self.incoming[i])
        restriction = 0.
        for p, weights in enumerate(phase[:len(light.action_space)]):
            score=0.; receiving={}; green={}
            for weight,(il,ol) in zip(weights,light.traffic_movement_list):
                if weight<=0: continue
                score += weight*(lane[il]['queue']-lane[ol]['queue'])
                green[il] = max(green.get(il,0.),float(weight))
                # Conservative estimate; include a simple current-signal release proxy.
                release = 0.
                for tls in self.ids:
                    other=self.env.tls_dict[tls]
                    signals=self.sim.trafficlight.getRedYellowGreenState(tls)
                    for k,links in enumerate(self.sim.trafficlight.getControlledLinks(tls)):
                        if signals[k] in 'Gg' and any(link and link[0]==ol for link in links):
                            release=7.5; break
                    if release: break
                receiving.setdefault(il,[]).append(lane[ol]['free_vehicles']+release)
                restriction=max(restriction,lane[il]['queue']*(1-lane[ol]['free']))
            duration=15 if previous is None or previous==p else 10
            forecast=0.
            for il in self.incoming[i]:
                stock=lane[il]['queue']+lane[il]['arrivals_15s']
                service=min(stock,.5*duration*green.get(il,0.),
                            min(receiving.get(il,[0.])))
                forecast+=max(0.,stock-service)
            pressure.append(score);queue_model.append(forecast)
        def choose(values, maximize):
            best=max(values) if maximize else min(values)
            ties=[j for j,v in enumerate(values) if abs(v-best)<1e-9]
            return int(previous) if previous in ties else ties[0]
        return dict(pressure_scores=pressure, queue_model_scores=queue_model,
                    pressure=choose(pressure,True), queue_model=choose(queue_model,False),
                    demand=demand, receiving_restriction=restriction)

    def costs(self, seconds, focal, horizon):
        a=np.asarray(seconds[:horizon],dtype=np.float64);n=len(self.ids)
        q=a[:,6:6+n];cross=a[:,6+n:6+2*n]
        region=self.regions[focal]
        return dict(regional_queue_vehicle_seconds=float(q[:,region].sum()),
            focal_queue_vehicle_seconds=float(q[:,focal].sum()),
            global_queue_vehicle_seconds=float(a[:,4].sum()),
            pending_vehicle_seconds=float(a[:,2].sum()),
            all_unfinished_vehicle_seconds=float(a[:,3].sum()),
            focal_discharge=float(cross[:,focal].sum()),
            network_completed=float(a[-1,1]-self.arrived),
            network_departed=float(a[-1,0]-self.departed),teleports=float(a[:,5].sum()))

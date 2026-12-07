"""Causal measured-flow/service inputs; global traffic truth is diagnostics only."""
from collections import deque
import importlib.util
from pathlib import Path
import numpy as np

try:
    from engine_traffic import Traffic as PassiveTraffic
except ImportError:
    spec=importlib.util.spec_from_file_location('screen_passive',Path(__file__).resolve().parents[1]/'disppo_lab/lab_traffic.py')
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    PassiveTraffic=legacy.Traffic


class FlowHistory:
    def __init__(self,seconds):self.seconds=float(seconds);self.events=deque();self.first=None
    def add(self,timestamp,counts):
        timestamp=float(timestamp)
        if self.events and timestamp<self.events[-1][0]:raise ValueError('Flow timestamps must increase')
        if self.first is None:self.first=timestamp
        self.events.append((timestamp,dict(counts)))
        while self.events and self.events[0][0]<timestamp-self.seconds:self.events.popleft()
    def count(self,edge,now,lag,window):
        if lag<0 or window<=0:raise ValueError('Nonnegative lag and positive window required')
        left,right=now-lag-window,now-lag
        return float(sum(v.get(edge,0) for t,v in self.events if left<=t<right))
    def ready(self,now,lag,window):return self.first is not None and self.first<=now-lag-window


class ServiceMemory:
    """Observed stopped residence, not a vehicle's unobserved total waiting age."""
    def __init__(self,lanes):
        self.debt={lane:0. for lane in lanes};self.current={lane:[] for lane in lanes}
        self.since={};self.now=None
    def advance(self,now,lane_ids,stopped_ids,discharge):
        now=float(now);dt=0. if self.now is None else now-self.now
        if dt<0:raise ValueError('Service history moved backwards')
        previous_stopped=set(self.since)
        for v in previous_stopped-set(stopped_ids):self.since.pop(v)
        for v in stopped_ids:self.since.setdefault(v,now)
        for lane in self.debt:
            ids=list(lane_ids.get(lane,[]))
            if not ids or discharge.get(lane,0)>0:self.debt[lane]=0.
            elif self.current[lane]:self.debt[lane]+=dt
            self.current[lane]=[v for v in ids if v in stopped_ids]
        self.now=now
    def max_observed_wait(self,lane):
        return max([self.now-self.since[v] for v in self.current[lane] if v in self.since] or [0.])


class DischargeTracker:
    """Keep detector exits until the vehicle actually crosses its incoming edge."""
    def __init__(self,in_edge):self.edges=dict(in_edge);self.previous={};self.pending={}
    def advance(self,lane_ids,roads,teleports):
        result={lane:0 for lane in self.edges}
        detected={v for ids in lane_ids.values() for v in ids}
        for lane,old in self.previous.items():
            for vehicle in old-set(lane_ids[lane]):self.pending[vehicle]=lane
        for vehicle,lane in list(self.pending.items()):
            if vehicle in teleports or vehicle not in roads or vehicle in detected:
                self.pending.pop(vehicle)
            elif roads[vehicle]!=self.edges[lane]:
                result[lane]+=1;self.pending.pop(vehicle)
        self.previous={lane:set(ids) for lane,ids in lane_ids.items()}
        return result


class Traffic(PassiveTraffic):
    def __init__(self,env,method,detail=False):
        super().__init__(env,detail)
        self.method=method;self.contexts=[];self.groups=[];self.teacher_labels=[];self.teacher_margins=[]
        self.teacher_diagnostics=[];self._sensor_ready=False;self._edge_ids={};self._seen_detectors={}
        self._last_capture_discharge={};self._discharge_total={};self._elapsed=0.;self._previous_physical=None

    def setup(self):
        super().setup();e=self.env;s=e.simulator
        self.incoming=sorted({lane for t in e.tls_dict.values() for lane in t.incoming_lane_list})
        self.detectors={lane:t.incoming_detector_list[t.incoming_lane_list.index(lane)]
                        for t in e.tls_dict.values() for lane in t.incoming_lane_list}
        self.in_edge={lane:s.lane.getEdgeID(lane) for lane in self.incoming}
        self.lag={lane:s.lane.getLength(lane)/max(s.lane.getMaxSpeed(lane),.1) for lane in self.incoming}
        self.connected_edges={s.lane.getEdgeID(lane) for t in e.tls_dict.values() for lane in t.outgoing_lane_list}
        self.flow_history=FlowHistory(max(180.,max(self.lag.values())+60.))
        self.memory=ServiceMemory(self.incoming)
        self.discharge_tracker=DischargeTracker(self.in_edge)
        self._discharge_total={lane:0 for lane in self.incoming}
        self._last_capture_discharge=self._discharge_total.copy()
        self._elapsed=np.zeros(self.n)
        self.roles=np.asarray([int(sum(x is not None for x in t.neighbor_list)>=4)
                               for t in e.tls_dict.values()],dtype=np.int64)
        if self.method in ('b','c'):self._sense()

    def _sense(self):
        s=self.env.simulator;now=float(s.simulation.getTime())
        if self.method=='b':
            entered={}
            for edge in self.connected_edges:
                ids=set(s.edge.getLastStepVehicleIDs(edge))
                entered[edge]=len(ids-self._edge_ids.get(edge,ids));self._edge_ids[edge]=ids
            self.flow_history.add(now,entered)
        if self.method=='c':
            lane_ids={lane:list(s.lanearea.getLastStepVehicleIDs(det)) for lane,det in self.detectors.items()}
            stopped={v for ids in lane_ids.values() for v in ids if s.vehicle.getSpeed(v)<.1}
            visible=set(s.vehicle.getIDList());teleport=set(s.simulation.getStartingTeleportIDList())
            tracked=set(self.discharge_tracker.pending)
            tracked.update(v for ids in self.discharge_tracker.previous.values() for v in ids)
            roads={v:s.vehicle.getRoadID(v) for v in tracked & visible}
            discharge=self.discharge_tracker.advance(lane_ids,roads,teleport)
            for lane,number in discharge.items():self._discharge_total[lane]+=number
            self._seen_detectors={lane:set(ids) for lane,ids in lane_ids.items()}
            self.memory.advance(now,lane_ids,stopped,discharge)
        self._sensor_ready=True

    def second(self):
        super().second()
        if self.initialized and self.method in ('b','c'):self._sense()

    def capture(self,phase):
        result=super().capture(phase);self.groups.append(self.roles.copy());return result

    def actor_context(self,obs,phase):
        e=self.env;n,p=phase.shape[:2]
        if self.method=='a':
            from timing import context
            result=context(e,obs,phase)
        else:
            result=np.zeros((n,p,6 if self.method in ('b','c') else 0),np.float32)
            if self.method in ('b','c'):
                now=float(e.simulator.simulation.getTime())
                for i,tls in enumerate(e.tls_list):
                    light=e.tls_dict[tls];all_lanes=set(light.incoming_lane_list)
                    for a,weights in enumerate(phase[i]):
                        served={il for w,(il,ol) in zip(weights,light.traffic_movement_list) if w>0}
                        if not served:continue
                        if self.method=='b':
                            linked=[l for l in served if self.in_edge[l] in self.connected_edges]
                            if linked:
                                aligned=[self.flow_history.count(self.in_edge[l],now,self.lag[l],15.) for l in linked]
                                recent=[self.flow_history.count(self.in_edge[l],now,0.,15.) for l in linked]
                                previous=[self.flow_history.count(self.in_edge[l],now,self.lag[l]+15.,15.) for l in linked]
                                ready=[self.flow_history.ready(now,self.lag[l],15.) for l in linked]
                                result[i,a]=[np.mean(aligned)/10.,np.mean(recent)/10.,np.mean(previous)/10.,
                                             np.mean(ready),np.mean([self.lag[l] for l in linked])/60.,len(linked)/len(served)]
                        else:
                            waiting=all_lanes-served
                            passed=lambda lanes:sum(self._discharge_total[l]-self._last_capture_discharge[l] for l in lanes)
                            result[i,a]=[max(self.memory.max_observed_wait(l) for l in served)/120.,
                                max([self.memory.max_observed_wait(l) for l in waiting] or [0.])/120.,
                                np.mean([self.memory.debt[l] for l in served])/120.,passed(served)/10.,passed(waiting)/10.,
                                self._elapsed[i]/60. if np.array_equal(np.asarray(obs)[i,:len(weights),0],weights) else 0.]
                if self.method=='c':self._last_capture_discharge=self._discharge_total.copy()
            result=np.clip(result,0,10).astype(np.float32)
        if not np.isfinite(result).all():raise ValueError('Nonfinite causal Actor context')
        self.contexts.append(result);return result

    def after_action(self,action,result):
        now=np.asarray([action[t] for t in self.env.tls_list])
        if self.method=='a':now=now//3
        if self._previous_physical is None:
            self._elapsed=np.full(len(now),self.env.sumo_steps_green_phase,dtype=float)
        else:
            self._elapsed=np.where(now==self._previous_physical,self._elapsed+self.env.sumo_steps_green_phase,
                                   self.env.sumo_steps_green_phase-self.env.sumo_steps_yellow_phase)
        self._previous_physical=now
        super().after_action(action,result)

    def arrays(self):
        result=super().arrays();result.update(actor_context=np.asarray(self.contexts),groups=np.asarray(self.groups),
            teacher_labels=np.asarray(self.teacher_labels),teacher_margins=np.asarray(self.teacher_margins))
        return result

    def summary(self):
        # Native calculate_advantage_values closes SUMO before Runner.job returns.
        result=super().summary();result.update(simulation_seconds=float(self.env.sumo_step-self.env.start_simulation_step),
            method=self.method,actor_context_samples=len(self.contexts),
            actor_context_abs_mean=float(np.abs(np.asarray(self.contexts)).mean()) if self.contexts and self.contexts[0].size else 0.,
            teacher_queries=len(self.teacher_diagnostics),teacher_simseconds=sum(d.get('simseconds',d.get('simulation_seconds',0.)) for d in self.teacher_diagnostics),
            teacher_query_ids=[d['query'] for d in self.teacher_diagnostics],
            teacher_prefix_simseconds=sum(d.get('prefix_simseconds',0) for d in self.teacher_diagnostics))
        if self.method=='a' and self.actions:
            actions=np.asarray(self.actions);physical=actions//3
            result.update(switch_rate=float((np.diff(physical,axis=0)!=0).mean()) if len(physical)>1 else 0.,
                duration_choice_counts=np.bincount((actions%3).ravel(),minlength=3).tolist(),
                locked_fraction=float((np.asarray(self.contexts)[...,1]>0).any(-1).mean()))
        return result

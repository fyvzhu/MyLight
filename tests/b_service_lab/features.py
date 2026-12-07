"""Reuse old B ledger/history; estimate causal candidate service, log outcomes only."""
from collections import defaultdict,deque
from pathlib import Path
import json
import numpy as np
from legacy_features import Traffic as LegacyTraffic
from service import ArrivalMemory,arrival_probability,effective_green,estimate,context,CHANNELS

CFG=json.loads(Path(__file__).with_name('screen_config.json').read_text())['service'] if Path(__file__).with_name('screen_config.json').exists() else dict(saturation=.5,footprint=7.5,arrival_samples=40,arrival_window=240.,exit_window=30.)

class Traffic(LegacyTraffic):
    def __init__(self,env,method,detail=False):
        super().__init__(env,'b',detail)
        self.legacy_contexts=[];self.forecasts=[];self.outcomes=[];self.reliability_rows=[]
        self._vehicles={};self._entry={};self._reached=set();self._excluded=set();self._sizes={}
        self._arrivals=defaultdict(int);self._exits=defaultdict(int);self._exit_history=deque()
        self.match_count=0;self.excluded_teleport_count=0;self._at_capture=None
    def setup(self):
        super().setup();s=self.env.simulator
        self.arrival_memory=ArrivalMemory(CFG['arrival_samples'],CFG['arrival_window'])
        self._length={l:s.lane.getLength(l) for l in self.lanes}
        self._speed={l:s.lane.getMaxSpeed(l) for l in self.lanes}
        self._edges={l:s.lane.getEdgeID(l) for l in self.lanes}
        self._start=float(s.simulation.getTime());self._now=self._start
        self._measure()
    def _measure(self):
        s=self.env.simulator;now=float(s.simulation.getTime());self._now=now
        tele=set(s.simulation.getStartingTeleportIDList())|set(s.simulation.getEndingTeleportIDList())
        self.excluded_teleport_count+=len(tele);self._excluded.update(tele)
        for v in tele:self._entry.pop(v,None);self._reached.discard(v)
        positions={};ids={}
        for lane in self.lanes:
            ids[lane]=list(s.lane.getLastStepVehicleIDs(lane))
            for v in ids[lane]:
                positions[v]=(lane,s.vehicle.getLanePosition(v),s.vehicle.getSpeed(v))
                if v not in self._sizes:self._sizes[v]=s.vehicle.getLength(v)+s.vehicle.getMinGap(v)
        visible=set(s.vehicle.getIDList());arrived=set(s.simulation.getArrivedIDList());exits=defaultdict(int)
        for v,(lane,pos,speed) in self._vehicles.items():
            if v in self._excluded:continue
            current=positions.get(v)
            road=self._edges[current[0]] if current else s.vehicle.getRoadID(v) if v in visible else None
            if road!=self._edges[lane]:
                if road is not None or v in arrived:self._exits[lane]+=1;exits[lane]+=1
                self._entry.pop(v,None);self._reached.discard(v)
        for v,(lane,pos,speed) in positions.items():
            if lane not in self.in_edge or v in self._excluded:continue
            edge=self._edges[lane];old=self._vehicles.get(v)
            if old is None or self._edges[old[0]]!=edge:
                if edge in self.connected_edges:self._entry[v]=(edge,now)
                self._reached.discard(v)
            if self._length[lane]-pos<=50. and v not in self._reached:
                self._arrivals[lane]+=1;self._reached.add(v)
                entry=self._entry.pop(v,None)
                if entry is not None:
                    self.arrival_memory.add(edge,now,now-entry[1]);self.match_count+=1
        for v in arrived:self._sizes.pop(v,None)
        self._vehicles=positions;self._lane_ids=ids;self._exit_history.append((now,dict(exits)))
        while self._exit_history and self._exit_history[0][0]<=now-CFG['exit_window']:self._exit_history.popleft()
    def second(self):
        super().second()
        if self.initialized:self._measure()
    def _lane_features(self):
        s=self.env.simulator;age_by_edge=defaultdict(list)
        for v,(edge,entry) in self._entry.items():age_by_edge[edge].append(self._now-entry)
        lane_features={};arrival50={};stats={}
        for lane in self.incoming:
            edge=self.in_edge[lane];free=max(0.,self._length[lane]-50.)/max(self._speed[lane],.1)
            info=self.arrival_memory.statistics(edge,self._now,free,age_by_edge[edge]);stats[lane]=info
            queue=0;total=0.;reliable=0.;a50=0.
            for v in self._lane_ids.get(lane,[]):
                _,pos,speed=self._vehicles[v]
                if speed<.1:queue+=1;continue
                distance=max(0.,self._length[lane]-pos)
                instant=max(0.,distance-50.)/max(speed,1.)
                entry=self._entry.get(v)
                historic=max(0.,info['median']-(self._now-entry[1])) if entry else instant
                eta50=info['reliability']*historic+(1-info['reliability'])*instant
                eta=eta50+min(distance,50.)/max(speed,1.)
                chance=arrival_probability(eta,info['spread'] if distance>50 else 2.,self.env.sumo_steps_green_phase)
                confidence=info['reliability'] if distance>50 else 1.
                total+=chance;reliable+=confidence*chance
                if distance>50:a50+=arrival_probability(eta50,info['spread'],self.env.sumo_steps_green_phase)
            lane_features[lane]=dict(queue=float(queue),arrivals=total,reliability=reliable/total if total>1e-12 else info['reliability'],spread=info['spread'])
            arrival50[lane]=a50
        return lane_features,arrival50,stats
    def _receiving(self):
        e=self.env;result={};now_green={}
        for tls in e.tls_list:
            t=e.tls_dict[tls];p=e.pre_actions_dict[tls]
            if p is None:p=0
            weights=list(t.phase_movement_dict.values())[p]
            for w,(il,ol) in zip(weights,t.traffic_movement_list):now_green[il]=max(now_green.get(il,0.),float(w))
        elapsed=max(1.,min(CFG['exit_window'],self._now-self._start))
        for lane in self.lanes:
            ids=self._lane_ids.get(lane,[]);space=max(0.,self._length[lane]-sum(self._sizes[v] for v in ids))/CFG['footprint']
            rate=sum(row.get(lane,0) for t,row in self._exit_history)/elapsed
            green=now_green.get(lane,1.)
            # Current-green drainage is uncertain: combine with measured exits,
            # and never drain more than the vehicles already present.
            drain=min(len(ids),self.env.sumo_steps_green_phase*(.5*min(rate,CFG['saturation'])+.5*CFG['saturation']*green*min(1.,len(ids)/5.)))
            result[lane]=dict(space=space,drain=drain)
        return result
    def actor_context(self,obs,phase):
        legacy=super().actor_context(obs,phase);self.contexts.pop();self.legacy_contexts.append(legacy.copy())
        lanes,a50,stats=self._lane_features();receiving=self._receiving();e=self.env
        result=np.zeros((*phase.shape[:2],12),np.float32);forecast=np.zeros((*phase.shape[:2],4),np.float32)
        for i,tls in enumerate(e.tls_list):
            light=e.tls_dict[tls];local={l:lanes[l] for l in set(light.incoming_lane_list)}
            for p,weights in enumerate(phase[i]):
                if not np.any(weights>0):continue
                green=effective_green(e.pre_actions_dict[tls],p,e.sumo_steps_green_phase,e.sumo_steps_yellow_phase)
                row=estimate(local,receiving,light.traffic_movement_list,weights[:len(light.traffic_movement_list)],green,CFG['saturation'])
                result[i,p]=context(row,e.sumo_steps_green_phase)
                served={il for w,(il,ol) in zip(weights,light.traffic_movement_list) if w>0}
                forecast[i,p]=[sum(a50[l] for l in served),row['service'],row['queue'],row['competition']]
        self.contexts.append(result);self.forecasts.append(forecast)
        self.reliability_rows.append([np.mean([s['reliability'] for s in stats.values()]),
            sum(s['overdue'] for s in stats.values()),self.match_count,len(self._entry)])
        self._at_capture=(dict(self._arrivals),dict(self._exits),phase.copy())
        return result
    def after_action(self,action,result):
        before_a,before_d,phase=self._at_capture;labels=[]
        for i,tls in enumerate(self.env.tls_list):
            light=self.env.tls_dict[tls];p=int(action[tls]);weights=phase[i,p]
            served={il for w,(il,ol) in zip(weights,light.traffic_movement_list) if w>0}
            labels.append([sum(self._arrivals[l]-before_a.get(l,0) for l in served),
                           sum(self._exits[l]-before_d.get(l,0) for l in served)])
        self.outcomes.append(labels);super().after_action(action,result)
    def arrays(self):
        out=super().arrays();out.update(legacy_b_context=np.asarray(self.legacy_contexts),
            service_forecasts=np.asarray(self.forecasts),service_outcomes=np.asarray(self.outcomes),
            arrival_reliability=np.asarray(self.reliability_rows));return out
    def summary(self):
        out=super().summary();n=len(self.outcomes)
        chosen=np.asarray(self.actions[:n]);pred=np.asarray(self.forecasts)[:n]
        labels=np.asarray(self.outcomes)
        selected=pred[np.arange(n)[:,None],np.arange(self.n)[None,:],chosen] if n else np.zeros((0,self.n,4))
        error=selected[...,:2]-labels if n else np.zeros((0,self.n,2))
        reliability=np.asarray(self.reliability_rows)
        out['method']='b_service'
        out['service']=dict(channels=list(CHANNELS),matched_travel_times=self.match_count,active_unmatched_entries=len(self._entry),
            teleport_events_excluded=self.excluded_teleport_count,arrival_reliability_mean=float(reliability[:,0].mean()) if n else 0.,
            overdue_count_mean=float(reliability[:,1].mean()) if n else 0.,
            chosen_arrival50_MAE=float(np.abs(error[...,0]).mean()) if n else None,
            chosen_lane_discharge_MAE=float(np.abs(error[...,1]).mean()) if n else None,
            chosen_discharge_bias=float(error[...,1].mean()) if n else None,
            predicted_service_mean=float(selected[...,1].mean()) if n else 0.,realized_discharge_mean=float(labels[...,1].mean()) if n else 0.,
            future_labels_used_by_actor=False,scope='Current/adjacent full lanes and observed vehicle positions, no routes or future actions; equal destination prior; one-period proxy')
        selected_context=np.asarray(self.contexts)[:n][np.arange(n)[:,None],np.arange(self.n)[None,:],chosen] if n else np.zeros((0,self.n,12))
        masks=dict(queued=selected_context[...,0]>=.1,receiving_limited=selected_context[...,11]>0,
                   low_arrival_reliability=selected_context[...,7]<=.25,switched=selected_context[...,6]<.99)
        out['service']['groups']={name:dict(count=int(mask.sum()),
            discharge_MAE=float(np.abs(error[...,1][mask]).mean()) if mask.any() else None,
            discharge_bias=float(error[...,1][mask].mean()) if mask.any() else None,
            predicted_service=float(selected[...,1][mask].mean()) if mask.any() else None,
            realized_discharge=float(labels[...,1][mask].mean()) if mask.any() else None) for name,mask in masks.items()}
        return out

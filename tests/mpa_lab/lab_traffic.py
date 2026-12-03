"""Sparse actual approach-exit/queue/yellow ledgers; no control changes."""
import numpy as np
from engine_traffic import Traffic as NativeTraffic


class Traffic(NativeTraffic):
    PERIOD_COLUMNS=('arrivals','approach_exits_excluding_teleport','teleport_exits','queue_vehicle_seconds',
        'queued_green_no_exit_seconds','yellow_seconds','green_seconds','queued_green_seconds')
    def __init__(self,env,detail=False):
        super().__init__(env,detail)
        self.profile=bool(detail or getattr(env,'mpa_profile',False))
        self.periods=[];self.queue_before=[];self.queue_after=[];self.stock_before=[];self.stock_after=[]
        self.physical_seconds=[];self.initialized_meter=False
    def setup_meter(self):
        e=self.env;s=e.simulator
        self.incoming=[sorted(set(e.tls_dict[t].incoming_lane_list)) for t in e.tls_list]
        self.external_lanes=[l for l in s.lane.getIDList() if not l.startswith(':')]
        self.links=[s.trafficlight.getControlledLinks(t) for t in e.tls_list]
        self.old_sets=self.vehicle_sets();self.total=np.zeros((self.n,len(self.PERIOD_COLUMNS)),dtype=np.float64)
        self.last_queue=np.asarray([sum(s.lane.getLastStepHaltingNumber(l) for l in ls) for ls in self.incoming])
        self.initialized_meter=True
    def vehicle_sets(self):
        s=self.env.simulator
        return [set(v for l in ls for v in s.lane.getLastStepVehicleIDs(l)) for ls in self.incoming]
    def capture(self,phase):
        result=super().capture(phase)
        if self.profile:
            if not self.initialized_meter:self.setup_meter()
            self.period_start=self.total.copy()
            self.stock_before.append([len(v) for v in self.old_sets]);self.queue_before.append(self.last_queue.copy())
        return result
    def second(self):
        super().second()
        if not self.profile:return
        s=self.env.simulator;tele=set(s.simulation.getStartingTeleportIDList());current=self.vehicle_sets()
        q={l:s.lane.getLastStepHaltingNumber(l) for l in self.external_lanes}
        counts=[]
        for i,tls in enumerate(self.env.tls_list):
            before,after=self.old_sets[i],current[i];exits=before-after
            arrival=len(after-before);service=len(exits-tele);teleexit=len(exits&tele)
            queue=sum(q[l] for l in self.incoming[i]);signals=s.trafficlight.getRedYellowGreenState(tls)
            green=any(c in 'Gg' for c in signals);yellow=any(c in 'Yy' for c in signals)
            queued=any(signals[k] in 'Gg' and any(link and q.get(link[0],0)>0 for link in links)
                       for k,links in enumerate(self.links[i]))
            counts.append([arrival,service,teleexit,queue,int(queued and service==0),int(yellow),int(green),int(queued)])
        self.total+=np.asarray(counts);self.old_sets=current;self.last_queue=np.asarray([r[3] for r in counts])
        self.physical_seconds.append([self.env.sumo_step,sum(q.values()),sum(r[1] for r in counts),
            sum(r[2] for r in counts),sum(r[4] for r in counts),sum(r[5] for r in counts)])
    def after_action(self,action,result):
        super().after_action(action,result)
        if self.profile:
            period=self.total-self.period_start
            self.periods.append(period);self.queue_after.append(self.last_queue.copy())
            self.stock_after.append([len(v) for v in self.old_sets])
            error=np.asarray(self.stock_after[-1])-self.stock_before[-1]-period[:,0]+period[:,1]+period[:,2]
            if np.max(np.abs(error))!=0:raise ValueError('Physical approach-stock ledger failed')
    def summary(self):
        row=super().summary()
        if self.profile and self.periods:
            total=np.asarray(self.periods).sum((0,1))
            row.update({'physical_'+k:float(total[i]) for i,k in enumerate(self.PERIOD_COLUMNS)})
            row['physical_global_queue_vehicle_seconds']=float(np.asarray(self.physical_seconds)[:,1].sum())
        return row
    def arrays(self):
        data=super().arrays()
        if self.profile:
            data.update(physical_period=np.asarray(self.periods),physical_second=np.asarray(self.physical_seconds),
                physical_queue_before=np.asarray(self.queue_before),physical_queue_after=np.asarray(self.queue_after),
                physical_stock_before=np.asarray(self.stock_before),physical_stock_after=np.asarray(self.stock_after),
                physical_period_columns=np.asarray(self.PERIOD_COLUMNS))
        return data

"""Per-phase current receiving proxies and strictly past decision history."""
import numpy as np

BASE=8
DIM=40
LAGS=(1,2,4,8)


def phase_summary(movements,phase,lane,previous,held):
    rows=[];weights=[]
    for weight,(incoming,outgoing)in zip(phase,movements):
        if weight<=0:continue
        iq,_,_,_=lane[incoming];oq,free,tail,_=lane[outgoing]
        rows.append((iq,free,tail,oq,iq*free,iq*tail));weights.append(weight)
    if not rows:return np.zeros(BASE,dtype=np.float32)
    r=np.asarray(rows);w=np.asarray(weights)
    return np.array([np.average(r[:,0],weights=w),r[:,1].min(),r[:,2].max(),r[:,3].max(),
        np.average(r[:,4],weights=w),np.average(r[:,5],weights=w),float(previous),min(held/8.,1.)],dtype=np.float32)


class Features:
    def __init__(self,env):
        self.env=env;self.history=[];self.previous=None;self.held=np.zeros(len(env.tls_list))
        self.lanes=sorted({lane for light in env.tls_dict.values()for pair in light.traffic_movement_list for lane in pair})

    def capture(self,phase):
        sim=self.env.simulator;lanes={}
        for lane in self.lanes:
            ids=sim.lane.getLastStepVehicleIDs(lane);length=max(sim.lane.getLength(lane),1.)
            footprint=sum(sim.vehicle.getLength(v)+sim.vehicle.getMinGap(v)for v in ids)
            tail=any(sim.vehicle.getLanePosition(v)-sim.vehicle.getLength(v)<7.5 and sim.vehicle.getSpeed(v)<.1 for v in ids)
            queue=min(1.,sim.lane.getLastStepHaltingNumber(lane)*7.5/length)
            lanes[lane]=(queue,max(0.,1.-footprint/length),float(tail),length)
        current=np.zeros((*phase.shape[:2],BASE),dtype=np.float32)
        for i,tls in enumerate(self.env.tls_list):
            movements=self.env.tls_dict[tls].traffic_movement_list
            for a,vector in enumerate(phase[i]):
                is_previous=self.previous is not None and self.previous[i]==a
                current[i,a]=phase_summary(movements,vector[:len(movements)],lanes,is_previous,
                                            self.held[i]if is_previous else 0.)
        lagged=[current-self.history[-h]if len(self.history)>=h else np.zeros_like(current)for h in LAGS]
        result=np.concatenate([current,*lagged],axis=-1)
        if not np.isfinite(result).all():raise ValueError('Nonfinite receiving features')
        self.history.append(current);return result

    def action_completed(self,action):
        now=np.asarray([action[t]for t in self.env.tls_list])
        self.held=np.where(now==self.previous,self.held+1,1)if self.previous is not None else np.ones_like(now)
        self.previous=now

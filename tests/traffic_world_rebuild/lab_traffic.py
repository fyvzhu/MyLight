"""Actual joint-policy outcomes with an exact approach-vehicle stock ledger."""
import numpy as np
from engine_traffic import Traffic as NativeTraffic
from world_measurements import Measurements


class Meter(Measurements):
    def __init__(self,env):
        super().__init__(env);self.flow=np.zeros((len(self.ids),3),dtype=float)
    def second(self):
        before=self.previous;row=super().second();n=len(self.ids)
        for i,(a,b) in enumerate(zip(before,self.previous)):
            entered=len(b-a);left=len(a-b);service=row[6+n+i];teleport=left-service
            if teleport<0:raise ValueError('Discharge ledger mismatch')
            self.flow[i]+=[entered,service,teleport]
        return row


class Traffic(NativeTraffic):
    def __init__(self,env,detail=False):
        super().__init__(env,detail);self.meter=None;self.stocks=[];self.flows=[]
        # NativeTraffic also uses a list named flows for lagged edge arrivals.
        self.world_flows=[]
    def capture(self,phase):
        result=super().capture(phase)
        if self.meter is None:self.meter=Meter(self.env)
        self.stocks.append([len(s) for s in self.meter.previous]);self.period_start=self.meter.flow.copy()
        return result
    def second(self):
        super().second();self.meter.second()
    def after_action(self,action,result):
        super().after_action(action,result)
        self.world_flows.append(self.meter.flow-self.period_start)
    def world_arrays(self):
        state=np.asarray(self.states);stock=np.asarray(self.stocks)/self.capacity
        flow=np.asarray(self.world_flows)/self.capacity[None,:,None]
        reward=np.asarray(self.rewards)[:-1]/100.
        yellow=np.zeros_like(reward)
        actions=np.asarray(self.actions)
        yellow[1:]=(actions[1:-1]!=actions[:-2])*(self.env.sumo_steps_yellow_phase/self.env.sumo_steps_green_phase)
        target=np.stack([reward,stock[1:],flow[:-1,:,0],flow[:-1,:,1],flow[:-1,:,2],
                         state[1:,:,0],state[1:,:,1],state[1:,:,5],state[1:,:,7],yellow],-1)
        error=target[...,1]-stock[:-1]-target[...,2]+target[...,3]+target[...,4]
        if np.max(np.abs(error))>1e-6:raise ValueError('Approach stock conservation failed')
        return dict(world_phi=target.astype(np.float32),world_stock=stock[:-1].astype(np.float32),
                    world_features=np.asarray(self.rows[:-1])[:,1].astype(np.float32),
                    world_next_features=np.asarray(self.rows[1:])[:,1].astype(np.float32))

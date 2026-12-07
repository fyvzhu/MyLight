"""Extend the existing SUMO adapter with native geometry and causal diagnostics."""
from collections import defaultdict
import numpy as np
from common import shared_module

_base=shared_module('_llm_sumo','traffic_env.py')


def neighbor_encoding(ids,tls_dict,phase,move_valid):
    n,m=move_valid.shape;a=phase.shape[1]
    owner=np.full((n,m),-2,np.int64);activation=np.zeros((n,m,a),np.float32)
    lanes={}
    for j,tls in enumerate(ids):
        groups=defaultdict(list)
        for k,(lane,_) in enumerate(tls_dict[tls].traffic_movement_list):groups[lane].append(k)
        for lane,indices in groups.items():lanes[lane]=(j,phase[j][:,indices].mean(-1))
    for i,tls in enumerate(ids):
        for k,(_,lane) in enumerate(tls_dict[tls].traffic_movement_list):
            if lane in lanes:owner[i,k],activation[i,k]=lanes[lane]
            else:owner[i,k]=-1;activation[i,k]=1.
    return owner,activation


class TrafficEnv(_base.TrafficEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.int_attr=np.asarray(list(self.env.get_int_attr_vec_dict().values()),np.float32)
        self.neighbor_owner,self.neighbor_activation=neighbor_encoding(self.ids,self.env.tls_dict,self.phase,self.move_valid)

    @property
    def spec(self):
        result=super().spec;result['int_attr_dim']=self.int_attr.shape[-1]
        result['tls_ids']=list(self.ids)
        result['movement_lane_ids']=[list(self.env.tls_dict[tls].traffic_movement_list)+
            [['','']]*(self.phase.shape[-1]-len(self.env.tls_dict[tls].traffic_movement_list)) for tls in self.ids]
        return result

    def frame(self):
        frame=super().frame()
        frame.update(int_attr=self.int_attr,neighbor_owner=self.neighbor_owner,
                     neighbor_activation=self.neighbor_activation)
        l=self.ledger
        frame['traffic_global']=np.asarray([l.get(k,0) for k in
            ('departed','completed','pending','teleports','unfinished_vehicle_seconds','pending_vehicle_seconds')],np.float32)
        return frame

    def finish(self):
        result=super().finish()
        result['diagnostic_semantics']='Queue/blocked-service are detector proxies, not verified physical spillback.'
        return result

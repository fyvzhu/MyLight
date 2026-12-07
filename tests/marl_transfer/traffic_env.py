"""SUMO adapter reusing frozen production environment/metrics, with no source patch.

Libsumo remains process-local. ACAC is the only adapter with altered signal timing.
All measured future traffic outcomes stay in logs/rewards, not policy observations.
"""
from collections import OrderedDict
from pathlib import Path
from types import MethodType,SimpleNamespace
import json
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np


def native_imports():
    native=os.environ.get('MARL_NATIVE_ROOT')
    if native and native not in sys.path:sys.path.insert(0,native)
    from env.matsc import MATSC_Env
    from run_paths import RunPaths
    return MATSC_Env,RunPaths


def option_update(previous,chosen,remaining,durations,decision,yellow=5):
    """Pure option-clock transition; duration is effective green, not yellow."""
    chosen=np.asarray(chosen,dtype=np.int64);decision=np.asarray(decision,bool)
    changed=decision & (previous>=0) & (chosen//3!=previous//3)
    left=np.asarray(remaining,float).copy()
    left[decision]=np.asarray(durations)[chosen[decision]%3]+yellow*changed[decision]
    held=np.where(decision,chosen,previous)
    if (held<0).any():raise ValueError('First action must initialize every agent')
    return held,left,changed


class TrafficEnv:
    def __init__(self,root,network,worker,method,horizon,evaluate=False):
        MATSC_Env,RunPaths=native_imports()
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.run=RunPaths(self.root,'evaluate' if evaluate else 'train',method)
        self.run.data.mkdir(parents=True,exist_ok=True)
        self.env=MATSC_Env(worker,self.run,test=evaluate,network=network)
        self.env.max_sumo_step=horizon;self.env.max_test_step=horizon
        self.method=method;self.horizon=horizon;self.evaluate=evaluate;self.worker=worker
        self.ids=self.env.tls_list;self.n=len(self.ids);self.durations=np.array([10,15,20])
        phases,masks=self.env.get_phase_vec_mask_dict()
        self.phase=np.array(list(phases.values()),np.float32)
        self.valid=~np.array(list(masks.values()),bool)
        self.move_valid=np.zeros((self.n,self.env.tls_max_movement_dim),bool)
        self.adj=np.zeros((self.n,self.n),np.float32)
        for i,tls in enumerate(self.ids):
            self.move_valid[i,:len(self.env.tls_dict[tls].traffic_movement_list)]=True
            outs=set(self.env.tls_dict[tls].outgoing_lane_list)
            for j,other in enumerate(self.ids):
                if i!=j and outs.intersection(self.env.tls_dict[other].incoming_lane_list):self.adj[i,j]=1.
        self.ledger={};self.last_summary=None

    @property
    def spec(self):
        return dict(n_agents=self.n,n_movements=self.phase.shape[-1],
                    n_actions=self.phase.shape[1]*(3 if self.method=='acac' else 1),feature_dim=8,hidden_dim=64)

    def reset(self,seed=None,traffic_rng=None,round_number=0):
        e=self.env
        self.ledger=dict(departed=0,completed=0,pending=0,teleports=0,
                         unfinished_vehicle_seconds=0.,pending_vehicle_seconds=0.,queue_samples=[],
                         node_queues=[],switches=0,decisions=0,empty_service=0,blocked_service=0,
                         option_histogram=[0,0,0])
        self.time=0;self.remaining=np.zeros(self.n);self.held=np.full(self.n,-1,np.int64)
        self.green_elapsed=np.zeros(self.n);self.yellow_left=np.zeros(self.n)
        self.previous_physical=np.full(self.n,-1,np.int64);self.step_rows=[]
        e.traffic_data=[];e.trip_data=[]
        if seed is not None:
            obs=e.reset_test(round_number,int(seed)) if self.evaluate else self._reset_explicit(seed)
        else:
            if traffic_rng is not None:np.random.set_state(traffic_rng)
            obs=e.reset();traffic_rng=np.random.get_state()
        self.seed=int(e.seed if seed is None else seed)
        original=e.step_a_sumo_step
        def observed_step():
            original();s=e.simulator;l=self.ledger
            l['departed']+=int(s.simulation.getDepartedNumber());l['completed']+=int(s.simulation.getArrivedNumber())
            l['pending']=len(s.simulation.getPendingVehicles())
            l['teleports']+=int(s.simulation.getStartingTeleportNumber())
            l['unfinished_vehicle_seconds']+=l['departed']-l['completed']+l['pending']
            l['pending_vehicle_seconds']+=l['pending']
        # Reinstall on reset without wrapping the previous episode's observer.
        if hasattr(e,'_transfer_original_step'):original=e._transfer_original_step
        else:e._transfer_original_step=original
        e.step_a_sumo_step=observed_step
        self.obs=np.array(list(obs.values()),np.float32)
        return self.frame(),traffic_rng

    def _reset_explicit(self,seed):
        e=self.env;e.seed=int(seed);e.set_world(int(seed),write_unfinished=True)
        for tls in self.ids:e.tls_dict[tls].set_green_phase(0,e.sumo_steps_green_phase)
        e.reset_vars();return e.observe()

    def frame(self):
        context=np.zeros((self.n,4),np.float32);context[:,3]=1.
        phase=self.phase;valid=self.valid
        if self.method=='acac':
            context[:,0]=self.green_elapsed/60.;context[:,1]=self.remaining/60.
            context[:,2]=self.time/3600.;context[:,3]=(self.remaining<=0)
            phase=np.repeat(phase,3,axis=1);valid=np.repeat(valid,3,axis=1)
        return dict(obs=self.obs.copy(),phase=phase,valid=valid,
                    move_valid=self.move_valid,adj=self.adj,context=context)

    def step(self,actions):
        e=self.env;actions=np.asarray(actions,np.int64)
        if actions.shape!=(self.n,):raise ValueError('One action per junction required')
        valid=np.repeat(self.valid,3,axis=1) if self.method=='acac' else self.valid
        if ((actions<0)|(actions>=valid.shape[1])).any():raise ValueError('Traffic action outside legal phase range')
        if not valid[np.arange(self.n),actions].all():raise ValueError('Illegal traffic phase selected')
        if self.method=='acac':return self._step_options(actions)
        previous=self.previous_physical.copy()
        action_dict=OrderedDict(zip(self.ids,actions.tolist()))
        obs,reward,done,info=e.step(action_dict)
        self.obs=np.array(list(obs.values()),np.float32);self.time+=15
        self.previous_physical=actions.copy()
        self.ledger['switches']+=int(((previous>=0)&(previous!=actions)).sum())
        self.ledger['decisions']+=self.n
        self._record(actions)
        return self.frame(),np.array(list(reward.values()),np.float32),done,15.,np.ones(self.n,bool)

    def _step_options(self,actions):
        e=self.env;decision=self.remaining<=0
        if ((~decision)&(actions!=self.held)).any():raise ValueError('A held macro action was changed before completion')
        held,left,changed=option_update(self.held,actions,self.remaining,self.durations,decision,e.sumo_steps_yellow_phase)
        for i,tls in enumerate(self.ids):
            if not decision[i]:continue
            if changed[i]:
                e.tls_dict[tls].set_yellow_phase(int(self.held[i]//3),e.sumo_steps_yellow_phase)
                self.yellow_left[i]=e.sumo_steps_yellow_phase;self.green_elapsed[i]=0
            else:
                e.tls_dict[tls].set_green_phase(int(held[i]//3),int(left[i]))
                if self.held[i]<0:self.green_elapsed[i]=0
            self.ledger['option_histogram'][held[i]%3]+=1
        self.held=held;self.remaining=left
        reward=np.zeros(self.n,np.float32)
        for _ in range(5):
            for i,tls in enumerate(self.ids):
                if self.yellow_left[i]==0:
                    e.tls_dict[tls].set_green_phase(int(held[i]//3),max(1,int(self.remaining[i])))
            e.step_a_sumo_step()
            reward+=np.array(list(e.calculate_reward().values()),np.float32)/15.
            self.green_elapsed+=self.yellow_left==0
            self.yellow_left=np.maximum(self.yellow_left-1,0);self.remaining=np.maximum(self.remaining-1,0)
        self.time+=5;e.rl_step+=1
        # The native observer only accepts green programs. At the exact yellow
        # endpoint install the known next green without advancing simulation.
        for i,tls in enumerate(self.ids):
            if self.yellow_left[i]==0:
                e.tls_dict[tls].set_green_phase(int(held[i]//3),max(1,int(self.remaining[i])))
        self.obs=np.array(list(e.observe().values()),np.float32)
        self.ledger['switches']+=int(changed.sum());self.ledger['decisions']+=int(decision.sum())
        self.previous_physical=held//3;self._record(held//3)
        # Native metric queue sampling remains on its original 15-second clock.
        done=e.check_terminal()
        return self.frame(),reward,done,5.,decision.copy()

    def _record(self,physical):
        # All diagnostics derived from already observed causal detector channels.
        obs=self.obs;mask=self.move_valid
        queue=(obs[...,1]*mask).sum(-1)
        # ma2c channels: 1 incoming stopped, 2 outgoing stopped, 6 outgoing occupancy.
        self.ledger['node_queues'].append(queue.tolist());self.ledger['queue_samples'].append(float(queue.mean()))
        served=self.phase[np.arange(self.n),physical]*mask
        empty=((obs[...,1]*served).sum(-1)<=1e-8)
        blocked=((obs[...,6]*served).sum(-1)/served.sum(-1).clip(1e-6)>0.8)
        self.ledger['empty_service']+=int(empty.sum());self.ledger['blocked_service']+=int(blocked.sum())
        self.step_rows.append([self.time,self.ledger['departed'],self.ledger['completed'],self.ledger['pending'],
                               self.ledger['teleports'],float(queue.mean()),int(empty.sum()),int(blocked.sum())])

    def finish(self):
        e=self.env
        if e.simulator.isLoaded():e.simulator.close()
        l=self.ledger
        summary={k:v for k,v in l.items() if k not in ('queue_samples','node_queues')}
        summary.update(seed=self.seed,simulation_seconds=self.time,
                       inserted_unfinished=l['departed']-l['completed'],
                       outstanding=l['departed']-l['completed']+l['pending'],
                       queue_observation_mean=float(np.mean(l['queue_samples'])) if l['queue_samples'] else 0.,
                       switch_rate=l['switches']/max(l['decisions'],1))
        try:
            trips=ET.parse(e.trip_file_path).getroot()
            done=[t for t in trips if float(t.attrib.get('arrival',-1))>=0]
            summary.update(ATT=float(np.mean([float(t.attrib['duration']) for t in done])) if done else None,
                           AWT=float(np.mean([float(t.attrib['waitingTime']) for t in done])) if done else None)
        except (FileNotFoundError,ET.ParseError):summary.update(ATT=None,AWT=None)
        self.last_summary=summary;return summary

    def close(self):
        if self.env.simulator.isLoaded():self.env.simulator.close()

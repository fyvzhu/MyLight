"""Child process only: passive lane diagnostics with independent Critic RNG."""
import argparse
import fcntl
import os
from pathlib import Path
import random
import sys
import time

from common import FORMAL, digest, low_priority, read, sha, write


def rng_state(torch):
    import numpy as np
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state()if torch.cuda.is_initialized()else None)


def restore_rng(torch,state):
    import numpy as np
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['cpu'])
    if state['cuda']is not None:torch.cuda.set_rng_state(state['cuda'])


class Trace:
    def __init__(self,evaluator,cut,critic_seed=190001,measure=True):
        self.ev=evaluator;self.env=evaluator.env;self.net=evaluator.local_network
        self.cut=cut;self.seed=critic_seed;self.measure=measure
        self.actions=[];self.rewards=[];self.policies=[];self.quantiles=[]
        self.full_queue=[];self.downstream=[];self.unfinished=[];self.cost=[];self.seconds=[]
        self.blocked=[];self.junction_physical=[];self.actor_embeddings=[]
        self.departed=self.arrived=self.pending=self.teleports=0
        self.critic_hidden=None;self.cut_rng=None;self.inputs=None
        self.old_step=self.env.step;self.old_second=self.env.step_a_sumo_step
        self.lanes=None;self.connections=None

    def actor(self,module,inputs,output):
        self.inputs=inputs[:4]
        self.policies.append(output[0].detach().cpu().numpy().reshape(len(self.env.tls_list),-1).copy())

    def lane_state(self):
        import numpy as np
        sim=self.env.simulator
        if self.lanes is None:
            self.connections={tls:sim.trafficlight.getControlledLinks(tls)for tls in self.env.tls_list}
            self.lanes=sorted({lane for light in self.env.tls_dict.values()
                               for lane in light.incoming_lane_list+light.outgoing_lane_list})
        info={}
        for lane in self.lanes:
            ids=sim.lane.getLastStepVehicleIDs(lane)
            # Summed footprints are only a coarse storage proxy, not geometrically usable receiving space.
            occupied=sum(sim.vehicle.getLength(v)+sim.vehicle.getMinGap(v)for v in ids)
            entry=any(sim.vehicle.getLanePosition(v)-sim.vehicle.getLength(v)<7.5
                      and sim.vehicle.getSpeed(v)<.1 for v in ids)
            length=sim.lane.getLength(lane)
            info[lane]=(sim.lane.getLastStepHaltingNumber(lane),sim.lane.getLastStepOccupancy(lane),
                        max(0.,1-occupied/max(length,1.)),float(entry))
        return info

    def junctions(self,info):
        import numpy as np
        queue=[];occ=[];physical=[];blocked=[]
        sim=self.env.simulator
        for tls in self.env.tls_list:
            light=self.env.tls_dict[tls]
            incoming=sorted(set(light.incoming_lane_list));outgoing=sorted(set(light.outgoing_lane_list))
            q=sum(info[l][0]for l in incoming);o=float(np.mean([info[l][1]for l in outgoing]))
            signals=sim.trafficlight.getRedYellowGreenState(tls)
            # A second of exposure if any green movement has queued demand and a stopped tail at its exit entrance.
            active=any(signals[k]in'Gg'and any(link and link[0]in info and link[1]in info
                    and info[link[0]][0]>0 and info[link[1]][3]>0 for link in links)
                    for k,links in enumerate(self.connections[tls]))
            physical.append([q,o/100,min(info[l][2]for l in outgoing),max(info[l][3]for l in outgoing),float(active)])
            queue.append(q);occ.append(o);blocked.append(float(active))
        return queue,occ,physical,blocked

    def second(self):
        result=self.old_second()
        s=self.env.simulator
        self.departed+=int(s.simulation.getDepartedNumber());self.arrived+=int(s.simulation.getArrivedNumber())
        self.pending=len(s.simulation.getPendingVehicles());self.teleports+=int(s.simulation.getStartingTeleportNumber())
        b=self.departed-self.arrived+self.pending
        self.interval_cost+=b
        self.seconds.append([self.env.sumo_step,self.departed,self.arrived,self.pending,b,self.teleports])
        _,_,_,blocked=self.junctions(self.lane_state())
        self.blocked.append(blocked)
        return result

    def step(self,action):
        import numpy as np
        import torch
        env=self.env
        self.actions.append([int(action[t])for t in env.tls_list])
        if self.measure:
            q,o,p,_=self.junctions(self.lane_state())
            self.full_queue.append(q);self.downstream.append(o);self.junction_physical.append(p)
            self.unfinished.append(self.departed-self.arrived+self.pending)
            if env.sumo_step<self.cut:
                device=next(self.net.parameters()).device
                neighbors=torch.as_tensor(list(env.get_neighbor_actions(action).values()),dtype=torch.float32,device=device)
                devices=[device.index or 0]if device.type=='cuda'else []
                # Protect BOTH the CPU and the actual policy CUDA stream around passive Critic sampling.
                with torch.no_grad(),torch.random.fork_rng(devices=devices):
                    torch.manual_seed(self.seed+len(self.actions))
                    pred,self.critic_hidden,*_=self.net.forward_v(*self.inputs,self.critic_hidden,neighbors,1)
                self.quantiles.append(pred[0].detach().cpu().numpy().copy())
        self.interval_cost=0
        result=self.old_step(action)
        self.rewards.append([float(result[1][t])for t in env.tls_list])
        if self.measure:self.cost.append(self.interval_cost)
        if env.sumo_step==self.cut:self.cut_rng=rng_state(torch)
        if env.sumo_step%300==0 or result[2]:print(f'[Replay] t={env.sumo_step}/{env.max_test_step}',flush=True)
        return result

    def __enter__(self):
        self.hook=self.net.register_forward_hook(self.actor)
        self.env.step=self.step
        if self.measure:self.env.step_a_sumo_step=self.second
        return self

    def __exit__(self,*exc):
        self.hook.remove();self.env.step=self.old_step;self.env.step_a_sumo_step=self.old_second

    def arrays(self):
        import numpy as np
        arrays=dict(actions=np.asarray(self.actions),rewards=np.asarray(self.rewards),policies=np.asarray(self.policies))
        if self.measure:
            arrays.update(quantiles=np.asarray(self.quantiles),full_queue=np.asarray(self.full_queue),
                downstream_occupancy=np.asarray(self.downstream),unfinished_start=np.asarray(self.unfinished),
                demand_cost=np.asarray(self.cost),second_counters=np.asarray(self.seconds),
                blocked_green_proxy=np.asarray(self.blocked,dtype=np.float32),
                junction_physical=np.asarray(self.junction_physical,dtype=np.float32))
        return arrays


def collect_one(evaluator,seed,cut,continuation,measure=True,index=0):
    from evaluation_metrics import summarize_episode
    env=evaluator.env
    env.traffic_data.clear();env.trip_data.clear();evaluator.metrics.episodes.clear()
    env.max_test_step=cut+continuation
    with Trace(evaluator,cut,measure=measure)as trace:evaluator.evaluate(index,seed)
    prefix=summarize_episode([x for x in env.traffic_data if float(x['time_sec'])<=cut],
            [x for x in env.trip_data if 0<=float(x['arrival_sec'])<cut],index,seed)
    if trace.cut_rng is None:raise RuntimeError('Policy RNG not captured at ranking cutoff')
    return trace,prefix


def execute(study,method):
    import numpy as np
    low_priority();p=read(study/'protocol.json');opt=p['options'];source=study/'source'
    sys.path.insert(0,str(source))
    import torch
    import ray
    from evaluation import seed_policy
    from evaluator_rl import Evaluator
    from model_io import checkpoint_schema,evaluation_model,atomic_save
    from run_paths import RunPaths
    from utils import set_env
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if opt['device']=='cpu'and torch.cuda.is_available():raise RuntimeError('CPU worker must have CUDA hidden')
    if opt['device']=='cuda'and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; CPU cannot reproduce original GPU RNG')
    if ray.is_initialized():raise RuntimeError('Diagnostic must not connect to Ray')
    # Same placement as original evaluator main: BEFORE environment and model construction.
    seed_policy(21)
    checkpoint=study/'inputs'/f'{method}.pkl'
    run=RunPaths((study/'workspace'/method).resolve(),'evaluate','Unicorn')
    run.data.mkdir(parents=True,exist_ok=True);run.simulation.mkdir(exist_ok=True)
    env=set_env(0,run,test=True,network='grid_network_5_5',schema=checkpoint_schema(checkpoint,'Unicorn'))
    evaluator=Evaluator(env,evaluation_model(env,'Unicorn',checkpoint),run)
    evaluator.load_model(checkpoint,validation=True)
    initial={k:v.detach().cpu().clone()for k,v in evaluator.local_network.state_dict().items()}
    formal={x['seed']:x for x in read(study/'inputs'/f'{method}_formal_metrics.json')['episodes']}
    try:
        for index,seed in enumerate(opt['seeds']):
            stem=study/'trials'/f'{method}_{seed}';path=stem.with_suffix('.json');archive=stem.with_suffix('.npz')
            rng_path=stem.with_suffix('.rng.pkl')
            if path.exists():
                d=read(path)
                if d['identity']!=digest(p)or sha(archive)!=d['arrays_sha256']or sha(rng_path)!=d['rng_sha256']:
                    raise ValueError('Invalid cached episode/RNG state')
                restore_rng(torch,torch.load(rng_path,map_location='cpu',weights_only=False))
                print('[Cached]',method,seed,flush=True);continue
            began=time.monotonic();before=rng_state(torch)
            trace,metrics=collect_one(evaluator,seed,opt['seconds'],opt['continuation'],index=index)
            arrays=trace.arrays()
            if opt['passive_check']:
                restore_rng(torch,before)
                passive,pm=collect_one(evaluator,seed,opt['seconds'],opt['continuation'],False,index=index)
                for key in ('actions','rewards','policies'):
                    np.testing.assert_array_equal(arrays[key],passive.arrays()[key])
                if metrics!=pm:raise AssertionError('Passive probes changed closed-loop metrics')
                restore_rng(torch,before)
                short,sm=collect_one(evaluator,seed,opt['seconds'],0,False,index=index)
                n=opt['seconds']//15
                for key in ('actions','rewards','policies'):
                    np.testing.assert_array_equal(arrays[key][:n],short.arrays()[key])
                if metrics!=sm or not torch.equal(trace.cut_rng['cpu'],short.cut_rng['cpu']):
                    raise AssertionError('Continuation changed ranking prefix or next episode RNG')
                if trace.cut_rng['cuda']is not None:
                    if not torch.equal(trace.cut_rng['cuda'],short.cut_rng['cuda']):
                        raise AssertionError('Continuation changed next episode CUDA RNG')
            restore_rng(torch,trace.cut_rng)
            differences={k:None if metrics[k]is None else float(metrics[k]-formal[seed][k])
                         for k in ('ATT','AWT','AQL','Queue Length','completed_vehicles')}
            matched=not opt['smoke']and all(v is not None and abs(v)<=1e-8 for v in differences.values())
            if opt['require_original_match']and not matched:
                write(study/f'{method}_replay_mismatch.json',dict(seed=seed,differences=differences,
                    note='Stopped before causal attribution. Do not silently treat a different trajectory as original.'))
                raise ValueError('Original metrics mismatch; inspect replay_mismatch.json before proceeding')
            if not all(torch.equal(v.detach().cpu(),initial[k])for k,v in evaluator.local_network.state_dict().items()):
                raise AssertionError('Frozen evaluation modified model tensors')
            archive.parent.mkdir(exist_ok=True)
            temp=archive.with_name(archive.name+'.tmp')
            with temp.open('wb')as f:
                np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
            os.replace(temp,archive);atomic_save(trace.cut_rng,rng_path)
            counters=arrays['second_counters'][opt['seconds']-1]
            write(path,dict(status='passed',identity=digest(p),method=method,case={'traffic_seed':seed},
                checkpoint_sha256=sha(checkpoint),arrays_sha256=sha(archive),rng_sha256=sha(rng_path),
                metrics=metrics,original_metric_differences=differences,original_metrics_match=matched,
                protocol='ordered_gpu_replay'if opt['device']=='cuda'else'ordered_cpu_new_diagnostic',
                optimizer_updates=0,ray_initialized=ray.is_initialized(),cuda_initialized=torch.cuda.is_initialized(),
                passive_check=bool(opt['passive_check']),model_tensors_unchanged=True,
                counters_at_cut=dict(zip(('time','departed','arrived','pending','outstanding','teleports'),map(int,counters))),
                all_unfinished_vehicle_seconds=int(arrays['second_counters'][:opt['seconds'],4].sum()),
                pending_vehicle_seconds=int(arrays['second_counters'][:opt['seconds'],3].sum()),
                wall_seconds=time.monotonic()-began))
            print('[Saved]',method,seed,f'{time.monotonic()-began:.1f}s',flush=True)
            shutil=__import__('shutil');shutil.rmtree(run.simulation);run.simulation.mkdir()
    finally:
        if env.simulator.isLoaded():env.simulator.close()
    if opt['device']=='cpu'and torch.cuda.is_initialized():raise AssertionError('CPU run initialized CUDA')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',required=True,type=Path)
    p.add_argument('--method',required=True,choices=['baseline','disppo']);a=p.parse_args()
    with (a.study/(a.method+'_worker.lock')).open('w')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(a.study,a.method)

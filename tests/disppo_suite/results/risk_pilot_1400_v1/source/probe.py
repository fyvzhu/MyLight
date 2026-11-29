"""Passive, resumable CPU evaluation with temporal/spatial and Critic probes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from suite_common import read, write, sha


class Trace:
    def __init__(self, env, network):
        self.env=env; self.network=network; self.states=[]; self.policies=[]
        self.actions=[]; self.rewards=[]; self.neighbors=[]; self.segments={}; self.lanes={}; self.phases={}
        self.counters={'departed':0,'arrived':0,'teleports_started':0,'running_at_end':0,'pending_at_end':None}
        self.before=None

    def forward(self, module, inputs, output):
        self.states.append([x.detach().cpu().clone() for x in inputs[:4]])
        self.policies.append(output[0].detach().cpu().reshape(len(self.env.tls_list),-1))

    def install(self):
        import numpy as np
        import torch
        env=self.env; self.hook=self.network.register_forward_hook(self.forward)
        self.original_step=env.step; self.original_second=env.step_a_sumo_step
        def second():
            result=self.original_second(); sim=env.simulator
            self.counters['departed']+=sim.simulation.getDepartedNumber()
            self.counters['arrived']+=sim.simulation.getArrivedNumber()
            self.counters['teleports_started']+=sim.simulation.getStartingTeleportNumber()
            self.counters['running_at_end']=sim.vehicle.getIDCount()
            if hasattr(sim.simulation,'getPendingVehicles'):
                self.counters['pending_at_end']=len(sim.simulation.getPendingVehicles())
            row=env.traffic_data[-1]; window=(int(env.sumo_step)-1)//300
            segment=self.segments.setdefault(window,{'samples':0,'queue_sum':0.,'speed_sum':0.,'arrived':0,'running_sum':0.})
            segment['samples']+=1; segment['queue_sum']+=float(row['avg_queue'])
            segment['speed_sum']+=float(row['avg_speed_mps']); segment['arrived']+=int(row['number_arrived_car'])
            segment['running_sum']+=int(row['number_total_car'])
            return result
        def step(action):
            self.actions.append([int(action[t]) for t in env.tls_list])
            neighbors=env.get_neighbor_actions(action)
            self.neighbors.append(torch.as_tensor(list(neighbors.values()),dtype=torch.float32))
            for tls in env.tls_list:
                row=self.phases.setdefault(tls,{'decisions':0,'switches':0,'selected_counts':[0]*len(env.tls_dict[tls].action_space),
                                              'probability_sum':[0.]*len(env.tls_dict[tls].action_space)})
                i=env.tls_list.index(tls); row['decisions']+=1
                previous=env.pre_actions_dict[tls]
                row['switches']+=int(previous is not None and int(previous)!=int(action[tls]))
                row['selected_counts'][int(action[tls])]+=1
                for j in range(len(row['probability_sum'])):
                    row['probability_sum'][j]+=float(self.policies[-1][i,j])
            result=self.original_step(action)
            self.rewards.append([float(result[1][tls]) for tls in env.tls_list])
            # The simulator closes at the terminal boundary; sample spatial data before that in second().
            return result
        def spatial_second():
            result=second()
            if env.sumo_step % env.sumo_steps_green_phase: return result
            for tls in env.tls_list:
                light=env.tls_dict[tls]; state=env.simulator.trafficlight.getRedYellowGreenState(tls)
                matrix=light.phase_lane_state.get(state)
                for i,lane in enumerate(light.incoming_lane_list):
                    queue=int(env.simulator.lane.getLastStepHaltingNumber(lane))
                    ids=env.simulator.lane.getLastStepVehicleIDs(lane)
                    wait=max((env.simulator.vehicle.getWaitingTime(v) for v in ids),default=0.)
                    green=bool(matrix is not None and np.asarray(matrix)[i].sum()>0)
                    row=self.lanes.setdefault(lane,{'tls':tls,'samples':0,'queue_sum':0.,'queue_max':0,
                        'max_vehicle_continuous_wait':0.,'queued_without_sampled_green_seconds':0.,
                        'max_queued_without_sampled_green_seconds':0.})
                    row['samples']+=1; row['queue_sum']+=queue; row['queue_max']=max(row['queue_max'],queue)
                    row['max_vehicle_continuous_wait']=max(row['max_vehicle_continuous_wait'],float(wait))
                    row['queued_without_sampled_green_seconds']=(row['queued_without_sampled_green_seconds']+env.sumo_steps_green_phase
                                                                  if queue>0 and not green else 0.)
                    row['max_queued_without_sampled_green_seconds']=max(row['max_queued_without_sampled_green_seconds'],row['queued_without_sampled_green_seconds'])
            return result
        env.step=step; env.step_a_sumo_step=spatial_second

    def finish(self):
        self.hook.remove(); self.env.step=self.original_step; self.env.step_a_sumo_step=self.original_second
        statistic=Path(self.env.statistic_output_file_path)
        if statistic.exists():
            vehicles=ET.parse(statistic).getroot().find('vehicles')
            if vehicles is not None:
                self.counters['sumo_vehicle_statistics']=dict(vehicles.attrib)
                if 'waiting' in vehicles.attrib: self.counters['pending_at_end']=int(vehicles.attrib['waiting'])
        if self.counters['pending_at_end'] is None:
            raise RuntimeError('Neither SUMO pending-vehicle API nor statistic waiting count is available')
        segments=[]
        for index,row in sorted(self.segments.items()):
            segments.append({'start_second':index*300,'end_second':min((index+1)*300,self.env.sumo_step),
                'queue_mean':row['queue_sum']/row['samples'],'speed_mean':row['speed_sum']/row['samples'],
                'arrived':row['arrived'],'running_mean':row['running_sum']/row['samples']})
        for row in self.lanes.values(): row['queue_mean']=row['queue_sum']/row['samples']
        for row in self.phases.values():
            row['mean_action_probabilities']=[p/row['decisions'] for p in row['probability_sum']]
            row['action_selection_fractions']=[p/row['decisions'] for p in row['selected_counts']]
        return {'segments':segments,'lanes':self.lanes,'phases':self.phases,'counters':self.counters,
                'spatial_note':'Full incoming-lane queues, not detector-limited AQL. Sampled green/service gaps are proxies, not proof of movement starvation.'}


def critic_probe(network, trace, method, experiment):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from runner_unicorn import Runner
    from parameters import NETWORK_PARAMS as P
    from _suite_diagnostics import gradient_probe,finite_returns,prediction_metrics
    from evaluation import seed_policy
    t=len(trace.states); env=trace.env
    cls=Runner.__ray_metadata__.modified_class.__ray_actor_class__
    runner=object.__new__(cls); runner.local_network=network; runner.env=env; runner.device='cpu'
    runner.sampled_policies=None; runner.return_buffers=[[] for _ in range(10)]
    runner.experience_buffers=[[s[0] for s in trace.states],list(torch.as_tensor(trace.actions)),trace.rewards,
        [torch.zeros(len(env.tls_list)) for _ in range(t)], [s[3] for s in trace.states],
        [s[1] for s in trace.states],[s[2] for s in trace.states],trace.neighbors]
    captured=[]
    hook=network.critic_network.register_forward_hook(lambda m,x,y:captured.append(y[0].detach()))
    seed_policy(190001)
    try: cls.calculate_advantage_values(runner)
    finally: hook.remove()
    assert len(captured)==1
    old=captured[0]
    rewards=torch.as_tensor(trace.rewards,dtype=torch.float32)
    horizons=[80,120,160] if t>=160 else sorted(set([max(1,t//8),max(1,t//4),max(1,t//2)]))
    anchors=torch.arange(0,min(t-max(horizons)+1,t-1),5)
    states=[torch.stack([s[i] for s in trace.states]) for i in range(4)]
    draws=[]
    with torch.no_grad():
        for i in range(3):
            seed_policy(190100+i)
            q=network.forward_v(states[0],states[1],states[2],states[3],None,torch.stack(trace.neighbors),1)[0]
            draws.append(q.mean(-1))
    prediction=torch.stack(draws).mean(0)[anchors]
    metrics={str(h):prediction_metrics(prediction,finite_returns(rewards,h)[anchors]) for h in horizons}
    seed_policy(190200)
    # The previously verified loss helper reads the actual coefficient and kappa.
    probe=gradient_probe(network,runner.return_buffers,'disppo' if network.ppo_variant=='disppo' else method,experiment,old)
    result={'return_metrics':metrics,'horizons':horizons,'gamma':P.GAMMA,'anchor_count':len(anchors),
            'latent_prediction_std':float(torch.stack(draws)[:,anchors].std(0,unbiased=False).mean()),
            'gradient_probe':probe,'target_note':'Own-policy sampled finite-horizon return, no Critic bootstrap; not exact conditional V truth.'}
    if network.ppo_variant=='disppo':
        error=runner.return_buffers[9].unsqueeze(-2)-old[:-1].unsqueeze(-1)
        result['pairwise_absolute_residual_median']=float(error.abs().median())
        result['sampled_TD_residual_abs_mean']=float((rewards[:-1]+P.GAMMA*old[1:].mean(-1)-old[:-1].mean(-1)).abs().mean())
    else:
        result['sampled_TD_residual_abs_mean']=float((rewards[:-1]+P.GAMMA*old[1:,:,0]-old[:-1,:,0]).abs().mean())
    return result


def execute(job):
    os.nice(10)
    import torch
    import ray
    from evaluation import seed_policy
    from evaluator_rl import Evaluator
    from model_io import checkpoint_schema,evaluation_model
    from run_paths import RunPaths
    from utils import set_env
    from adapt import install_value_scale
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    install_value_scale(job['experiment'])
    root=Path(job['output']); root.mkdir(parents=True,exist_ok=True)
    checkpoint=Path(job['checkpoint']); digest=sha(checkpoint)
    identity={k:job[k] for k in ('seconds','traffic_seeds','policy_seeds','experiment','critic')}
    identity['checkpoint_sha256']=digest;identity['source_hashes']=job['source_hashes']
    run=RunPaths((root/'workspace').resolve(),'evaluate','Unicorn')
    run.data.mkdir(parents=True,exist_ok=True);run.simulation.mkdir(exist_ok=True)
    env=set_env(0,run,test=True,network='grid_network_5_5',schema=checkpoint_schema(checkpoint,'Unicorn'))
    env.max_test_step=job['seconds']
    evaluator=Evaluator(env,evaluation_model(env,'Unicorn',checkpoint),run)
    evaluator.load_model(checkpoint,validation=True)
    network=evaluator.local_network; initial={k:v.clone() for k,v in network.state_dict().items()}
    count=len(job['traffic_seeds'])*len(job['policy_seeds']);index=0
    try:
        for traffic in job['traffic_seeds']:
            for policy in job['policy_seeds']:
                index+=1; path=root/f'trial_{traffic}_{policy}.json'
                if path.exists():
                    cached=read(path)
                    if cached['identity']!=identity or cached['traffic_seed']!=traffic or cached['policy_seed']!=policy:
                        raise ValueError('Trial cache inputs changed')
                    print(f'[Probe {job["label"]}] {index}/{count} cached traffic={traffic} policy={policy}',flush=True)
                    continue
                print(f'[Probe {job["label"]}] {index}/{count} traffic={traffic} policy={policy}',flush=True)
                seed_policy(policy); trace=Trace(env,network); trace.install()
                started=time.monotonic()
                try: evaluator.evaluate(0,traffic)
                finally: details=trace.finish()
                metric=evaluator.metrics.episodes[-1]
                result={'status':'passed','identity':identity,'traffic_seed':traffic,'policy_seed':policy,
                        'metrics':metric,**details,'wall_seconds':time.monotonic()-started}
                if job['critic']: result['critic']=critic_probe(network,trace,job['method'],job['experiment'])
                assert all(torch.equal(v,initial[k]) for k,v in network.state_dict().items())
                assert not ray.is_initialized() and not torch.cuda.is_initialized()
                write(path,result)
                print(f'[Probe result] ATT={metric["ATT"]:.3f}, completed={metric["completed_vehicles"]}, running={details["counters"]["running_at_end"]}, pending={details["counters"]["pending_at_end"]}',flush=True)
                # The compact trial JSON is authoritative; discard regenerable per-trial simulator files.
                shutil.rmtree(run.simulation);run.simulation.mkdir()
                env.trip_data.clear();env.traffic_data.clear()
                evaluator.metrics.episodes.clear()
        if sha(checkpoint)!=digest: raise ValueError('Frozen model changed during evaluation')
    finally:
        if env.simulator.isLoaded():env.simulator.close()
        shutil.rmtree(run.simulation,ignore_errors=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True)
    job=read(parser.parse_args().job)
    import fcntl
    root=Path(job['output']);root.mkdir(parents=True,exist_ok=True)
    with (root/'worker.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('[Resume] Previous evaluation child still running; waiting for its output lock',flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
        execute(job)

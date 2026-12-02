"""One frozen-model native-Evaluator episode, with read-only traffic telemetry."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from common import HERE,ROOT,SOURCE,STUDY,MECHANISM,METHODS,old,FrozenHead,features,pressure_scores,mix


def execute(study,method,seed,check_zero=False):
    os.nice(10)
    plan=json.loads((study/'plan.json').read_text());cal=json.loads((study/'calibration.json').read_text())
    if not check_zero and seed not in plan['traffic_seeds']:raise ValueError('Unregistered evaluation seed')
    name='zero_check' if check_zero else method
    folder=study/'episodes'/name/f'traffic_{seed}'
    if folder.exists():raise ValueError('Preserve existing episode; use another study')
    folder.mkdir(parents=True)
    protocol=json.loads((SOURCE/'protocol.json').read_text())
    for rel,h in protocol['source_hashes'].items():
        if old.sha(SOURCE/'source'/rel)!=h:raise ValueError('Frozen native source changed: '+rel)
    os.environ['UNICORN_SETTINGS_JSON']=json.dumps(protocol['config'])
    os.environ['SUMO_HOME']=str(ROOT.parent/'software/sumo-1.16.0')
    sys.path.insert(0,str(SOURCE/'source'));sys.path.append(str(MECHANISM))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from evaluation import seed_policy
    from evaluator_rl import Evaluator
    from model_io import evaluation_model,checkpoint_schema
    from run_paths import RunPaths
    from utils import set_env
    from traffic_measurements import Measurements
    from parameters import EVALUATION_PARAMS
    EVALUATION_PARAMS.SEEDS=[seed];EVALUATION_PARAMS.POLICY_SEED=plan['policy_seed']
    run=RunPaths(folder,'evaluate','Unicorn');run.data.mkdir();run.simulation.mkdir()
    checkpoint=SOURCE/'cases/baseline_seed_0/stages/300/best_att.pkl';checkpoint_hash=old.sha(checkpoint)
    env=set_env(0,run,test=True,network='grid_network_5_5',schema=checkpoint_schema(checkpoint,'Unicorn'))
    env.max_test_step=plan['simulation_seconds']
    model=evaluation_model(env,'Unicorn',checkpoint);ev=Evaluator(env,model,run);ev.load_model(checkpoint)
    run.save_config(checkpoint=checkpoint,model_source={'experiment':'frozen traffic consequence residual','method':name})
    weights={k:v.detach().clone() for k,v in model.state_dict().items()}
    strength=0. if method not in METHODS or check_zero else cal['methods'][method]['strength']
    head=None;meta=None
    if method in METHODS:
        meta=cal['methods'][method];path=study/'heads'/f'{method}.npz'
        if old.sha(path)!=meta['head_sha256']:raise ValueError('Frozen head changed')
        head=FrozenHead.load(path);low=head.a['train'].min(0);high=head.a['train'].max(0)
    original_reset=ev.reset;original_second=env.step_a_sumo_step;original_step=env.step
    holder={};rows=[];actions=[];decisions=[]
    def reset():
        obs=original_reset();holder['measure']=Measurements(env);return obs
    def second():
        value=original_second();rows.append(holder['measure'].second());return value
    def step(action):
        actions.append([int(action[t]) for t in env.rl_tls_list]);return original_step(action)
    def hook(module,inputs,output):
        policy=output[0];t=int(env.sumo_step)
        if method=='unicorn' or check_zero or (method in METHODS and strength==0):return output
        measure=holder['measure'];history=dict(measure.movement_history)
        current=history[t]
        phase=inputs[1].detach().cpu().numpy();previous=[env.pre_actions_dict[tls] for tls in env.rl_tls_list]
        score=pressure_scores(phase,current)
        if method=='pressure':
            recommended=old.choose(-score,[{'previous_phase':p} for p in previous])
            q=np.eye(5,dtype=np.float32)[recommended]
            decisions.append(dict(time=t,active=True,tv_mean=None,method='pressure'))
        else:
            if t<plan['warmup_seconds']:
                decisions.append(dict(time=t,active=False));return output
            past=np.stack([history[t-lag] for lag in (15,30,60)])
            raw=inputs[0].detach().cpu().numpy();attributes=inputs[2].detach().cpu().numpy()
            x=features(raw,phase,attributes,previous,current,past,
                       env.sumo_steps_yellow_phase,env.sumo_steps_green_phase,meta['group'])
            pred=head.predict(x,old.center(-score))
            recommended=old.choose(pred[:,:,meta['head']],[{'previous_phase':p} for p in previous])
            base=policy[0].detach().cpu().numpy();q=mix(base,recommended,strength)
            tv=np.abs(q-base).sum(1)/2
            if tv.max()>strength+2e-6:raise ValueError('Residual probability bound exceeded')
            a=head.a;scaled=(x.reshape(-1,x.shape[-1])[:,a['keep']]-a['mean'][a['keep']])/a['scale'][a['keep']]
            outside=float(((scaled<low-1e-7)|(scaled>high+1e-7)).mean())
            decisions.append(dict(time=t,active=True,tv_mean=float(tv.mean()),tv_max=float(tv.max()),
                recommendation_differs_from_base_argmax=float(np.mean(recommended!=base.argmax(1))),
                feature_fraction_outside_training_range=outside,recommended=recommended.tolist()))
        new=torch.as_tensor(q,dtype=policy.dtype,device=policy.device).unsqueeze(0)
        return (new,*output[1:])
    ev.reset=reset;env.step_a_sumo_step=second;env.step=step
    handle=model.register_forward_hook(hook)
    seed_policy(plan['policy_seed']);start=time.monotonic()
    try:
        ev.evaluate(0,seed);ev.output_eval_data()
        assert len(rows)==plan['simulation_seconds'] and len(actions)==plan['simulation_seconds']//15
        measure=holder['measure'];a=np.asarray(rows);last=a[-1]
        assert ev.metrics.episodes[0]['completed_vehicles']==int(last[1])
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in weights.items())
        assert old.sha(checkpoint)==checkpoint_hash and not torch.cuda.is_initialized()
        if method in METHODS:assert old.sha(study/'heads'/f'{method}.npz')==meta['head_sha256']
        exact=None
        if check_zero:
            with np.load(STUDY/'collected'/f'traffic_{seed}/baseline.npz') as cached:
                assert np.array_equal(cached['actions'],actions),'Zero residual changed native actions'
                assert np.array_equal(cached['seconds'],a),'Passive telemetry changed SUMO trajectory'
            exact=True
        np.savez_compressed(folder/'trajectory.npz',actions=np.asarray(actions),seconds=a)
        active=[d for d in decisions if d.get('active') and d.get('tv_mean') is not None]
        result=dict(method=name,seed=seed,policy_seed=plan['policy_seed'],strength=strength,ppo_updates=0,
            metrics=ev.metrics.episodes[0],traffic=dict(departed=int(last[0]),completed=int(last[1]),pending=int(last[2]),
                inserted_unfinished=int(last[0]-last[1]),outstanding=int(last[3]),
                pending_vehicle_seconds=float(a[:,2].sum()),outstanding_vehicle_seconds=float(a[:,3].sum()),
                global_queue_vehicle_seconds=float(a[:,4].sum()),teleports=int(a[:,5].sum())),
            intervention=dict(active_decisions=len(active),tv_mean=float(np.mean([d['tv_mean'] for d in active])) if active else 0.,
                tv_max=max([d['tv_max'] for d in active],default=0.),
                feature_fraction_outside_training_range=float(np.mean([d['feature_fraction_outside_training_range'] for d in active])) if active else None),
            wall_seconds=time.monotonic()-start,frozen_weights_unchanged=True,cuda_initialized=False,
            original_3600s_zero_residual_exact=exact)
        old.write(folder/'decisions.json',decisions);old.write(folder/'result.json',result)
        print('[Episode complete]',name,seed,result['metrics']['ATT'],result['traffic'],flush=True)
    finally:
        handle.remove();env.step_a_sumo_step=original_second;env.step=original_step
        if env.simulator.isLoaded():env.simulator.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=HERE/'results/closed_diagnostic_v1')
    p.add_argument('--method',choices=['unicorn','pressure',*METHODS],required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--check-zero',action='store_true')
    args=p.parse_args();execute(args.study.resolve(),args.method,args.seed,args.check_zero)

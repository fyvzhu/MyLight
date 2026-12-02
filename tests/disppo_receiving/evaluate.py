"""CPU-only matched development evaluation with full-demand accounting."""
import argparse
import math
import os
from pathlib import Path
import sys

from common import digest, read, sha, verify, write


def execute(study,until,endpoints):
    import numpy as np
    p=verify(study);sys.path.insert(0,str(study/'source'))
    import torch
    import ray
    from evaluation import seed_policy
    from evaluator_rl import Evaluator
    from model_io import checkpoint_schema,evaluation_model,load_weights
    from run_paths import RunPaths
    from utils import set_env
    torch.set_num_threads(1);torch.set_num_interop_threads(1);os.nice(10)
    if torch.cuda.is_available()or ray.is_initialized():raise RuntimeError('Evaluator must be CPU-only with no Ray')
    items=[(f'{m}/{e}',study/'cases'/m/'stages'/str(until)/f'{e}.pkl')for m in p['methods']for e in endpoints]
    items += [('parent_disppo',study/'inputs/parent.pkl'),('frozen_unicorn',study/'inputs/unicorn.pkl')]
    for label,checkpoint in items:
        if not checkpoint.exists():raise FileNotFoundError('Missing completed endpoint: '+str(checkpoint))
        key=sha(checkpoint)
        for seed in p['development_seeds']:
            for policy in p['policy_seeds']:
                output=study/'evaluations'/str(until)/label/f'{seed}_{policy}'
                identity=digest(dict(protocol=digest(p),checkpoint=key,seed=seed,policy=policy,seconds=p['config']['evaluation']['max_steps']))
                marker=output/'result.json'
                if marker.exists():
                    d=read(marker)
                    if d['identity']!=identity:raise ValueError('Cached evaluation identity mismatch')
                    continue
                output.mkdir(parents=True,exist_ok=True)
                run=RunPaths(output,'evaluate','Unicorn');run.data.mkdir(exist_ok=True);run.simulation.mkdir(exist_ok=True)
                seed_policy(policy)
                env=set_env(0,run,test=True,network='grid_network_5_5',schema=checkpoint_schema(checkpoint,'Unicorn'))
                env.max_test_step=p['config']['evaluation']['max_steps']
                model=evaluation_model(env,'Unicorn',checkpoint)
                saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
                if 'receiving'in saved:load_weights(checkpoint,model,env,'Unicorn','cpu')
                else:
                    state=model.state_dict();missing=set(state)-set(saved['model_state_dict'])
                    if any(not name.startswith('critic_network.receiving.')for name in missing):
                        raise ValueError('Unexpected reference architecture difference')
                    if set(saved['model_state_dict'])-set(state):raise ValueError('Unsupported reference parameters')
                    state.update(saved['model_state_dict']);model.load_state_dict(state)
                evaluator=Evaluator(env,model,run);model.eval()
                counters=dict(departed=0,arrived=0,pending=0,teleports=0,B_seconds=0,pending_seconds=0)
                original=env.step_a_sumo_step
                rows=[]
                def second():
                    result=original();s=env.simulator.simulation
                    counters['departed']+=int(s.getDepartedNumber());counters['arrived']+=int(s.getArrivedNumber())
                    counters['pending']=len(s.getPendingVehicles());counters['teleports']+=int(s.getStartingTeleportNumber())
                    b=counters['departed']-counters['arrived']+counters['pending']
                    counters['B_seconds']+=b;counters['pending_seconds']+=counters['pending']
                    rows.append([env.sumo_step,counters['departed'],counters['arrived'],counters['pending'],b,counters['teleports']])
                    return result
                env.step_a_sumo_step=second
                # Reset AFTER construction, identical policy RNG for every arm/reference episode.
                seed_policy(policy)
                print(f'[Development] {label} traffic={seed} policy={policy}',flush=True)
                try:evaluator.evaluate(0,seed)
                finally:
                    env.step_a_sumo_step=original
                    if env.simulator.isLoaded():env.simulator.close()
                episode=dict(evaluator.metrics.episodes[-1],policy_seed=policy,**counters,
                    unfinished=counters['departed']-counters['arrived']+counters['pending'])
                if len(rows)!=env.max_test_step or episode['completed_vehicles']!=counters['arrived']:
                    raise ValueError('Incomplete or inconsistent demand accounting')
                tmp=output/'counters.npz.tmp'
                with tmp.open('wb')as f:np.savez_compressed(f,second_counters=np.asarray(rows))
                os.replace(tmp,output/'counters.npz')
                write(marker,dict(identity=identity,checkpoint_sha256=key,episode=episode,
                    counters_sha256=sha(output/'counters.npz'),protocol='reset CPU policy RNG after model construction per episode',
                    reference_budget_note='Historical frozen references receive no extra training.'if label in ['parent_disppo','frozen_unicorn']else'paired continuation arm'))
                # Only this trial's regenerable SUMO files. Original inputs and other runs are never touched.
                import shutil
                shutil.rmtree(run.simulation)
    if torch.cuda.is_initialized()or ray.is_initialized():raise RuntimeError('Evaluation initialized CUDA/Ray')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True)
    p.add_argument('--until',type=int,required=True);p.add_argument('--endpoints',nargs='+',choices=['best_att','final'],default=['best_att','final'])
    a=p.parse_args();execute(a.study,a.until,a.endpoints)

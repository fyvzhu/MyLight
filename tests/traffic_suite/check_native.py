"""Compare the instrumented Unicorn with its frozen, unmodified native Runner/PPO."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from common import HERE,read,write,environment


def equal(a,b):
    import numpy as np
    import torch
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def child(study,mode,output):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    source=study/'cases/unicorn/source';sys.path.insert(0,str(source))
    import driver_unicorn as driver
    driver.TRAIN_PARAMS.NUM_META_AGENTS=1
    import lab_runtime as runtime
    from run_paths import RunPaths
    from model_io import atomic_save,load_weights
    from evaluation import seed_policy
    run=RunPaths(output/mode,'train','Unicorn')
    for path in (run.model,run.simulation,run.tensorboard):path.mkdir(parents=True,exist_ok=True)
    initial=study/'cases/unicorn/stages/1/full.pkl'
    initial=study/'cases/unicorn/train/models/checkpoints/checkpoint_00000000.pkl'
    # Initial checkpoint may have been retained only in an audit copy.
    if not initial.exists():initial=output/'initial.pkl'
    if not initial.exists():raise ValueError('Run native audit immediately after stage 1 so checkpoint 0 is retained')
    payload=torch.load(initial,map_location='cpu',weights_only=False)
    atomic_save(payload,run.model/'sampling_weights.pth')
    cls=driver.Runner.__ray_metadata__.modified_class.__ray_actor_class__
    if mode=='native':
        scope=dict(__name__='traffic_suite_native_reference')
        file=study/'native/runner_unicorn.py';exec(compile(file.read_text(),str(file),'exec'),scope)
        cls=scope['Runner'].__ray_metadata__.modified_class.__ray_actor_class__
    worker=cls(0,run)
    result,metrics,info=worker.job(1)
    model=driver.Unicorn(worker.env.tls_obs_space,worker.env.tls_agent_space,worker.env.tls_int_attr_space,1e-4,1e-4)
    load_weights(initial,model,worker.env,'Unicorn',torch.device('cpu'))
    if mode=='instrumented':extra=info['screen_extra']
    else:extra=torch.load(output/'instrumented.pt',map_location='cpu',weights_only=False)['extra']
    seed_policy(9137);runtime.METHOD.prepare(model,extra)
    update=driver.calculate_gradients_ma_ppo if mode=='native' else runtime.modified_ppo(driver.calculate_gradients_ma_ppo)
    values=update(model,torch.device('cpu'),result[0])
    atomic_save(dict(buffers=result,metrics=metrics,extra=extra,model=model.state_dict(),
        optimizers=[model.actor_optimizer.state_dict(),model.critic_optimizer.state_dict()],losses=values),output/(mode+'.pt'))


def execute(study,output):
    import torch
    study=Path(study).resolve();output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    case=study/'cases/unicorn';p=read(study/'protocol.json')
    if not p['smoke'] or p['device']!='cpu':raise ValueError('Native audit requires CPU smoke snapshot')
    env=environment(study,case,p)
    for mode in ('instrumented','native'):
        command=[sys.executable,'-B',str(Path(__file__).resolve()),'--study',str(study),'--output',str(output),'--child',mode]
        with (output/(mode+'.log')).open('w') as log:
            result=subprocess.run(command,env=env,cwd=case/'source',stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError((output/(mode+'.log')).read_text()[-5000:])
    a=torch.load(output/'instrumented.pt',map_location='cpu',weights_only=False)
    b=torch.load(output/'native.pt',map_location='cpu',weights_only=False)
    for name in ('buffers','metrics','model','optimizers','losses'):
        if not equal(a[name],b[name]):raise AssertionError('Native equivalence failed: '+name)
    write(output/'checks.json',dict(status='passed',exact_native_rollout_buffers=True,exact_native_PPO_losses=True,
        exact_parameters_and_optimizers=True,CPU_threads=1));print(output/'checks.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--child',choices=('native','instrumented'))
    args=parser.parse_args()
    if args.child:child(args.study,args.child,args.output)
    else:execute(args.study,args.output)

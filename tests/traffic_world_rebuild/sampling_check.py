"""Full congested 3600s joint rollout and successor-target check; zero PPO."""
import argparse
import os
from pathlib import Path
import sys
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from common import HERE,prepare,case,environment,read,write


def execute(output,parent):
    if output.exists():raise ValueError('Use a fresh output')
    p=prepare(output,'cpu',2500,0,False,None);folder=case(output,'critic_successor',p)
    os.environ.update(environment(output,folder,p));sys.path.insert(0,str(folder/'source'))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import parameters as P
    P.TRAIN_PARAMS.USE_GPU=False;P.TRAIN_PARAMS.NUM_GPU=0
    import driver_unicorn as driver
    import lab_runtime as runtime
    from model_io import atomic_save
    from run_paths import RunPaths
    payload=torch.load(parent,map_location='cpu',weights_only=False)
    assert payload['completed_updates']==0
    run=RunPaths(folder/'train','train','Unicorn')
    for f in (run.model,run.simulation,run.tensorboard):f.mkdir(parents=True,exist_ok=True)
    atomic_save(payload,run.model/'sampling_weights.pth')
    cls=driver.Runner.__ray_metadata__.modified_class.__ray_actor_class__;worker=cls(0,run)
    try:
        result,metrics,info=worker.job(1);extra=info['lab_extra']
        assert result[0][0].shape[0]==239
        phi=extra['world_phi'];stock=extra['world_stock']
        balance=phi[...,1]-stock-phi[...,2]+phi[...,3]+phi[...,4]
        assert balance.abs().max()<1e-6
        rng=torch.get_rng_state().clone()
        runtime.METHOD.prepare(worker.local_network,extra,p['cost_window'])
        assert torch.equal(rng,torch.get_rng_state()),'Target model consumed behavior RNG'
        assert runtime.METHOD.target.shape==phi.shape and torch.isfinite(runtime.METHOD.target).all()
        assert all(torch.equal(v,worker.local_network.state_dict()[k]) for k,v in payload['model_state_dict'].items())
        assert not torch.cuda.is_initialized()
        report=dict(status='passed',ppo_updates=0,formal_worker_plan=6,workers_executed=1,seconds=3600,
            transitions=239,target_shape=list(phi.shape),max_stock_balance_error=float(balance.abs().max()),
            teleport_exit_normalized_sum=float(phi[...,4].sum()),
            successor_target_finite=True,behavior_rng_preserved=True,weights_unchanged=True,
            traffic=info['lab_summary'],cuda_initialized=False)
        write(output/'sampling_checks.json',report)
        import numpy as np
        np.savez_compressed(output/'physical_targets.npz',phi=phi.numpy(),stock=stock.numpy(),
                            next_policy=extra['world_next_policy'].numpy(),successor_target=runtime.METHOD.target.numpy())
        print('[Full sampling check]',output/'sampling_checks.json',flush=True)
    finally:
        if worker.env.simulator.isLoaded():worker.env.simulator.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/sampling_v2')
    parser.add_argument('--parent',type=Path,default=HERE/'results/check_v3/cases/critic_successor/train/models/checkpoints/checkpoint_00000000.pkl')
    args=parser.parse_args();execute(args.output.resolve(),args.parent.resolve())

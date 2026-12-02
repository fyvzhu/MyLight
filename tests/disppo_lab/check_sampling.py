"""Full 3600-second native C1 rollout from the failed run's initial weights; zero PPO."""
import argparse
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from lab_common import HERE,ROOT,prepare,prepare_case,environment,read,write,sha


def check(output):
    output=Path(output).resolve()
    if output.exists():raise ValueError('Use a new output')
    p=prepare(output,'cpu',2500,0,False);case=prepare_case(output,'c1',p)
    os.environ.update(environment(output,case,p));sys.path.insert(0,str(case/'source'))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import driver_unicorn as driver
    from run_paths import RunPaths
    from model_io import atomic_save
    parent=HERE/'results/screen_v1/cases/c1/train/models/checkpoints/checkpoint_00000000.pkl'
    payload=torch.load(parent,map_location='cpu',weights_only=False)
    assert payload['completed_updates']==0
    run=RunPaths(case/'train','train','Unicorn')
    for folder in (run.model,run.simulation,run.tensorboard):folder.mkdir(parents=True,exist_ok=True)
    atomic_save(payload,run.model/'sampling_weights.pth')
    cls=driver.Runner.__ray_metadata__.modified_class.__ray_actor_class__
    worker=cls(0,run)
    try:
        result,metrics,info=worker.job(1)
        assert result[0][0].shape[0]==239
        assert all(torch.equal(v,worker.local_network.state_dict()[k]) for k,v in payload['model_state_dict'].items())
        assert not torch.cuda.is_initialized()
        report=dict(status='passed',native_C1_full_3600_second_rollout_and_distributional_GAE=True,
            training_worker_plan=6,actual_workers_executed=1,device='cpu',CPU_threads=1,ppo_updates=0,
            parent_sha256=sha(parent),parent_completed_updates=0,weights_unchanged=True,
            native_buffer_shapes=[list(v.shape) for v in result[0]],metrics=list(map(float,metrics)),
            traffic=info['lab_summary'],CUDA_initialized=False)
        write(output/'sampling_checks.json',report);print(output/'sampling_checks.json',flush=True)
    finally:
        if worker.env.simulator.isLoaded():worker.env.simulator.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/internal_links_sampling')
    args=parser.parse_args();check(args.output)

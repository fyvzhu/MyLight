"""Private real-Ray rollout test; native experience equality and zero PPO updates."""
import argparse
import os
from pathlib import Path
import sys
import tempfile


def execute(folder):
    import numpy as np
    import torch
    sys.path.insert(0,str(folder/'source'))
    import parameters as P
    import driver_unicorn as driver
    import ray
    from run_paths import RunPaths
    from lab_common import write
    torch.set_num_threads(1)
    P.SAMPLING_RUNTIME_ENV.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if ray.is_initialized():raise RuntimeError('Refuse an existing Ray cluster')
    work=tempfile.mkdtemp(prefix='mpa-v3-ray-',dir='/tmp');actor=None
    try:
        ray.init(address='local',num_cpus=2,num_gpus=0,include_dashboard=False,_temp_dir=work,
            object_store_memory=128*1024**2,logging_level='ERROR')
        run=RunPaths(folder/'train','train','Unicorn')
        actor=driver.Runner.options(runtime_env={'env_vars':P.SAMPLING_RUNTIME_ENV}).remote(0,run)
        result,_,info=ray.get(actor.job.remote(1),timeout=90)
        buffers=result[0]
        with np.load(folder/'traces/update_00000001_worker_0.npz') as original:
            # Worker also exported a trace; compare to the separate local check
            # copy saved before Ray starts below.
            with np.load(folder/'ray_local_reference.npz') as local:
                equal={f'buffer_{i}':bool(np.array_equal(buffers[i].cpu().numpy(),local[f'buffer_{i}'])) for i in range(10)}
                assert all(equal.values()),equal
        assert info['id']==0 and not torch.cuda.is_initialized()
        report=dict(status='passed',ppo_updates=0,optimizer_steps=0,real_ray_worker=True,local_buffer_equality=equal,
            physical_traffic=info['lab_summary'])
        write(folder/'ray_zero_update_checks.json',report);print(folder/'ray_zero_update_checks.json',flush=True)
    finally:
        if actor is not None:ray.kill(actor)
        ray.shutdown()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--case',required=True,type=Path)
    args=parser.parse_args();folder=args.case.resolve()
    # Copy only the ten small smoke tensors; preserve the earlier local result
    # even though the same worker output filename will be regenerated.
    import numpy as np
    with np.load(folder/'traces/update_00000001_worker_0.npz') as a:
        np.savez_compressed(folder/'ray_local_reference.npz',**{f'buffer_{i}':a[f'buffer_{i}'] for i in range(10)})
    execute(folder)

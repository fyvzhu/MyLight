"""One synthetic full-size CUDA PPO epoch; no simulation or saved model update.

Replicates a real smoke frame to the formal tensor sizes, checking A's expanded
time/candidate axes on the available GPU. This is a shape/memory check only.
"""
import argparse
import os
from pathlib import Path
import sys
import time
from common import read,write,environment


def execute(case,output,workers=6):
    case=Path(case).resolve();study=case.parents[1];p=read(study/'protocol.json')
    if not p['smoke']:raise ValueError('Use a smoke case; this check never resumes formal training')
    source=case/'source';os.environ.update(environment(study,case,{**p,'device':'cuda'}))
    sys.path.insert(0,str(source))
    import numpy as np
    import torch
    import driver_unicorn as driver
    import lab_runtime as runtime
    torch.set_num_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    driver.TRAIN_PARAMS.NUM_META_AGENTS=workers;driver.NETWORK_PARAMS.K_EPOCH=1
    frame=np.load(case/'traces/update_00000001_worker_0.npz')
    step=5 if case.name=='a' else 15;t=3600//step-1
    def repeat(value):
        tensor=torch.as_tensor(value,device='cuda')
        expanded=tensor.repeat(workers,*([1]*(tensor.ndim-1)))
        return expanded.unsqueeze(0).expand(t,*expanded.shape).contiguous()
    buffers=[repeat(frame[f'buffer_{i}'][0]) for i in range(10)]
    n=buffers[0].shape[1]
    extra=dict(actor_context=repeat(frame['actor_context'][0]),old_policy=repeat(frame['policies'][0]),
        groups=torch.zeros(t,n,dtype=torch.long,device='cuda'),
        teacher_labels=torch.full((t,n),-1,dtype=torch.long,device='cuda'),teacher_margins=torch.zeros(t,n,device='cuda'))
    model=driver.Unicorn([12,8],25,55,1e-4,1e-4).cuda()
    payload=torch.load(case/'stages/2/final.pkl',map_location='cpu',weights_only=False)
    model.load_state_dict(payload['model_state_dict']);runtime.METHOD.prepare(model,extra)
    torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    driver_update=runtime.modified_ppo(driver.calculate_gradients_ma_ppo)
    losses=driver_update(model,torch.device('cuda'),buffers);torch.cuda.synchronize()
    if not all(np.isfinite(float(x)) for x in losses):raise AssertionError('Nonfinite full-size losses')
    result=dict(status='passed',method=case.name,workers=workers,time_steps=t,junction_samples=n,
        candidate_phases=int(buffers[3].shape[-1]),PPO_epochs=1,
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,
        peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3,wall_seconds=time.monotonic()-started,
        limits='Synthetic repeated traffic frame; correctness/memory only, no traffic efficacy or saved model update.')
    write(output,result);print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();execute(args.case,args.output,args.workers)

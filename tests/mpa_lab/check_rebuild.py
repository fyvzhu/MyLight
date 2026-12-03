"""Zero-update native sampling/backward/validation for the traffic_v3 profile."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from common import HERE,REBUILD_METHODS,prepare,case,environment,read,write


def execute(output,full=False):
    output=output.resolve()
    if output.exists():raise ValueError('Use a fresh output directory')
    p=prepare(output,'cpu',2500,0,not full,None,'traffic_v3')
    selected=('unicorn','traffic_pool','traffic_attn_norm') if full else ('unicorn',*REBUILD_METHODS)
    cases={name:case(output,name,p) for name in selected}
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    subprocess.run([sys.executable,'-B',str(HERE/'check_rebuild_unit.py'),'--case',str(cases['unicorn'])],env=env,check=True)
    results={}
    for name,folder in cases.items():
        cmd=[sys.executable,'-B','-u',str(HERE/'check_worker.py'),'--case',str(folder)]
        if full:cmd.append('--full')
        with (folder/'check.log').open('w') as log:
            r=subprocess.run(cmd,cwd=folder/'source',env=environment(output,folder,p),stdout=log,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(name+'\n'+(folder/'check.log').read_text()[-5000:])
        results[name]=read(folder/'zero_update_checks.json')
        if not full:
            dest=folder/'zero_validation'
            cmd=[sys.executable,'-B','-u',str(folder/'source/validation_runner.py'),'--algorithm','Unicorn',
                '--checkpoint',str(folder/'train/models/sampling_weights.pth'),'--output',str(dest)]
            with (folder/'validation.log').open('w') as log:
                r=subprocess.run(cmd,cwd=folder/'source',env=environment(output,folder,p),stdout=log,stderr=subprocess.STDOUT)
            if r.returncode:raise RuntimeError(name+' validation\n'+(folder/'validation.log').read_text()[-5000:])
            results[name]['validation_episodes']=read(dest/'data/metrics.json')['episodes']
        print('[Zero update checked]',name,flush=True)
    import numpy as np
    with np.load(cases['unicorn']/'traces/update_00000001_worker_0.npz') as native:
        for name,folder in cases.items():
            with np.load(folder/'traces/update_00000001_worker_0.npz') as actual:
                for key in [*(f'buffer_{i}' for i in range(10)),'actions','seconds']:
                    assert np.array_equal(native[key],actual[key]),name+' '+key
            if not full:assert results[name]['validation_episodes']==results['unicorn']['validation_episodes']
            if name!='unicorn':
                for path in (folder/'attention_traces').glob('*.npz'):
                    with np.load(path) as data:
                        assert np.isfinite(data['traffic_descriptors']).all()
                        assert data['group_head_mean'].shape[2]==(1 if name=='readout_attn' else 3)
                        assert np.allclose(data['attention_head_mean'].sum(-1),1,atol=1e-6)
                        assert data['sampled_full_group_heads'].dtype==np.float16
                        ledger=data['physical_stock_after']-data['physical_stock_before']-data['physical_period'][...,0]+data['physical_period'][...,1]+data['physical_period'][...,2]
                        assert not ledger.any()
    write(output/'checks.json',dict(status='passed',ppo_updates=0,optimizer_steps=0,full3600=full,
        initial_native_buffers_actions_seconds_exact=True,validation_native_equal=not full,
        grouped_exports_and_stock_conservation=True,cases=results))
    print('[Passed]',output/'checks.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/rebuild_checks_v1');parser.add_argument('--full',action='store_true')
    args=parser.parse_args();execute(args.output,args.full)

"""Zero-update structural, native sampling/backward and optional 3600s regression."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from common import HERE,METHODS,prepare,case,environment,read,write


def execute(output,full=False,validation=False):
    output=Path(output).resolve()
    if output.exists():raise ValueError('Use a fresh --output; preserve old checks')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    subprocess.run([sys.executable,'-B',str(HERE/'check_unit.py')],env=env,check=True)
    p=prepare(output,'cpu',2500,0,not full,None)
    selected=('unicorn','mpa') if full else METHODS
    reports={}
    for method in selected:
        folder=case(output,method,p);cmd=[sys.executable,'-B','-u',str(HERE/'check_worker.py'),'--case',str(folder)]
        if full:cmd.append('--full')
        with (folder/'check.log').open('w') as log:
            child=subprocess.run(cmd,cwd=folder/'source',env=environment(output,folder,p),stdout=log,stderr=subprocess.STDOUT)
        if child.returncode:
            raise RuntimeError(method+' check failed\n'+'\n'.join((folder/'check.log').read_text().splitlines()[-30:]))
        reports[method]=read(folder/'zero_update_checks.json')
        if validation:
            dest=folder/'zero_validation'
            cmd=[sys.executable,'-B','-u',str(folder/'source/validation_runner.py'),'--algorithm','Unicorn',
                 '--checkpoint',str(folder/'train/models/sampling_weights.pth'),'--output',str(dest)]
            with (folder/'validation_check.log').open('w') as log:
                status=subprocess.run(cmd,cwd=folder/'source',env=environment(output,folder,p),stdout=log,stderr=subprocess.STDOUT)
            if status.returncode:raise RuntimeError((folder/'validation_check.log').read_text()[-5000:])
            reports[method]['native_zero_update_validation']=read(dest/'data/metrics.json')['episodes']
        print('[Checked]',method,flush=True)
    import numpy as np
    with np.load(output/'cases/unicorn/traces/update_00000001_worker_0.npz') as ref:
        for method in selected:
            with np.load(output/'cases'/method/'traces/update_00000001_worker_0.npz') as actual:
                for key in [*(f'buffer_{j}' for j in range(10)),'actions','seconds']:
                    if not np.array_equal(actual[key],ref[key]):raise AssertionError(method+' initial trajectory differs: '+key)
    if validation:
        reference=reports['unicorn']['native_zero_update_validation']
        for method in selected:
            assert reports[method]['native_zero_update_validation']==reference
            if method!='unicorn':
                folder=output/'cases'/method/'zero_validation/attention'
                for file in folder.glob('seed_*.npz'):
                    with np.load(file) as a:
                        weights=a['attention_head_mean'] if 'attention_head_mean' in a else a['weights']
                        assert np.isfinite(weights).all() and np.allclose(weights.sum(-1),1,atol=1e-6)
    # Check the joined export, not only successful model execution.
    for method in selected:
        folder=output/'cases'/method
        for file in (folder/'attention_traces').glob('*.npz'):
            with np.load(file) as a:
                assert all(np.isfinite(a[k]).all() for k in a.files)
                for name in ('full','no_mpa','no_relation_bias','uniform_attention'):
                    assert np.allclose(a['policy_'+name].sum(-1),1,atol=1e-6)
                period=a['physical_period']
                assert not np.any(a['physical_stock_after']-a['physical_stock_before']-period[...,0]+period[...,1]+period[...,2])
                assert a['sampled_full_head_attention'].dtype==np.float16
                with np.load(folder/'traces/update_00000001_worker_0.npz') as tr:
                    assert np.array_equal(a['actions'],tr['actions'])
    write(output/'checks.json',dict(status='passed',ppo_updates=0,optimizer_steps=0,full_3600s=full,
        joined_diagnostics_export_integrity=True,
        initial_native_buffers_actions_and_second_counts_exact=True,zero_update_validation=validation,cases=reports,
        limitation='Sampling and backward-only integration passed; no performance or trained-continuation claim.'))
    print('[Report]',output/'checks.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/checks_v1')
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--validation',action='store_true')
    a=parser.parse_args();execute(a.output,a.full,a.validation)

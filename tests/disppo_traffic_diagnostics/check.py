"""Short CPU correctness checks; optional tiny real SUMO replay, never Ray/PPO."""
import argparse
import ast
from pathlib import Path
import time

from common import HERE, ROOT, RISK, code_hashes, cpu_environment, output_path, production_hashes, read, sha, write


def numerical():
    import numpy as np
    import torch
    from audit import accounting_difference
    from prediction import average_precision, features, fit_heads, metrics, targets
    for p in HERE.glob('*.py'):ast.parse(p.read_text())
    a=[dict(time_sec=str(t),number_departed_car=str(int(t==1)),number_arrived_car=str(int(t==3)))for t in range(1,5)]
    b=[dict(time_sec=str(t),number_departed_car=str(int(t==2)),number_arrived_car=str(int(t==4)))for t in range(1,5)]
    d=accounting_difference(a,b)
    assert d['delta_pending_vehicle_seconds']==1 and d['delta_all_unfinished_vehicle_seconds']==1
    assert d['delta_inserted_unfinished_vehicle_seconds']==0
    counters=np.zeros((450,6));counters[:,0]=np.arange(1,451);counters[:,3]=np.arange(450);counters[:,4]=100+np.arange(450)
    arrays=dict(second_counters=counters,full_queue=np.arange(30*3).reshape(30,3),
        downstream_occupancy=np.ones((30,3))*75,unfinished_start=np.arange(30))
    fs,_=features(arrays,20)
    changed={k:v.copy()for k,v in arrays.items()}
    for k in ('full_queue','downstream_occupancy','unfinished_start'):changed[k][10:]+=10000
    changed['second_counters'][150:]+=10000
    for name,x in features(changed,20)[0].items():np.testing.assert_array_equal(fs[name][:10],x[:10])
    ts=targets(arrays,20,8)
    assert ts['pending'][0]==np.arange(120).mean()
    assert ts['queued_proxy'][0]==arrays['full_queue'][1:9].sum(1).mean()
    try:targets({**arrays,'second_counters':counters[:300]},20,8)
    except ValueError:pass
    else:raise AssertionError('Incomplete labels were accepted')
    assert average_precision([0,1,0,1],[0,0,0,0])==.5
    assert average_precision([0,0],[1,2])is None
    assert average_precision([0,1],[0,1])==1.
    x=np.arange(150,dtype=float).reshape(30,5)/100;y=np.arange(30,dtype=float)
    before=torch.get_rng_state().clone()
    pred=fit_heads(x,y,x[:5],steps=15)
    assert torch.equal(before,torch.get_rng_state())
    again=fit_heads(x,y,np.concatenate([x[:5],np.ones((1,5))*1e6]),steps=15)
    for name,q in pred.items():
        np.testing.assert_allclose(q,again[name][:5],atol=1e-6)
        assert np.isfinite(q).all()
        if q.shape[1]>1:assert (np.diff(q,axis=1)>=0).all()
    atom=metrics(np.zeros((10,17)),np.zeros(10),0,'distribution')
    assert atom['q80_coverage']==1 and atom['q80_strict_coverage']==0 and atom['q80_calibration_violation']==0
    assert atom['pr_auc_ap']is None
    assert metrics(pred['single_q80'],y[:5],10,'single_q80')['crps']is None
    point=metrics(np.ones((2,1))*2,np.array([1,3]),2,'mean')
    assert point['crps']==1
    # Compare the archived scalar TD(lambda) target to the mean of distributional GAE.
    import importlib.util,sys
    def load(name,path):
        spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
    dis=load('_disppo_traffic_math',ROOT/'disppo.py')
    q=torch.arange(7*2*17,dtype=torch.float32).reshape(7,2,17)/500
    rewards=torch.arange(12,dtype=torch.float32).reshape(6,2)/20
    adv,td=dis.distributional_gae(rewards,q[:-1],q[-1],.95,.95)
    sadv,std=dis.distributional_gae(rewards,q[:-1].mean(-1,keepdim=True),q[-1].mean(-1,keepdim=True),.95,.95)
    torch.testing.assert_close(td.mean(-1),std[...,0]);torch.testing.assert_close(adv,sadv)
    assert not torch.cuda.is_initialized()
    return dict(syntax=True,conservation_accounting=True,causal_history_boundaries=True,
        complete_future_windows=True,train_only_scaling=True,quantiles_monotone=True,
        probe_training_preserves_global_rng=True,scalar_and_distribution_mean_td_targets_equal=True,
        pr_auc_ties_and_missing_classes=True,zero_mass_quantile_coverage_interval=True,
        single_quantile_has_no_fabricated_crps=True,cuda_initialized=False)


def main():
    cpu_environment()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'results/checks')
    p.add_argument('--runtime',action='store_true');a=p.parse_args();output=output_path(a.output)
    if output.exists():p.error('Use a fresh --output for verification')
    began=time.monotonic();before=production_hashes();checks=numerical()
    print('[PASS] numerical, causal, calibration and target checks',flush=True)
    if a.runtime:
        from collect import execute
        replay=output/'runtime'
        options=dict(device='cpu',require_original_match=False,smoke=True,methods=['baseline','disppo'],
            seeds=[1000,1600],seconds=120,continuation=60,passive_check=True)
        protocol=execute(replay,options)
        record_paths=sorted((replay/'trials').glob('*.json'))
        if len(record_paths)!=4:raise AssertionError('Incomplete runtime smoke')
        hashes={str(f):sha(f)for f in record_paths}
        execute(replay,options)
        assert hashes=={str(f):sha(f)for f in record_paths}
        for f in record_paths:
            d=read(f);assert d['passive_check']and d['model_tensors_unchanged']
            assert not d['ray_initialized']and not d['cuda_initialized']and d['optimizer_updates']==0
        try:execute(replay,{**options,'continuation':75})
        except ValueError:checks['changed_resume_protocol_rejected']=True
        else:raise AssertionError('Changed protocol accepted')
        checks.update(real_SUMO_both_original_models=True,passive_probes_leave_actions_rewards_probabilities_exact=True,
            sequential_rng_restoration_and_cache=True,continuation_vs_original_cutoff_prefix_and_rng_exact=True,
            ray_initialized=False,optimizer_updates=0)
    if before!=production_hashes():raise RuntimeError('Production inputs changed during checks')
    checks['production_code_and_config_unchanged']=True
    write(output/'checks.json',dict(status='passed',checks=checks,code=code_hashes(),wall_seconds=time.monotonic()-began))
    print('[PASS]',output/'checks.json',f'{time.monotonic()-began:.1f}s',flush=True)


if __name__=='__main__':main()

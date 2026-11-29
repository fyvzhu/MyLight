"""Short CPU checks, real SUMO/PPO/checkpoints, no Ray cluster or CUDA context."""
import argparse
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent


def local_worker(args):
    study = args.study.resolve()
    source = study/'source'
    sys.path.insert(0, str(source))
    os.nice(10)
    import torch
    import ray
    torch.set_num_threads(1)
    from model_io import capture_rng, restore_rng
    import driver_unicorn as driver
    runner = driver.Runner.__ray_metadata__.modified_class.__ray_actor_class__

    class Method:
        def __init__(self, proxy, name):
            self.proxy, self.name = proxy, name
        def remote(self, *a, **kw):
            outer = capture_rng()
            restore_rng(self.proxy.state)
            try:
                result = getattr(self.proxy.instance, self.name)(*a, **kw)
                self.proxy.state = capture_rng()
                return result
            finally:
                restore_rng(outer)

    class Proxy:
        def __init__(self, *a):
            outer = capture_rng()
            try:
                self.instance = runner(*a)
                self.state = capture_rng()
            finally:
                restore_rng(outer)
        def __getattr__(self, name):
            return Method(self, name)

    class LocalRunner:
        remote = staticmethod(lambda *a: Proxy(*a))

    # Check-only transport substitute. Production/manual tests still use private Ray.
    driver.Runner = LocalRunner
    ray.init = lambda **kw: None
    ray.get = lambda value: value
    ray.kill = lambda *a, **kw: None
    ray.shutdown = lambda: None
    sys.argv = [str(source/'experiment_entry.py'), '--case',str(args.case), '--mode','train',
                '--reference',str(study/'reference'), '--stop-after',str(args.until)]
    import runpy
    runpy.run_path(str(source/'experiment_entry.py'), run_name='__main__')
    assert not ray.is_initialized() and not torch.cuda.is_initialized()
    print('[Check] real local Runner/PPO/lifecycle passed without Ray/CUDA', flush=True)


def equal(a, b):
    import torch
    import numpy as np
    if isinstance(a, torch.Tensor):
        assert torch.equal(a,b), 'Tensor mismatch'
    elif isinstance(a,np.ndarray):
        assert np.array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            equal(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            equal(x,y)
    else:
        assert a==b, (a,b)


def unit_checks():
    import numpy as np
    from adapter import future_targets, pooled_features, combine_with_cost
    import torch
    costs = np.arange(1., 11.)*15*2
    target, valid = future_targets(costs, 15, 2, [2,4])
    assert target.shape == (9,1,2) and valid[:,0,0].sum()==9 and valid[:,0,1].sum()==7
    np.testing.assert_allclose(target[:7,0,1], np.log1p([np.mean(np.arange(i+1,i+5)) for i in range(7)]), rtol=1e-6)
    assert not valid[7:,0,1].any()
    changed, _ = future_targets(np.r_[costs[:4],costs[4:]*10],15,2,[2,4])
    np.testing.assert_array_equal(changed[0], target[0])
    f = torch.arange(2*4*3*2,dtype=torch.float32).reshape(2*4,3,2).requires_grad_()
    mask = torch.zeros(2,4,3);mask[:,:,2]=1
    pooled = pooled_features(f, mask, 2)
    assert pooled.shape==(2,2,4)
    pooled.sum().backward()
    assert f.grad[:,2].count_nonzero()==0 and torch.isfinite(f.grad).all()
    # Distinct Worker groups remain separate; node order is irrelevant within a Worker.
    permuted = f.detach().reshape(2,4,3,2)[:,[1,0,3,2]].reshape(8,3,2)
    torch.testing.assert_close(pooled.detach(),pooled_features(permuted,mask,2))
    jobs = [(([torch.full((2,2,1),float(i)), torch.full((2,1,2),float(i)),
                 torch.ones(2,1,2,dtype=torch.bool)],None),None,{'id':i}) for i in (1,9)]
    def native(jobs):
        jobs.reverse()
        return [torch.cat([j[0][0][0] for j in jobs],1)],None
    buffers, _ = combine_with_cost(native)(jobs)
    assert buffers[0][0,:,0].tolist()==[9,9,1,1] and buffers[1][0,:,0].tolist()==[9,1]
    # Gate checks must reject apparent ATT gains obtained by sacrificing completion.
    from analyze import choose
    metrics = {'ATT':100.,'AWT':50.,'AQL':1.,'Queue Length':1.,'completed_vehicles':100.,
               'unfinished':0.,'pending':0.,'unfinished_vehicle_seconds':0.}
    fixture = {m:{1:dict(metrics)} for m in ('baseline','disppo','disppo_cost_aux')}
    fixture['disppo_cost_aux'][1]['ATT']=90.
    fixture['disppo_cost_aux'][1]['completed_vehicles']=95.
    assert choose(fixture)['recommended_method'] is None
    fixture['disppo_cost_aux'][1]['completed_vehicles']=100.
    assert choose(fixture)['recommended_method']=='disppo_cost_aux'
    return {'full_future_window_labels':True, 'missing_suffix_masked':True,
            'shuffled_workers_keep_cost_labels_aligned':True,
            'worker_pooling_and_legal_phase_mask':True,'completion_gate_rejects_false_ATT_winner':True}


def head_parity(source):
    """Dormant heads must not alter original weights, forward values or RNG."""
    import torch
    from model_io import capture_rng, restore_rng
    import cost_adapter
    from models.Unicorn import Unicorn
    before = capture_rng()
    augmented = Unicorn([4,3],2,5,1e-4,2e-4,ppo_variant='disppo')
    after = capture_rng()
    attach = cost_adapter.attach_head
    restore_rng(before)
    cost_adapter.attach_head = lambda network: None
    try:
        native = Unicorn([4,3],2,5,1e-4,2e-4,ppo_variant='disppo')
    finally:
        cost_adapter.attach_head = attach
    equal(after,capture_rng())
    for name, value in native.state_dict().items():
        equal(value,augmented.state_dict()[name])
    x = [torch.randn(3,2,4,3),torch.randn(3,2,2,4),torch.randn(3,2,2,5),torch.zeros(3,2,2)]
    neighbors = torch.randn(3,2,4)
    state = capture_rng()
    with torch.no_grad():
        a = augmented.forward_v(*x,None,neighbors)
        arng = capture_rng()
        restore_rng(state)
        b = native.forward_v(*x,None,neighbors)
    equal(a,b)
    equal(arng,capture_rng())
    print('[Check] dormant head preserves original weights, forward outputs and RNG exactly',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--study',type=Path)
    parser.add_argument('--case',type=Path)
    parser.add_argument('--until',type=int)
    parser.add_argument('--head-parity',action='store_true',help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.head_parity:
        sys.path.insert(0,str(args.study.resolve()/'source'))
        import torch
        torch.set_num_threads(1)
        return head_parity(args.study/'source')
    if args.worker:
        return local_worker(args)
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    from run import prepare, verify, isolation, ROOT, SUITE, METHODS, invoke, stream_process
    from suite_common import inventory, read, write
    out = (args.output or SUITE/'results'/('cost_aux_check_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if not out.is_relative_to(ROOT/'tests'):
        raise ValueError('Check output must be under tests/')
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = {'status':'running','performance_evidence':False,'ray_cluster_started':False,'cuda_initialized':False}
    before = inventory(ROOT)
    try:
        result.update(unit_checks())
        study = out/'study'
        p = prepare(study,'cpu',True)
        print(f'[Check] frozen smoke study: {study}',flush=True)
        invoke(study,study/'cases/baseline_seed_0','reference')
        base_env = {**os.environ,'PYTHONDONTWRITEBYTECODE':'1','SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0'),
                    'UNICORN_EXPERIMENT_DEVICE':'cpu','PYTHONPATH':str(study/'source')}
        parity_env = {**base_env,'UNICORN_SETTINGS_JSON':json.dumps(read(study/'cases/disppo_seed_0/config.json'))}
        stream_process([sys.executable,'-B','-u',str(HERE/'check.py'),'--head-parity','--study',str(study)],
                       cwd=study/'source',env=parity_env,log=out/'dormant_parity.log')
        result['dormant_head_original_weights_forward_and_rng_exact']=True
        def train(case, until):
            cfg, exp = read(case/'config.json'), read(case/'experiment.json')
            env = {**base_env,'UNICORN_SETTINGS_JSON':json.dumps(cfg),'UNICORN_EXPERIMENT_CASE':json.dumps(exp)}
            stream_process([sys.executable,'-B','-u',str(HERE/'check.py'),'--worker','--study',str(study),
                            '--case',str(case),'--until',str(until)],cwd=study/'source',env=env,log=out/(case.name+f'_{until}.log'))
        for method in METHODS:
            train(study/'cases'/f'{method}_seed_0',2)
        result['real_sumo_all_three_arms_two_full_sequence_updates'] = True
        import torch
        checkpoints = {}
        for method in METHODS:
            case = study/'cases'/f'{method}_seed_0'
            files = list((case/'train/models/checkpoints').glob('*.pkl'))
            assert len(files)==1 and files[0].name=='checkpoint_00000002.pkl'
            checkpoints[method] = torch.load(files[0],map_location='cpu')
        candidate = checkpoints['disppo_cost_aux']
        state = candidate['model_state_dict']
        assert state['critic_network.cost_calibrated'].item() and state['critic_network.cost_coefficient'].item()>0
        assert state['critic_network.cost_updates'].item()==2
        assert not checkpoints['disppo']['model_state_dict']['critic_network.cost_calibrated'].item()
        assert any(not torch.equal(state[k],checkpoints['disppo']['model_state_dict'][k]) for k in state if k.startswith('critic_network.cost_head.'))
        logs = [json.loads(s) for s in (study/'cases/disppo_cost_aux_seed_0/cost_losses.jsonl').read_text().splitlines()]
        assert len(logs)==2 and logs[0]['valid_windows_per_horizon']==[39,37]
        assert abs(logs[0]['weighted_cost_to_value_gradient_ratio']-.1)<1e-6
        result['candidate_head_optimized_and_weight_calibrated_once']=True
        result['rotating_complete_checkpoints_and_head_optimizer_saved']=True
        resumed = study/'cases/disppo_cost_aux_resumed_seed_0'
        resumed.mkdir()
        for name in ('config.json','experiment.json'):
            shutil.copy2(study/'cases/disppo_cost_aux_seed_0'/name,resumed/name)
        train(resumed,1)
        # Inject uncommitted/truncated diagnostic records: resume must roll them back.
        with (resumed/'cost_losses.jsonl').open('a') as stream:
            stream.write(json.dumps({'completed_updates':2})+'\n'+'{"completed_updates":')
        train(resumed,2)
        actual = torch.load(resumed/'train/models/checkpoints/checkpoint_00000002.pkl',map_location='cpu')
        equal(candidate['model_state_dict'],actual['model_state_dict'])
        for key in ('optimizers','rng','workers'):
            equal(candidate['training_state'][key],actual['training_state'][key])
        result['resume_matches_continuous_model_adam_rng_and_sampler']=True
        assert len((resumed/'cost_losses.jsonl').read_text().splitlines())==2
        result['uncommitted_cost_diagnostics_rolled_back']=True
        # Exercise native endpoint evaluation plus the full extended diagnostic/report path.
        trainer = __import__('run').legacy()
        for method in METHODS:
            trainer.train_arm(study,p,method,2)
        __import__('run').execute(study,p,2,'diagnose')
        result['endpoint_evaluation_extended_returns_report_and_no_forced_winner']=True
        probe_file = study/'stages/2/probes/disppo_cost_aux/screening_45001_21.json'
        timestamp = probe_file.stat().st_mtime_ns
        __import__('run').execute(study,p,2,'diagnose')
        assert probe_file.stat().st_mtime_ns==timestamp
        result['evaluation_cache_resume']=True
        verify(study)
        isolation(study,p)
        assert inventory(ROOT)==before
        result['production_inputs_unchanged']=True
        for name in ('report.md','report.json'):
            shutil.copy2(study/'stages/2'/name,out/name)
        for name in ('protocol.json','isolation.json'):
            shutil.copy2(study/name,out/name)
        shutil.copy2(study/'cases/disppo_cost_aux_seed_0/cost_losses.jsonl',out/'cost_losses.jsonl')
        for method in METHODS:
            case = study/'cases'/f'{method}_seed_0'
            for name in ('initialization.json','first_rollout.json'):
                shutil.copy2(case/name,out/(method+'_'+name))
        # Keep evidence and logs; do not accumulate hundreds of MB of smoke checkpoints.
        shutil.rmtree(study)
        result['temporary_smoke_models_removed']=True
        result['status']='passed'
    except BaseException as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        result['wall_seconds']=time.monotonic()-started
        write(out/'results.json',result)
    print(json.dumps(result,indent=2),flush=True)
    print(f'[Check results] {out}',flush=True)


if __name__=='__main__':
    main()

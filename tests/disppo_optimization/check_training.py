"""CPU-only checks of four arms, stage evaluation, pairing and full training recovery."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def unit_worker(source):
    sys.path.insert(0, str(source))
    import torch
    from types import SimpleNamespace
    from models.Unicorn import Unicorn
    from parameters import NETWORK_PARAMS as P, TRAIN_PARAMS
    from runner_unicorn import Runner
    from variants import hybrid_update
    from driver_unicorn import calculate_gradients_ma_ppo
    from model_io import capture_rng, restore_rng
    from harness import equal
    from study_common import queue_score, best_record
    torch.set_num_threads(1)
    TRAIN_PARAMS.NUM_META_AGENTS = 1
    torch.manual_seed(27)
    base = Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='unicorn')
    torch.manual_seed(27)
    hybrid = Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='disppo')
    for name, tensor in base.state_dict().items():
        equal(tensor, hybrid.state_dict()[name])
    t, n, phases = 7, 2, 5
    obs = torch.randn(t,n,12,8)
    phase = torch.randint(0,2,(t,n,phases,12)).float()
    attr = torch.randn(t,n,phases,55)
    mask = torch.zeros(t,n,phases)
    mask[:,0,3:] = 1
    neighbors = torch.randn(t,n,12)
    with torch.no_grad():
        dist = torch.distributions.Categorical(base(obs,phase,attr,mask,None)[0])
        actions = dist.sample()
        logs = dist.log_prob(actions)
    rewards = -torch.rand(t,n)
    experience = [list(obs),list(actions),rewards.tolist(),list(logs),list(mask),list(phase),list(attr),list(neighbors)]
    cls = Runner.__ray_metadata__.modified_class.__ray_actor_class__
    buffers = []
    seed = capture_rng()
    for network in (base,hybrid):
        instance = object.__new__(cls)
        instance.local_network = network
        instance.experience_buffers = experience
        instance.return_buffers = [[] for _ in range(10)]
        instance.sampled_policies = None
        instance.env = SimpleNamespace(tls_list=['a','b'])
        instance.device = 'cpu'
        restore_rng(seed)
        instance.calculate_advantage_values()
        buffers.append(instance.return_buffers)
    equal(buffers[0],buffers[1][:10])
    assert len(buffers[1])==11
    seed = capture_rng()
    calculate_gradients_ma_ppo(base,'cpu',buffers[0])
    restore_rng(seed)
    hybrid_update(calculate_gradients_ma_ppo,{'method':'hybrid_zero','eta':0.})(hybrid,'cpu',buffers[1])
    for name, tensor in base.state_dict().items():
        equal(tensor,hybrid.state_dict()[name])
    equal(base.actor_optimizer.state_dict(),hybrid.actor_optimizer.state_dict())
    paired = dict(hybrid.critic_network.named_parameters())
    for name, parameter in base.critic_network.named_parameters():
        equal(base.critic_optimizer.state[parameter], hybrid.critic_optimizer.state[paired[name]])
    for method, eta in [('hybrid_low',.1),('hybrid_high',1.)]:
        torch.manual_seed(27)
        network=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='disppo')
        hybrid_update(calculate_gradients_ma_ppo,{'method':method,'eta':eta})(network,'cpu',buffers[1])
        assert network.critic_network.quantile_head.delta.weight.grad.abs().sum()>0
    reference={'episodes':[{'seed':s,'Trip Completion Rate':.8} for s in (1,2)]}
    report={'episodes':[{'seed':s,'Trip Completion Rate':.9,'Queue Length':2.,'completed_vehicles':10} for s in (1,2)]}
    assert queue_score(report,reference)==(2.,None)
    report['episodes'][1]['Trip Completion Rate']=.7
    assert queue_score(report,reference)[0] is None
    assert best_record([{'update':1,'queue':2.},{'update':2,'queue':2.}], 'queue')['update']==1
    assert not torch.cuda.is_initialized()
    print('[PASS] eta=0 scalar sampling/GAE, Actor/Critic updates and Adam exact; positive eta and selectors',flush=True)


def checkpoint(case):
    import torch
    path=sorted((case/'train/models/checkpoints').glob('checkpoint_*.pkl'))[-1]
    return torch.load(path,map_location='cpu')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration',type=Path,default=HERE/'results/hybrid_calibration/results.json')
    parser.add_argument('--output',type=Path,default=HERE/'results/training_checks')
    parser.add_argument('--unit-source',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--skip-full-horizon',action='store_true',help='Development only; full horizon is checked by default')
    args=parser.parse_args()
    if args.unit_source:
        unit_worker(args.unit_source)
        return
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    from run import prepare,verify,invoke,execute,pairing
    from study_common import METHODS,inventory,read,sha,write
    from harness import equal
    started=time.monotonic()
    before=inventory(ROOT)
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    result={'status':'running','device':'cpu','performance_evidence':False}
    try:
        with tempfile.TemporaryDirectory(prefix='studies_',dir=output) as temp:
            root=Path(temp)
            study=root/'smoke'; study.mkdir()
            protocol=prepare(study,[73],updates=2,seconds=600,interval=1,smoke=True,
                             calibration=args.calibration,device='cpu',workers=6)
            first=study/'cases/baseline_seed_73'
            env={**os.environ,'PYTHONPATH':str(study/'source'),'PYTHONDONTWRITEBYTECODE':'1',
                 'UNICORN_SETTINGS_JSON':json.dumps(read(first/'config.json')),
                 'UNICORN_EXPERIMENT_CASE':json.dumps({'method':'hybrid_zero','eta':0.})}
            subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--unit-source',str(study/'source')],
                           cwd=study/'source',env=env,check=True,timeout=180)
            result['eta_zero_native_update_and_scalar_sampling_exact']=True
            execute(study,protocol,2,evaluate_test=True)
            assert set(pairing(study,[73]))=={'73'}
            for method in METHODS:
                case=study/'cases'/f'{method}_seed_73'
                saved=checkpoint(case)
                assert saved['completed_updates']==2 and len(saved['training_state']['workers'])==6
                assert read(case/'first_rollout.json')['shape'][:2]==[39,150]
                assert 'test_experiment' in saved['training_state']['contract']
                shutil.copyfile(case/'train.log',output/f'{method}_train.log')
            shutil.copytree(study/'reports',output/'smoke_reports')
            result['four_arms_six_workers_real_training_and_both_evaluation_splits']=True
            result['initialization_and_first_rollout_paired']=True
            # Four-round fixed budgets, no pause-dependent changes to selection times.
            straight=root/'straight'; staged=root/'staged'
            for folder in (straight,staged):
                folder.mkdir()
                prepare(folder,[73],updates=4,seconds=600,interval=1,smoke=True,
                        calibration=args.calibration,device='cpu',workers=6)
                shutil.copytree(study/'reference',folder/'reference')
            for method in ('hybrid_low','hybrid_high'):
                a=straight/'cases'/f'{method}_seed_73'
                b=staged/'cases'/f'{method}_seed_73'
                print(f'[Recovery] {method}: continuous four vs two + restore + two',flush=True)
                invoke(straight,a,'train',stop_after=4,timeout=600)
                invoke(staged,b,'train',stop_after=2,timeout=600)
                archived={p.name:sha(p) for p in (b/'stages/2/endpoints').glob('*.pkl')}
                invoke(staged,b,'train',stop_after=4,timeout=600)
                expected,actual=checkpoint(a),checkpoint(b)
                equal(expected['model_state_dict'],actual['model_state_dict'])
                for key in ('optimizers','rng','workers','comparison','selection'):
                    equal(expected['training_state'][key],actual['training_state'][key])
                assert archived=={p.name:sha(p) for p in (b/'stages/2/endpoints').glob('*.pkl')}
                (b/'stages/4/endpoints/final.pkl').unlink()
                invoke(staged,b,'train',stop_after=4,timeout=180)
                assert (b/'stages/4/endpoints/final.pkl').exists()
                invoke(staged,b,'evaluate','final',stage=2,timeout=180)
            result['both_hybrids_resume_weights_optimizers_rng_workers_and_selectors_exact']=True
            result['older_stage_preserved_and_missing_export_repaired']=True
            if not args.skip_full_horizon:
                full=root/'full'; full.mkdir()
                prepare(full,[73],updates=1,seconds=3600,interval=1,smoke=True,
                        calibration=args.calibration,device='cpu',workers=6)
                case=full/'cases/hybrid_high_seed_73'
                invoke(full,case,'reference',timeout=180)
                invoke(full,case,'train',stop_after=1,timeout=900)
                assert read(case/'first_rollout.json')['shape'][:2]==[239,150]
                assert checkpoint(case)['completed_updates']==1
                shutil.copyfile(case/'train.log',output/'full_hybrid_high.log')
                result['six_workers_3600_seconds_239_steps_native_six_epoch_hybrid_update']=True
            # Frozen experiment edits are rejected independently of YAML settings.
            bad=first/'experiment.json'; original=bad.read_text(); bad.write_text(original+' ')
            try:
                verify(study)
            except ValueError:
                result['changed_experiment_rejected']=True
            else:
                raise AssertionError('Modified experiment accepted')
            finally:
                bad.write_text(original)
            verify(study)
        result.update(status='passed',production_inputs_unchanged=inventory(ROOT)==before)
        assert result['production_inputs_unchanged']
    except Exception as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        result['wall_seconds']=time.monotonic()-started
        write(output/'results.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()

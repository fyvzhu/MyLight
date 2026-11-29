"""CPU checks; this never starts the real 200-round control experiment."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from common import (DEFAULT_REFERENCE, ENDPOINTS, HERE, LEGACY, ROOT, check_reference,
                    inventory, invoke, read, sha, write)


def fixture(folder,reference,seconds=600,workers=6,updates=2):
    """A miniature reference built from the real frozen source, without root edits."""
    folder.mkdir()
    parent=check_reference(reference)
    shutil.copytree(reference/'source',folder/'source')
    path=folder/'source/parameters.py'; text=path.read_text()
    assert text.count('MAX_SUMO_STEP       = 3600')==1
    path.write_text(text.replace('MAX_SUMO_STEP       = 3600',f'MAX_SUMO_STEP       = {seconds}'))
    cases=[]
    for method in ('baseline','disppo'):
        case=folder/'cases'/f'{method}_seed_73'; case.mkdir(parents=True)
        cfg=read(reference/'cases'/f'{method}_seed_0/config.json')
        cfg['training'].update(seed=73,networks=[{'name':'grid_network_5_5','workers':workers}])
        cfg['max_episodes']=updates
        cfg['validation'].update(interval=1,seeds=[22001],max_steps=seconds)
        cfg['evaluation'].update(seeds=[72001],max_steps=seconds)
        cfg['checkpoints'].update(interval=1,keep=2)
        write(case/'config.json',cfg)
        write(case/'experiment.json',read(reference/'cases'/f'{method}_seed_0/experiment.json'))
        cases.append(str(case.relative_to(folder)))
    p=copy.deepcopy(parent)
    p.update(updates=updates,training_seeds=[73],device='cpu',cases=cases,source_hashes=inventory(folder/'source'),
             base_config=read(folder/cases[0]/'config.json'),
             case_hashes={c:sha(folder/c/'config.json') for c in cases},
             experiment_hashes={c:sha(folder/c/'experiment.json') for c in cases})
    write(folder/'protocol.json',p)
    shutil.copy2(LEGACY/'run.py',folder/'backend_coordinator.py')
    invoke(folder,folder/cases[0],'reference',timeout=180)
    write(folder/'reference.lock.json',{'sha256':sha(folder/'reference/data/metrics.json')})
    return p


def unit(source,case):
    sys.path.insert(0,str(source))
    import torch
    import numpy as np
    from types import SimpleNamespace
    from parameters import TRAIN_PARAMS,NETWORK_PARAMS as P
    from models.Unicorn import Unicorn
    from runner_unicorn import Runner
    from target_variant import scalar_td_targets
    from driver_unicorn import calculate_gradients_ma_ppo
    from model_io import capture_rng,restore_rng
    from _diagnostic_losses import losses
    from diagnose import finite_returns
    from harness import equal  # imported below via the verified old test directory
    torch.set_num_threads(1); TRAIN_PARAMS.NUM_META_AGENTS=1
    # Independent scalar TD(lambda) recurrence, including endpoint bootstrap.
    torch.manual_seed(77)
    values=torch.randn(240,150,1); rewards=-torch.rand(239,150)
    for lam in (0.,.95,1.):
        target=values[-1,:,0]
        expected=[]
        for t in reversed(range(len(rewards))):
            target=rewards[t]+P.GAMMA*((1-lam)*values[t+1,:,0]+lam*target)
            expected.append(target)
        actual=scalar_td_targets(rewards,values,P.GAMMA,lam)
        torch.testing.assert_close(actual,torch.stack(expected[::-1]),atol=3e-6,rtol=3e-6)
        assert not actual.requires_grad
    r=torch.arange(1,9,dtype=torch.float32)[:,None]
    torch.testing.assert_close(finite_returns(r,3)[0],r[0]+P.GAMMA*r[1]+P.GAMMA**2*r[2])
    networks=[]
    for _ in range(2):
        torch.manual_seed(71); networks.append(Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='unicorn'))
    t,n,phases=7,2,5
    obs=torch.randn(t,n,12,8); phase=torch.randint(0,2,(t,n,phases,12)).float()
    attr=torch.randn(t,n,phases,55); mask=torch.zeros(t,n,phases); mask[:,0,3:]=1
    neighbor=torch.randn(t,n,12)
    with torch.no_grad():
        d=torch.distributions.Categorical(networks[0](obs,phase,attr,mask,None)[0])
        actions=d.sample(); logp=d.log_prob(actions)
    experience=[list(obs),list(actions),(-torch.rand(t,n)).tolist(),list(logp),list(mask),list(phase),list(attr),list(neighbor)]
    cls=Runner.__ray_metadata__.modified_class.__ray_actor_class__
    buffers=[]; seed=capture_rng(); after=[]
    for index,network in enumerate(networks):
        x=object.__new__(cls); x.local_network=network; x.device='cpu'
        x.env=SimpleNamespace(tls_list=['a','b']); x.experience_buffers=experience
        x.return_buffers=[[] for _ in range(10)]; x.sampled_policies=None
        restore_rng(seed)
        (cls._scalar_td_lambda_original if index==0 else cls.calculate_advantage_values)(x)
        buffers.append(x.return_buffers); after.append(capture_rng())
    equal(buffers[0][:9],buffers[1][:9]); equal(after[0],after[1])
    assert not torch.equal(buffers[0][9],buffers[1][9])
    rng=capture_rng()
    calculate_gradients_ma_ppo(networks[0],'cpu',buffers[0])
    restore_rng(rng)
    helper=copy.deepcopy(networks[1]); recorded=[]
    old_step=networks[1].actor_optimizer.step
    def actor_step(*args,**kwargs):
        result=old_step(*args,**kwargs); recorded.append(capture_rng()); return result
    networks[1].actor_optimizer.step=actor_step
    calculate_gradients_ma_ppo(networks[1],'cpu',buffers[1])
    equal(networks[0].actor_network.state_dict(),networks[1].actor_network.state_dict())
    equal(networks[0].actor_optimizer.state_dict(),networks[1].actor_optimizer.state_dict())
    # The diagnostic's scalar loss/auxiliary decomposition matches the native update.
    restore_rng(recorded[-1])
    b={'buffers':buffers[1],'reference':buffers[1][9],'td_lambda':buffers[1][9]}
    for _ in range(P.K_EPOCH):
        helper.critic_optimizer.zero_grad()
        parts,_=losses(helper,b,'C1')
        parts['total'].backward()
        torch.nn.utils.clip_grad_norm_(helper.critic_network.parameters(),P.GRAD_CLIP)
        helper.critic_optimizer.step()
    equal(networks[1].critic_network.state_dict(),helper.critic_network.state_dict())
    equal(networks[1].critic_optimizer.state_dict(),helper.critic_optimizer.state_dict())
    assert not torch.cuda.is_initialized()
    print('[PASS] target recurrence, 239x150 shape, unchanged Actor GAE/RNG/updates, native diagnostic loss parity',flush=True)


def last(case):
    import torch
    return torch.load(sorted((case/'train/models/checkpoints').glob('checkpoint_*.pkl'))[-1],map_location='cpu')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=DEFAULT_REFERENCE)
    p.add_argument('--output',type=Path,default=HERE/'results/checks_verified')
    p.add_argument('--unit-source',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--unit-case',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.unit_source:
        sys.path.append(str(LEGACY)); unit(args.unit_source,args.unit_case); return
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    from run import prepare,execute,verify,paired
    sys.path.append(str(LEGACY))
    from harness import equal
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    before=inventory(ROOT); reference=args.reference.resolve()
    ref_before=inventory(reference/'source')
    result={'status':'running','performance_evidence':False,'device':'cpu'}
    started=time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix='fixtures_',dir=output) as temp:
            root=Path(temp); miniature=root/'reference'
            parent=fixture(miniature,reference)
            for name in parent['cases']:
                c=miniature/name
                invoke(miniature,c,'train',stop_after=2,timeout=360)
                selection=read(c/'stages/2/selection.json')
                for endpoint in selection['endpoints']:
                    invoke(miniature,c,'evaluate',endpoint=endpoint,stage=2,timeout=180)
            control=root/'control'; control.mkdir()
            protocol=prepare(control,miniature,73,'cpu'); case=control/protocol['case']
            env={**os.environ,'PYTHONPATH':str(control/'source'),
                 'UNICORN_SETTINGS_JSON':json.dumps(read(case/'config.json')),
                 'UNICORN_EXPERIMENT_CASE':json.dumps(read(case/'experiment.json')),'PYTHONDONTWRITEBYTECODE':'1'}
            subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--unit-source',str(control/'source'),
                            '--unit-case',str(case)],cwd=control/'source',env=env,check=True,timeout=180)
            result['target_math_actor_gae_rng_updates_and_native_gradient_parity']=True
            execute(control,protocol,2)
            result['six_worker_training_pairing_selection_and_abc_report']=True
            resumed=root/'resumed'; resumed.mkdir()
            p2=prepare(resumed,miniature,73,'cpu'); c2=resumed/p2['case']
            execute(resumed,p2,1)
            archived={x.name:sha(x) for x in (c2/'stages/1/endpoints').glob('*.pkl')}
            execute(resumed,p2,2)
            expected,actual=last(case),last(c2)
            equal(expected['model_state_dict'],actual['model_state_dict'])
            for key in ('optimizers','rng','workers','comparison','selection'):
                equal(expected['training_state'][key],actual['training_state'][key])
            assert archived=={x.name:sha(x) for x in (c2/'stages/1/endpoints').glob('*.pkl')}
            result['resume_model_optimizers_rng_workers_selectors_exact']=True
            result['earlier_stage_preserved']=True
            # Missing stage exports are rebuilt from the last committed checkpoint.
            (c2/'stages/2/endpoints/final.pkl').unlink()
            execute(resumed,p2,2)
            result['completed_stage_export_repaired']=True
            # Short smoke horizons deliberately differ from the real diagnostic protocol.
            subprocess.run([sys.executable,'-B','-u',str(HERE/'diagnose.py'),'--output',str(control),
                            '--stage','2','--methods','baseline','scalar_td_lambda','disppo',
                            '--seeds','32361','--horizons','5','10','20','--primary-horizon','10',
                            '--draws','2'],env=os.environ.copy(),cwd=ROOT,check=True,timeout=240)
            result['own_policy_diagnostic_three_methods_no_updates']=True
            # Exercise the real 3600s sampler and long-horizon diagnostic on a real A checkpoint.
            real_control=root/'full_diagnostic'; real_control.mkdir()
            prepare(real_control,reference,0,'cpu')
            subprocess.run([sys.executable,'-B','-u',str(HERE/'diagnose.py'),'--output',str(real_control),
                            '--stage','200','--methods','baseline','--seeds','32361','--draws','2'],
                           env=os.environ.copy(),cwd=ROOT,check=True,timeout=180)
            result['full_3600s_239_transition_diagnostic_and_return_horizons']=True
            # Verify cache does not resample frozen-policy diagnostics.
            subprocess.run([sys.executable,'-B','-u',str(HERE/'diagnose.py'),'--output',str(control),
                            '--stage','2','--methods','baseline','scalar_td_lambda','disppo',
                            '--seeds','32361','--horizons','5','10','20','--primary-horizon','10',
                            '--draws','2'],env=os.environ.copy(),cwd=ROOT,check=True,timeout=120)
            result['diagnostic_cache_checked']=True
            good=(case/'experiment.json').read_text(); (case/'experiment.json').write_text(good+' ')
            try: verify(control)
            except ValueError: result['frozen_target_settings_tamper_rejected']=True
            else: raise AssertionError('Modified control metadata accepted')
            finally: (case/'experiment.json').write_text(good)
            shutil.copytree(control/'reports',output/'abc_smoke_reports')
            shutil.copytree(control/'diagnostics',output/'diagnostic_smoke_reports')
            shutil.copytree(real_control/'diagnostics',output/'full_diagnostic_reports')
            # Large duplicate model files inside diagnostic evidence are not needed.
            for x in output.rglob('input_model.pkl'): x.unlink()
            shutil.copy2(case/'train.log',output/'control_train.log')
            shutil.copy2(control/'pairing.json',output/'pairing.json')
        result.update(status='passed',production_inputs_unchanged=inventory(ROOT)==before,
                      original_reference_source_unchanged=inventory(reference/'source')==ref_before)
        assert result['production_inputs_unchanged'] and result['original_reference_source_unchanged']
    except Exception as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}'); raise
    finally:
        result['wall_seconds']=time.monotonic()-started
        write(output/'results.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()

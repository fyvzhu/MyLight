"""CPU short checks for all six arms, parallel scheduling and exact full-state resume."""
import argparse
import asyncio
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import time


def equal(a,b):
    import torch,numpy as np
    if isinstance(a,torch.Tensor):assert torch.equal(a,b),'Tensor mismatch'
    elif isinstance(a,np.ndarray):assert np.array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)


def local_worker(args):
    """Only this check replaces Ray transport; real sampling/PPO/validation still execute."""
    sys.path.insert(0,str(args.study/'source'));os.nice(10)
    import torch,ray
    from model_io import capture_rng,restore_rng
    import driver_unicorn as driver
    torch.set_num_threads(1)
    runner=driver.Runner.__ray_metadata__.modified_class.__ray_actor_class__
    class Method:
        def __init__(self,proxy,name):self.proxy,self.name=proxy,name
        def remote(self,*a,**kw):
            outer=capture_rng();restore_rng(self.proxy.state)
            try:
                result=getattr(self.proxy.instance,self.name)(*a,**kw)
                self.proxy.state=capture_rng();return result
            finally:restore_rng(outer)
    class Proxy:
        def __init__(self,*a):
            outer=capture_rng()
            try:self.instance=runner(*a);self.state=capture_rng()
            finally:restore_rng(outer)
        def __getattr__(self,name):return Method(self,name)
    class Local:
        remote=staticmethod(lambda *a:Proxy(*a))
    driver.Runner=Local;ray.init=lambda **kw:None;ray.get=lambda x:x;ray.kill=lambda *a,**kw:None;ray.shutdown=lambda:None
    if args.pairing_only:os.environ['DISPPO_PAIRING_ONLY']='1'
    sys.argv=[str(args.study/'source/experiment_entry.py'),'--case',str(args.case),'--mode','train',
              '--reference',str(args.study/'reference'),'--stop-after',str(args.until)]
    import runpy
    runpy.run_path(str(args.study/'source/experiment_entry.py'),run_name='__main__')
    assert not ray.is_initialized() and not torch.cuda.is_initialized()


def math_worker(args):
    sys.path.insert(0,str(args.study/'source'))
    import torch,ray
    torch.set_num_threads(1)
    from long_adapter import cost_returns_advantages,pool_state,congestion_weights,update_function
    from model_io import capture_rng,restore_rng
    from models.Unicorn import Unicorn
    from parameters import NETWORK_PARAMS as P
    import driver_unicorn as driver
    # Real Actor class cloudpickle round-trip, without starting a Ray cluster.
    cls=driver.Runner.__ray_metadata__.modified_class
    assert callable(ray.cloudpickle.loads(ray.cloudpickle.dumps(cls)).calculate_advantage_values)
    adv,tar,violation=cost_returns_advantages([1.,2.,3.],torch.zeros(3,1),1.,1,1,1.)
    torch.testing.assert_close(tar,torch.tensor([[6.],[5.]]));torch.testing.assert_close(adv,tar);assert violation==5.
    obs=torch.zeros(4,3,2);obs[2:,1,0]=30;obs[3,2,1]=.9
    weights=congestion_weights(obs);assert abs(float(weights.mean())-1)<1e-6 and weights.max()>1
    assert torch.equal(congestion_weights(torch.zeros_like(obs)),torch.ones(4,3))
    network=Unicorn([4,3],2,5,1e-4,2e-4,ppo_variant='disppo')
    t=5;state=torch.randn(t,2,4,3);phase=torch.randn(t,2,3,4);attrs=torch.randn(t,2,3,5);mask=torch.zeros(t,2,3)
    neighbors=torch.randn(t,2,4)
    captured=[]
    h=network.critic_network.gru.register_forward_hook(lambda m,x,y:captured.append(y[0]+x[0]))
    rng=capture_rng()
    with torch.no_grad():
        q=network.forward_v(state,phase,attrs,mask,None,neighbors)[0]
        c1=network.critic_network.constraint_value(pool_state(captured.pop(),1))
        restore_rng(rng);network.forward_v(state,phase,attrs,mask,None,neighbors+10)
        c2=network.critic_network.constraint_value(pool_state(captured.pop(),1))
    h.remove();assert torch.equal(c1,c2),'Cost baseline must not depend on current neighbor actions'
    with torch.no_grad():
        probabilities=network(state,phase,attrs,mask,None)[0]
        actions=torch.distributions.Categorical(probabilities).sample()
        logp=torch.distributions.Categorical(probabilities).log_prob(actions)
    buffers=[state,actions,logp,mask,phase,attrs,state*.8,neighbors,
             torch.arange(t*2,dtype=torch.float32).reshape(t,2),q-.5,q,
             torch.zeros(t,2,2),torch.ones(t,1)*.1,torch.ones(t,1),torch.zeros(t,1)]
    native=copy.deepcopy(network);augmented=copy.deepcopy(network)
    rng=capture_rng();expected=driver.calculate_gradients_ma_ppo(native,'cpu',buffers)
    after=capture_rng();restore_rng(rng)
    result=update_function(driver.calculate_gradients_ma_ppo,{'method':'disppo','congestion_percentile':.8,'congestion_weight':3.},args.study/'math_control.jsonl')(augmented,'cpu',buffers)
    equal(expected,result);equal(after,capture_rng())
    for name,value in native.state_dict().items():
        if name!='critic_network.long_updates':equal(value,augmented.state_dict()[name])
    equal(native.actor_optimizer.state_dict(),augmented.actor_optimizer.state_dict())
    equal(native.critic_optimizer.state_dict(),augmented.critic_optimizer.state_dict())
    assert not ray.is_initialized() and not torch.cuda.is_initialized()
    print('[Math checks] finite terminal cost; state-only baseline; dormant-control PPO+Adam+RNG exact; Ray class serialization passed',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path);parser.add_argument('--study',type=Path);parser.add_argument('--case',type=Path)
    parser.add_argument('--until',type=int);parser.add_argument('--local-worker',action='store_true')
    parser.add_argument('--math-worker',action='store_true');parser.add_argument('--pairing-only',action='store_true')
    parser.add_argument('--real-ray',action='store_true',help='Short real private-Ray integration instead of local check transport')
    args=parser.parse_args()
    if args.local_worker:return local_worker(args)
    if args.math_worker:return math_worker(args)
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    from run import ROOT,SUITE,prepare,verify,execute,child_env,METHODS,CANDIDATES,stream_process,read,write
    from scheduler import pool
    out=(args.output or SUITE/'results'/('final2500_check_'+datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    if not out.is_relative_to(ROOT/'tests'):raise ValueError('Check output under tests/ required')
    out.mkdir(parents=True,exist_ok=False);started=time.monotonic();result={'status':'running','performance_evidence':False,'real_ray':args.real_ray}
    try:
        study=out/'study';p=prepare(study,'cpu',True)
        env=child_env(study,read(study/'cases/disppo_seed_0/config.json'),read(study/'cases/disppo_seed_0/experiment.json'),cpu=True)
        stream_process([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--math-worker','--study',str(study)],
                       cwd=study/'source',env=env,log=out/'math.log')
        result['finite_cost_return_state_only_baseline_and_unchanged_control']=True
        if not args.real_ray:os.environ['DISPPO_LOCAL_CHECK']='1'
        execute(study,p,2,4)
        assert read(study/'cases/baseline_seed_0/preflight.json')=={'optimizer_updates':0,'captured_update':0}
        scheduler=read(study/'stages/2/parallel/scheduler.json')
        assert scheduler['maximum_active_children']==4
        assert [e['name'] for e in scheduler['events'] if e['event']=='start'][:4]==list(CANDIDATES)
        result['four_candidates_concurrent_and_two_controls_automatic']=True
        result['zero_update_pairing_preflight_and_all_six_real_PPO_updates']=True
        import torch
        expected={}
        for method in METHODS:
            case=study/'cases'/f'{method}_seed_0';files=list((case/'train/models/checkpoints').glob('*.pkl'))
            assert len(files)==1 and files[0].name=='checkpoint_00000002.pkl'
            expected[method]=torch.load(files[0],map_location='cpu')
            assert int(expected[method]['model_state_dict']['critic_network.long_updates'])==2
            assert len((case/'mechanism.jsonl').read_text().splitlines())==2
        result['single_complete_rotating_checkpoint']=True
        # Replay each mechanism with an interruption at update 1, in parallel.
        def jobs(until):
            result=[]
            for method in CANDIDATES:
                case=study/'cases'/f'{method}_resumed_seed_0'
                if not case.exists():
                    case.mkdir()
                    for name in ('config.json','experiment.json'):shutil.copy2(study/'cases'/f'{method}_seed_0'/name,case/name)
                env=child_env(study,read(case/'config.json'),read(case/'experiment.json'),cpu=True)
                env['UNICORN_EXPERIMENT_DEVICE']='cpu'
                command=[sys.executable,'-B','-u',str(study/'test_code/check.py'),'--local-worker','--study',str(study),
                         '--case',str(case),'--until',str(until)]
                result.append({'name':method,'command':command,'cwd':str(study/'source'),'env':env})
            return result
        if not args.real_ray:
            asyncio.run(pool(jobs(1),4,out/'resume_1'))
            for method in CANDIDATES:
                with (study/'cases'/f'{method}_resumed_seed_0/mechanism.jsonl').open('a') as stream:
                    stream.write('{"completed_updates":2}\n{"partial":')
            asyncio.run(pool(jobs(2),4,out/'resume_2'))
            for method in CANDIDATES:
                case=study/'cases'/f'{method}_resumed_seed_0'
                actual=torch.load(case/'train/models/checkpoints/checkpoint_00000002.pkl',map_location='cpu')
                equal(expected[method]['model_state_dict'],actual['model_state_dict'])
                for key in ('optimizers','rng','workers'):equal(expected[method]['training_state'][key],actual['training_state'][key])
                assert len((case/'mechanism.jsonl').read_text().splitlines())==2
            result['all_four_mechanisms_exact_resume_model_adam_ema_dual_rng_workers']=True
        # Re-run only cached report/evaluations, without more PPO updates.
        before=(study/'stages/2/probes/congestion_weighted/screening_55001_21.json').stat().st_mtime_ns
        execute(study,p,2,4)
        assert (study/'stages/2/probes/congestion_weighted/screening_55001_21.json').stat().st_mtime_ns==before
        result['cached_resume_no_extra_PPO_or_SUMO']=True
        verify(study);assert read(study/'isolation.json')['production_code_unchanged']
        for name in ('report.md','report.json'):shutil.copy2(study/'stages/2'/name,out/name)
        for name in ('protocol.json','isolation.json'):shutil.copy2(study/name,out/name)
        for method in METHODS:
            shutil.copy2(study/'cases'/f'{method}_seed_0/mechanism.jsonl',out/(method+'_mechanism.jsonl'))
        shutil.copy2(study/'stages/2/parallel/scheduler.json',out/'scheduler.json')
        shutil.rmtree(study);result.update(status='passed',production_code_unchanged=True,temporary_models_removed=True)
    except BaseException as error:
        result.update(status='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        result['wall_seconds']=time.monotonic()-started;write(out/'results.json',result)
    print(json.dumps(result,indent=2),flush=True);print(f'[Check results] {out}',flush=True)


if __name__=='__main__':main()

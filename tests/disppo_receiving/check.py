"""Short CPU math/native-equivalence and real SUMO/PPO/recovery integration checks."""
import argparse
import copy
import os
from pathlib import Path
import shutil
import sys
import time

from common import HERE,ROOT,prepare,verify,read,write,inventory,launch,sha


def equal(a,b):
    import torch,numpy as np
    if isinstance(a,torch.Tensor):assert torch.equal(a.cpu(),b.cpu()),'Tensor mismatch'
    elif isinstance(a,np.ndarray):assert np.array_equal(a,b),'Array mismatch'
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b,(a,b)


def math(study):
    sys.path.insert(0,str(study/'source'))
    import numpy as np,torch,ray
    import driver_unicorn as driver
    from models.Unicorn import Unicorn
    from models.Unicorn_native import Unicorn as Native
    from model_io import capture_rng,restore_rng
    from receiving_adapter import initialize,update,combine
    from receiving_features import phase_summary,Features
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    parent=torch.load(study/'inputs/parent.pkl',map_location='cpu',weights_only=False)
    initial_rng=capture_rng()
    plain=Native([12,8],2,55,1e-4,2e-4,ppo_variant='disppo');native_rng=capture_rng()
    restore_rng(initial_rng)
    augmented=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='disppo')
    equal(native_rng,capture_rng())
    for k,v in plain.state_dict().items():equal(v,augmented.state_dict()[k])
    native=Native([12,8],2,55,1e-4,2e-4,ppo_variant='disppo')
    native.load_state_dict(parent['model_state_dict'])
    for o,s in zip((native.actor_optimizer,native.critic_optimizer),parent['training_state']['optimizers']):o.load_state_dict(copy.deepcopy(s))
    before=capture_rng()
    r0=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='disppo');initialize(r0,parent)
    # Full original Adam moments remain intact; only the additional group is new.
    equal(native.actor_optimizer.state_dict(),r0.actor_optimizer.state_dict())
    equal(native.critic_optimizer.state_dict()['state'],r0.critic_optimizer.state_dict()['state'])
    equal(native.critic_optimizer.state_dict()['param_groups'],r0.critic_optimizer.state_dict()['param_groups'][:1])
    t,n,ph=4,4,5
    state=torch.randn(t,n,12,8)*.1;phase=torch.rand(t,n,ph,12);attrs=torch.rand(t,n,ph,55)
    mask=torch.zeros(t,n,ph);mask[:,:,-1]=1;neighbors=torch.zeros(t,n,12)
    rng=capture_rng()
    with torch.no_grad():
        q=native.forward_v(state,phase,attrs,mask,None,neighbors,num_meta=2)[0]
        pi=native(state,phase,attrs,mask,None,num_meta=2)[0]
        actions=torch.distributions.Categorical(pi).sample();logp=torch.distributions.Categorical(pi).log_prob(actions)
    f=torch.randn(t,n,ph,40)*.2;f[:,:,-1]=0
    for mode in ('r0','r1','r2'):
        m=copy.deepcopy(r0);m.critic_network.receiving.method=mode;m.critic_network.receiving.context=f
        restore_rng(rng)
        with torch.no_grad():actual=m.forward_v(state,phase,attrs,mask,None,neighbors,num_meta=2)[0]
        equal(q,actual)
    buffers=[state,actions,logp,mask,phase,attrs,state*.9,neighbors,
        torch.arange(t*n,dtype=torch.float32).reshape(t,n)/10,q-.25,q]
    rng=capture_rng();expected=driver.calculate_gradients_ma_ppo(native,'cpu',buffers);after=capture_rng()
    restore_rng(rng);result=update(driver.calculate_gradients_ma_ppo,r0,'cpu',buffers+[f])
    equal(expected,result);equal(after,capture_rng())
    for name,value in native.state_dict().items():equal(value,r0.state_dict()[name])
    equal(native.actor_optimizer.state_dict(),r0.actor_optimizer.state_dict())
    equal(native.critic_optimizer.state_dict()['state'],r0.critic_optimizer.state_dict()['state'])
    for mode in ('r1','r2'):
        m=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='disppo');initialize(m,parent)
        head=m.critic_network.receiving;head.method=mode
        restore_rng(rng);update(driver.calculate_gradients_ma_ppo,m,'cpu',buffers+[f])
        for name,value in native.actor_network.state_dict().items():equal(value,m.actor_network.state_dict()[name])
        assert head.net[-1].weight.detach().norm()>0,'New head did not train'
        assert head.context is None
        # Physical/history gradients enter the main value path, never the Actor.
        for param in m.parameters():param.grad=None
        x=f.clone().requires_grad_();head.context=x
        pred=m.forward_v(state,phase,attrs,mask,None,neighbors,num_meta=2)[0]
        pred.mean().backward();assert all(p.grad is None for p in m.actor_network.parameters())
        assert torch.isfinite(pred).all()and(pred.diff(dim=-1)>=0).all()
        assert x.grad[:,:,-1].abs().sum()==0,'Illegal-phase gradients leaked'
        if mode=='r1':assert x.grad[...,8:].abs().sum()==0
        else:assert x.grad[...,8:].abs().sum()>0
        head.context=None
    # Validate the actual shuffled Worker order, not a separately shuffled feature list.
    jobs=[([[torch.full((2,2),float(i))for _ in range(11)]+[torch.full((2,2,5,40),float(i))],None],np.zeros(3),{'id':i})for i in range(2)]
    b,_=combine(driver.get_global_train_buffer,jobs)
    assert torch.equal(b[0],b[-1][:,:,0,0])
    # Physics definition: upstream queue alone does not imply usable receiving space.
    lane={'in':(.8,1.,0.,100.),'out':(.7,0.,1.,100.)}
    v=phase_summary([('in','out')],[1.],lane,False,0)
    assert v[4]==0 and np.isclose(v[5],.8)and v[1]==0 and v[2]==1
    lane['out']=(0.,1.,0.,100.);v=phase_summary([('in','out')],[1.],lane,True,4)
    assert np.isclose(v[4],.8)and v[5]==0 and v[6]==1 and v[7]==.5
    # Real Ray class serialization, without starting a Ray service.
    cls=driver.Runner.__ray_metadata__.modified_class
    assert callable(ray.cloudpickle.loads(ray.cloudpickle.dumps(cls)).calculate_advantage_values)
    assert not torch.cuda.is_initialized()and not ray.is_initialized()
    write(study/'math_checks.json',dict(status='passed',native_r0_PPO_Adam_RNG_exact=True,
        full_parent_Adam_preserved=True,zero_initial_value_predictions_all_arms_equal=True,
        module_initialization_preserves_native_weights_and_rng=True,
        first_batch_Actor_updates_equal=True,current_only_history_gradient_zero=True,
        history_gradient_active=True,illegal_phase_gradient_zero=True,quantiles_ordered=True,
        shuffled_Worker_alignment=True,receiving_physics_cases=True,Ray_class_serialization=True,
        CUDA_initialized=False,Ray_initialized=False))


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--output',type=Path,default=HERE/'results/checks_verified')
    a.add_argument('--study',type=Path);a.add_argument('--math-worker',action='store_true');a.add_argument('--runtime',action='store_true')
    a.add_argument('--ray-smoke',action='store_true',help='Also check one update with an actual private CPU Ray cluster')
    args=a.parse_args()
    if args.math_worker:return math(args.study)
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    output=args.output.resolve()
    if output.exists():raise ValueError('Use a fresh check output')
    before=inventory(ROOT);started=time.monotonic();study=output/'study';p=prepare(study,'cpu',True)
    launch(study,p,'check.py',['--math-worker','--study',study],cpu=True,log=output/'math.log')
    checks=read(study/'math_checks.json')
    if args.runtime:
        from run import execute
        execute(study,2,'cpu',True,True)
        import torch
        r0=read(study/'cases/r0/paired_rollout.json')
        for mode in ('r1','r2'):assert read(study/f'cases/{mode}/paired_rollout.json')==r0
        import numpy as np
        with np.load(study/'cases/r2/first_features.npz')as data:
            f=data['features'];assert len(f)>=9
            for block,lag in enumerate((1,2,4,8),1):
                np.testing.assert_array_equal(f[:lag,...,block*8:(block+1)*8],np.zeros_like(f[:lag,...,:8]))
                np.testing.assert_array_equal(f[lag:,...,block*8:(block+1)*8],f[lag:,...,:8]-f[:-lag,...,:8])
        checks['real_rollout_15_30_60_120_second_history_exact']=True
        # Roll back only OWN temporary R2 fixtures to the retained update1 and replay update2.
        case=study/'cases/r2';file=case/'train/models/checkpoints/checkpoint_00000002.pkl'
        straight=torch.load(file,map_location='cpu',weights_only=False)
        file.unlink();file.with_suffix('.json').unlink();shutil.rmtree(case/'stages/2')
        launch(study,p,'entry.py',['--study',study,'--method','r2','--until',2,'--local-check'],method='r2',cpu=True,log=output/'resume.log')
        resumed=torch.load(file,map_location='cpu',weights_only=False)
        equal(straight['model_state_dict'],resumed['model_state_dict'])
        for key in ('optimizers','rng','workers'):equal(straight['training_state'][key],resumed['training_state'][key])
        checks['full_state_update2_resume_exact']=True
        # Simulate interruption between atomic checkpoint write and sidecar commit.
        file.with_suffix('.json').unlink()
        # Repeated completed stage must not sample, update, or replace cached endpoints.
        actor_sha=sha(case/'stages/2/final.pkl')
        launch(study,p,'entry.py',['--study',study,'--method','r2','--until',2,'--local-check'],method='r2',cpu=True,log=output/'cached.log')
        assert actor_sha==sha(case/'stages/2/final.pkl')
        assert file.with_suffix('.json').exists()
        checks.update(real_SUMO_three_arms_six_epoch_PPO=True,actual_two_Worker_pairing=True,
                      validation_and_development_and_reference_evaluation=True,completed_stage_idempotent=True,
                      complete_orphan_checkpoint_recovered=True)
    if args.ray_smoke:
        ray_study=output/'private_ray';rp=prepare(ray_study,'cpu',True)
        launch(ray_study,rp,'entry.py',['--study',ray_study,'--method','r0','--until',1],cpu=True,log=output/'private_ray.log')
        assert (ray_study/'cases/r0/stages/1/complete.json').exists()
        checks['actual_private_CPU_Ray_sampling_PPO_validation_commit']=True
        launch(ray_study,rp,'entry.py',['--study',ray_study,'--method','r1','--until',2],method='r1',cpu=True,log=output/'private_ray_r1.log')
        import torch
        actual=torch.load(ray_study/'cases/r1/train/models/checkpoints/checkpoint_00000002.pkl',map_location='cpu',weights_only=False)
        expected=torch.load(study/'cases/r1/train/models/checkpoints/checkpoint_00000002.pkl',map_location='cpu',weights_only=False)
        equal(actual['model_state_dict'],expected['model_state_dict'])
        for k in ('optimizers','rng','workers'):equal(actual['training_state'][k],expected['training_state'][k])
        checks['actual_R1_private_Ray_vs_local_model_Adam_RNG_exact']=True
    if inventory(ROOT)!=before:raise RuntimeError('Production inputs changed during checks')
    checks.update(production_unchanged=True,wall_seconds=time.monotonic()-started,performance_evidence=False)
    write(output/'checks.json',checks);print('[PASS]',output/'checks.json',flush=True)


if __name__=='__main__':main()

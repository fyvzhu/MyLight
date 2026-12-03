"""Real native CPU sampling / backward-only integration; never takes an optimizer step."""
import argparse
import copy
import json
from pathlib import Path
import sys


def execute(folder,full):
    sys.path.insert(0,str(folder/'source'))
    import numpy as np
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import parameters as P
    P.TRAIN_PARAMS.USE_GPU=False;P.TRAIN_PARAMS.NUM_GPU=0
    import driver_unicorn as driver
    import lab_runtime as runtime
    from model_io import weights_snapshot,atomic_save,capture_rng,restore_rng
    from evaluation import seed_policy
    from utils import set_env
    from run_paths import RunPaths
    from lab_common import write
    seed_policy(P.TRAIN_PARAMS.SEED)
    run=RunPaths(folder/'train','train','Unicorn')
    for path in (run.model,run.simulation,run.tensorboard):path.mkdir(parents=True,exist_ok=True)
    env=set_env(None,run)
    model=driver.Unicorn(env.tls_obs_space,env.tls_all_agent_space,env.tls_int_attr_space,
                         P.NETWORK_PARAMS.A_LR_Q,P.NETWORK_PARAMS.C_LR_Q)
    initial=weights_snapshot(model,env,'Unicorn',0)
    atomic_save(initial,run.model/'sampling_weights.pth')
    head=getattr(model.actor_network,'mpa',None)
    params=sum(p.numel() for p in head.parameters()) if head is not None else 0
    # No Ray service or GPU is required for a zero-update native Runner check.
    base=driver.Runner.__ray_metadata__.modified_class.__ray_actor_class__
    root_rng=capture_rng();jobs=[];worker_states=[]
    count=1 if full else P.TRAIN_PARAMS.NUM_META_AGENTS
    for worker_id in range(count):
        worker=base(worker_id,run)
        try:
            jobs.append(worker.job(1));worker_states.append(worker.sampling_state())
            assert all(torch.equal(v,worker.local_network.state_dict()[k]) for k,v in initial['model_state_dict'].items())
        finally:
            if worker.env.simulator.isLoaded():worker.env.simulator.close()
    restore_rng(root_rng)
    report=dict(ppo_updates=0,optimizer_steps=0,worker_rollouts=count,seconds_per_rollout=3600 if full else 150,
                native_sampling_weights_unchanged=True,learned_branch_parameters=params,
                traffic=[job[2]['lab_summary'] for job in jobs],cuda_initialized=False)
    if not full:
        buffers,_=driver.get_global_train_buffer(jobs)
        saved=copy.deepcopy(model.state_dict());steps={'actor':0,'critic':0}
        def disabled(role):
            def call(*args,**kwargs):steps[role]+=1
            return call
        actor_step=model.actor_optimizer.step;critic_step=model.critic_optimizer.step
        model.actor_optimizer.step=disabled('actor');model.critic_optimizer.step=disabled('critic')
        runtime.METHOD.prepare(model,{},8)
        try:
            wrapped=runtime.engine.modified_ppo(driver.calculate_gradients_ma_ppo)
            values=wrapped(model,torch.device('cpu'),buffers)
            runtime.METHOD.after_update(model)
            probe_stats=dict(runtime.METHOD.stats)
            runtime.METHOD.steps=0
        finally:model.actor_optimizer.step=actor_step;model.critic_optimizer.step=critic_step
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in saved.items())
        assert all(np.isfinite(float(v)) for v in values)
        assert steps==dict(actor=P.NETWORK_PARAMS.K_EPOCH,critic=P.NETWORK_PARAMS.K_EPOCH)
        if head is not None:
            assert head.output.weight.grad is not None and torch.isfinite(head.output.weight.grad).all()
            assert float(head.output.weight.grad.norm())>0
        # Persist a full native recovery contract at update 0, then restore it.
        import training
        payload=weights_snapshot(model,env,'Unicorn',0)
        payload['lab']=dict(method=runtime.METHOD.SPEC)
        payload['training_state']=dict(contract=training.training_contract('Unicorn'),
            optimizers=[model.actor_optimizer.state_dict(),model.critic_optimizer.state_dict()],
            rng=capture_rng(),workers=worker_states,lab=runtime.METHOD.extra_state(model))
        atomic_save(payload,folder/'zero_update_recovery.pkl')
        recovered=torch.load(folder/'zero_update_recovery.pkl',map_location='cpu',weights_only=False)
        restored=driver.Unicorn(env.tls_obs_space,env.tls_all_agent_space,env.tls_int_attr_space,
            P.NETWORK_PARAMS.A_LR_Q,P.NETWORK_PARAMS.C_LR_Q)
        restored.load_state_dict(recovered['model_state_dict'])
        for opt,state in zip((restored.actor_optimizer,restored.critic_optimizer),recovered['training_state']['optimizers']):opt.load_state_dict(state)
        runtime.METHOD.restore_extra(restored,recovered['training_state']['lab'])
        assert all(torch.equal(v,restored.state_dict()[k]) for k,v in saved.items())
        restore_rng(recovered['training_state']['rng'])
        assert torch.equal(torch.get_rng_state(),recovered['training_state']['rng']['torch'])
        report.update(native_actor_critic_backward_passes=steps,backward_losses_finite=True,
                      parameters_unchanged_after_backward=True,zero_update_checkpoint_restore=True,
                      real_training_continuation_equivalence_tested=False)
        report['mechanism_diagnostics']=probe_stats
    assert not torch.cuda.is_initialized()
    write(folder/'zero_update_checks.json',report)
    print('[Zero-update check]',folder/'zero_update_checks.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True);parser.add_argument('--full',action='store_true')
    a=parser.parse_args();execute(a.case.resolve(),a.full)

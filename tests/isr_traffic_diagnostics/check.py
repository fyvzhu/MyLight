"""Meaningful correctness checks plus optional real four-arm SUMO/Ray smoke."""
import argparse
import copy
import io
import json
import os
from pathlib import Path
import sys
import time

for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name] = '1'

from common import HERE, ROOT, METHODS, inventory, freeze, command, case_dir, read_json, write_json, digest
from support import legacy, load_module


def check_objectives(gpu=False):
    import yaml
    config = yaml.safe_load((ROOT/'config.yaml').read_text())
    config.update(ppo_variant='unicorn',advanced_vae=False,aes=False,clipping='fixed_clipping')
    config['training'] = dict(mode='single',seed=0,networks=[dict(name='grid_network_5_5',workers=1)])
    os.environ['UNICORN_SETTINGS_JSON'] = json.dumps(config)
    sys.path.insert(0,str(ROOT))
    import numpy as np
    import torch
    import driver_unicorn as driver
    from model_io import capture_rng,restore_rng
    from evaluation import seed_policy
    from mechanism import Auxiliary,DEFAULTS,instrument,traffic_features,selected_mu,select_phase,validate_sequence
    from diagnostics import future_pair,auc_score,actor_policy
    previous_checks = load_module('previous_equality_helpers',ROOT/'tests/isr_prediction/check.py')
    equal = previous_checks.equal
    torch.set_num_threads(1)
    device = torch.device('cuda' if gpu else 'cpu')
    t,n,m,p = (239,25,12,5) if gpu else (7,3,12,4)
    seed_policy(771)
    def make_model():
        return driver.Unicorn([m,8],n,55,1e-4,2e-4,ppo_variant='unicorn').to(device)
    model = make_model()
    obs = torch.randn(t+1,n,m,8,device=device)
    actions = torch.randint(p-1,(t,n),device=device)
    phase = torch.randn(t,n,p,m,device=device)
    attrs = torch.randn(t,n,p,55,device=device)
    mask = torch.zeros(t,n,p,device=device);mask[...,-1]=1
    buffers = [obs[:-1],actions,torch.full((t,n),-1.2,device=device),mask,phase,attrs,
               obs[1:],torch.zeros(t,n,m,device=device),torch.randn(t,n,device=device),torch.randn(t,n,device=device)]
    validate_sequence(buffers[0],buffers[6],phase,attrs,mask,actions)
    try:
        validate_sequence(buffers[0].flip(0),buffers[6],phase,attrs,mask,actions)
    except ValueError:pass
    else:raise AssertionError('Broken sequence accepted')
    bad = actions.clone();bad[0,0]=p-1
    try:validate_sequence(buffers[0],buffers[6],phase,attrs,mask,bad)
    except ValueError:pass
    else:raise AssertionError('Illegal phase accepted')
    # Exact native baseline equality, including Adam and random streams.
    initial = copy.deepcopy(model.state_dict())
    native,hooked = make_model(),make_model()
    native.load_state_dict(initial);hooked.load_state_dict(initial)
    rng = capture_rng()
    driver.calculate_gradients_ma_ppo(native,device,buffers)
    expected_rng = capture_rng()
    restore_rng(rng)
    helper = Auxiliary(hooked.actor_network,'baseline',DEFAULTS).to(device)
    helper.begin(buffers,device)
    instrument(driver.calculate_gradients_ma_ppo,helper)(hooked,device,buffers)
    helper.finish()
    equal(native.state_dict(),hooked.state_dict())
    equal(native.actor_optimizer.state_dict(),hooked.actor_optimizer.state_dict())
    equal(native.critic_optimizer.state_dict(),hooked.critic_optimizer.state_dict())
    equal(expected_rng,capture_rng())
    # Free Nats zero exactly reproduces native KL sum value/gradient; floor cuts
    # only vectors below threshold, not batch-size normalization or the Critic.
    floor_helper = Auxiliary(model.actor_network,'free_nats',{**DEFAULTS,'free_nats':0.})
    mu = torch.randn(5,3,20,device=device,dtype=torch.double,requires_grad=True)
    logvar = torch.randn_like(mu,requires_grad=True)*.1
    pred = torch.randn(5,3,96,device=device,dtype=torch.double)
    target = torch.randn_like(pred)
    native_vae = (pred-target).square().mean()-.5*(1+logvar-mu.square()-logvar.exp()).sum()
    replacement = floor_helper.vae(native_vae,pred,mu,logvar,target)
    torch.testing.assert_close(native_vae,replacement,atol=1e-12,rtol=1e-12)
    for a,b in zip(torch.autograd.grad(native_vae,(mu,logvar),retain_graph=True),torch.autograd.grad(replacement,(mu,logvar))):
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    zero_mu = torch.full((2,20),1e-3,device=device,requires_grad=True)
    lv = torch.zeros_like(zero_mu,requires_grad=True)
    floor_helper.config['free_nats']=.1
    floored = floor_helper.vae(None,pred[:2,0],zero_mu,lv,target[:2,0])
    assert all(torch.equal(g,torch.zeros_like(g)) for g in torch.autograd.grad(floored,(zero_mu,lv)))
    # Grounded gamma=0 target must be actual next traffic features, not next mu.
    helper = Auxiliary(model.actor_network,'traffic_td',{**DEFAULTS,'td_discount':0.}).to(device)
    helper.begin(buffers,device)
    grads = torch.autograd.grad(helper.prediction_loss(),list(model.parameters()),allow_unused=True)
    used = [name for (name,_),g in zip(model.named_parameters(),grads) if g is not None]
    assert used and all(name.startswith(('actor_network.linear_vae.','actor_network.linear_mean.')) for name in used),used
    assert sum(float(g.square().sum()) for g in grads if g is not None)>1e-10
    assert all(not p.requires_grad and p.grad is None for module in helper.targets() for p in module.parameters())
    with torch.no_grad():
        for parameter in helper.predictor.parameters():parameter.zero_()
    expected = traffic_features(buffers[6][:-1]).square().mean()
    torch.testing.assert_close(helper.prediction_loss(),expected)
    # Full six-epoch update for EVERY arm, with exact save/reload continuation.
    for method in METHODS[1:]:
        active = make_model();active.load_state_dict(initial)
        rng = capture_rng()
        helper = Auxiliary(active.actor_network,method,DEFAULTS).to(device)
        equal(rng,capture_rng())
        def update(net,aux):
            aux.begin(buffers,device)
            instrument(driver.calculate_gradients_ma_ppo,aux)(net,device,buffers)
            if aux.active:assert aux.last['max_epoch_aux_to_ppo_gradient_ratio']<=.050001
            aux.finish()
        update(active,helper)
        checkpoint = dict(model=active.state_dict(),helper=helper.state_dict(),
            actor=active.actor_optimizer.state_dict(),critic=active.critic_optimizer.state_dict(),rng=capture_rng())
        stream = io.BytesIO();torch.save(checkpoint,stream);stream.seek(0)
        checkpoint = torch.load(stream,map_location='cpu')
        update(active,helper);expected_rng=capture_rng()
        restored=make_model();restored.load_state_dict(checkpoint['model'])
        restored.actor_optimizer.load_state_dict(checkpoint['actor'])
        restored.critic_optimizer.load_state_dict(checkpoint['critic'])
        recovered=Auxiliary(restored.actor_network,method,DEFAULTS).to(device)
        recovered.load_state_dict(checkpoint['helper'])
        restore_rng(checkpoint['rng']);update(restored,recovered)
        equal(active.state_dict(),restored.state_dict());equal(helper.state_dict(),recovered.state_dict())
        equal(active.actor_optimizer.state_dict(),restored.actor_optimizer.state_dict())
        equal(active.critic_optimizer.state_dict(),restored.critic_optimizer.state_dict())
        equal(expected_rng,capture_rng())
    # Horizon indexing and event degeneracy are easy places for false success.
    toy=dict(obs=np.arange(6).reshape(6,1,1,1),next_obs=np.arange(1,7).reshape(6,1,1,1))
    a,b,length=future_pair(toy,60)
    assert length==3 and a[0,0,0,0]==0 and b[0,0,0,0]==4
    assert auc_score([0,1],[0,1])==1 and auc_score([0,1],[1,1])==.5 and auc_score([0,0],[0,1]) is None
    # Hook cleanup and equal RNG consumption for each intervention.
    values = {k:v.detach().cpu().numpy() for k,v in zip(('obs','actions','old_logp','mask','phase','attrs'),buffers[:6])}
    actor = make_model().actor_network
    rng=capture_rng();pi,mu,_=actor_policy(actor,values);equal(rng,capture_rng())
    again,_,_=actor_policy(actor,values);assert torch.equal(pi,again)
    for mode in ('mean','zero','noise_only'):
        changed,_,_=actor_policy(actor,values,mode)
        assert torch.isfinite(changed).all() and (changed[...,-1]==0).all()
    assert not actor.linear_mean._forward_hooks and not actor.policy_layer._forward_pre_hooks
    return dict(device=str(device),native_baseline_weights_adam_rng_exact=True,
        count_preserving_kl_value_and_gradient=True,free_nats_cuts_only_below_floor=True,
        grounded_td_target_and_gradient_boundaries=True,all_arms_exact_resume=True,
        every_epoch_auxiliary_cap=.05,horizon_indexing=True,degenerate_events_not_success=True,
        intervention_rng_masks_and_hook_cleanup=True,steps=t,junctions=n)


def runtime_checks(folder):
    study=folder/'smoke'
    before=inventory(ROOT)
    snapshots={}
    for until in (1,2):
        command([HERE/'run.py','--study',study,'--smoke','--until',until],cwd=ROOT,
                env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),log=folder/f'runtime_{until}.log',label=f'smoke-{until}')
    import torch
    for method in METHODS:
        stage=case_dir(study,method,0)/'stages/2'
        assert (stage/'traffic.json').exists() and (stage/'representation.json').exists()
        path=next((case_dir(study,method,0)/'train/models/checkpoints').glob('*.pkl'))
        saved=torch.load(path,map_location='cpu')
        assert saved['completed_updates']==saved['training_state']['isr_prediction']['completed_updates']==2
        assert read_json(stage/'complete.json')['completed_updates']==2
        snapshots[method]=digest(path)
    command([HERE/'run.py','--study',study,'--smoke','--until',2],cwd=ROOT,
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),log=folder/'idempotent.log',label='smoke-idempotent')
    for method in METHODS:
        path=next((case_dir(study,method,0)/'train/models/checkpoints').glob('*.pkl'))
        assert digest(path)==snapshots[method]
    assert read_json(study/'reports/stage_2/report.json')['recommendation']=='no_supported_improved_candidate'
    assert inventory(ROOT)==before
    return dict(real_four_arm_sumo_ray=True,paired_first_rollout=True,real_validation_and_probes=True,
        resume_and_idempotence=True,smoke_never_performance_evidence=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',action='store_true')
    parser.add_argument('--runtime',action='store_true')
    parser.add_argument('--output',type=Path,default=HERE/'results/checks')
    args=parser.parse_args()
    started=time.monotonic();before=inventory(ROOT)
    result=dict(cpu=check_objectives())
    print('[PASS] CPU equivalence, all arms, exact recovery, traffic labels and gradient cap',flush=True)
    if args.gpu:
        result['gpu']=check_objectives(True)
        print('[PASS] CUDA full 239x25 sequence',flush=True)
    if args.runtime:result['runtime']=runtime_checks(args.output)
    assert inventory(ROOT)==before
    result.update(production_inputs_unchanged=True,new_dependencies=[],wall_seconds=time.monotonic()-started)
    write_json(args.output/'checks.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()

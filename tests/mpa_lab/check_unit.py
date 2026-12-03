"""CPU structural/gradient checks; no optimizer steps, simulator or PPO updates."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import copy
import json
from pathlib import Path
import sys
import torch
from movement import MovementResidual,attach_actor,compare_reference
from common import HERE,ROOT,write

CFG=dict(dim=16,heads=4,residual_bound=.25,pool_weights=[1.,.5,.25],initialization_seed=30817)


def inputs():
    valid=torch.tensor([[1,1,1,0],[1,1,0,0]],dtype=torch.bool)
    counts=torch.tensor([[2,2,1,1],[1,1,1,1]],dtype=torch.float64)
    raw=torch.randn(2,4,8,dtype=torch.float64)
    phase=torch.tensor([[[1,.5,0,0],[0,1,.5,0],[0,0,0,0]],[[1,0,0,0],[0,.5,0,0],[0,0,0,0]]],dtype=torch.float64)
    mask=torch.tensor([[0,0,1],[0,0,1]],dtype=torch.bool)
    emb=torch.randn(2,3,16,dtype=torch.float64);memory=torch.randn(2,1,16,dtype=torch.float64)
    return valid,counts,raw,phase,emb,memory,mask


def execute():
    torch.set_num_threads(1);torch.manual_seed(617)
    report=dict(ppo_updates=0,optimizer_steps=0,checks={},parameters={})
    sys.path.insert(0,str(ROOT))
    from models.Unicorn import MultiHeadAttentionLayer,Unicorn
    a=MultiHeadAttentionLayer(16,4).double();q=torch.randn(2,5,16,dtype=torch.float64);h=torch.randn(2,1,16,dtype=torch.float64)
    y=a(q,h);grads=torch.autograd.grad(y.square().sum(),[a.w_query,a.w_key])
    assert torch.equal(y,a(q+3,h)) and all(float(g.abs().max())==0 for g in grads)
    report['checks']['original_singleton_query_key_gradient_zero']=True
    valid,counts,raw,phase,emb,memory,mask=inputs()
    for mode in ('phase_pool','movement_attn','mpa'):
        branch=MovementResidual(mode,valid,counts,CFG,16).double();branch.record=True
        delta=branch(raw,phase,emb,memory,mask)
        assert torch.equal(delta,torch.zeros_like(delta))
        with torch.no_grad():branch.output.weight.normal_(0,.03)
        delta=branch(raw,phase,emb,memory,mask);weights=branch.last_weights
        assert torch.isfinite(delta).all() and torch.equal(delta[mask],torch.zeros_like(delta[mask]))
        assert (weights.masked_select((~valid)[:,None,:].expand_as(weights))==0).all()
        assert torch.allclose(weights.sum(-1),(~mask).double(),atol=1e-12)
        poisoned=raw.clone();poisoned[~valid]=float('nan')
        assert torch.equal(delta,branch(poisoned,phase,emb,memory,mask))
        # Reordering raw movements together with their relations and metadata
        # leaves this added branch invariant; no whole-Unicorn invariance claim.
        perm=torch.tensor([2,0,3,1]);other=copy.deepcopy(branch)
        other.valid=valid[:,perm];other.multiplicity=counts[:,perm]
        assert torch.allclose(delta,other(raw[:,perm],phase[:,:,perm],emb,memory,mask),atol=1e-12)
        loss=(delta*torch.randn_like(delta)).sum();loss.backward()
        for module in (branch.encoder,branch.query,branch.key,branch.value,branch.output):
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
            assert sum(float(p.grad.abs().sum()) for p in module.parameters())>0
        if mode=='mpa':assert branch.relation_bias.grad is not None and float(branch.relation_bias.grad.norm())>0
        report['checks'][mode]=dict(initial_residual_zero=True,padding_and_invalid_phases_zero=True,
            arbitrary_padding_does_not_leak=True,branch_permutation_alignment=True,nonzero_finite_gradients_after_output_probe=True)
        report['parameters'][mode]=sum(p.numel() for p in branch.parameters())
    # Relation mapping is G=0, g=1, r=2. Red is visible; G/g are distinct.
    b=MovementResidual('mpa',valid[:1,:3],torch.ones(1,3),CFG,16).double();b.record=True
    with torch.no_grad():b.query.weight.zero_();b.query.bias.zero_();b.relation_bias[:]=torch.tensor([1.,0.,-1.])
    b(raw[:1,:3],phase[:1,:1,:3],emb[:1,:1],memory[:1],mask[:1,:1]);w=b.last_weights[0,0]
    assert w[0]>w[1]>w[2]>0
    report['checks']['protected_permissive_red_distinct_and_visible']=True
    # Corrected duplicate identical token has the same total attention/value.
    c=MovementResidual('mpa',torch.ones(1,2,dtype=torch.bool),torch.ones(1,2),CFG,16).double()
    with torch.no_grad():c.output.weight.normal_(0,.03)
    raw2=raw[:1,:2];ph=phase[:1,:1,:2]
    expected=c(raw2,ph,emb[:1,:1],memory[:1],mask[:1,:1])
    d=copy.deepcopy(c);d.valid=torch.ones(1,3,dtype=torch.bool);d.multiplicity=torch.tensor([[2.,2.,1.]])
    assert torch.allclose(expected,d(raw2[:,[0,0,1]],ph[:,:,[0,0,1]],emb[:1,:1],memory[:1],mask[:1,:1]),atol=1e-12)
    report['checks']['identical_shared_lane_duplicate_correction']=True
    native=Unicorn([4,8],2,56,1e-4,2e-4,ppo_variant='unicorn')
    before={k:v.clone() for k,v in native.state_dict().items()};rng=torch.get_rng_state().clone()
    obs=torch.randn(1,2,4,8);ph=phase.float().unsqueeze(0);attrs=torch.zeros(1,2,3,56);pm=mask.float().unsqueeze(0)
    policy_rng=torch.get_rng_state().clone()
    with torch.no_grad():base_policy=native(obs,ph,attrs,pm,None)[0]
    rng=torch.get_rng_state().clone()
    attach_actor(native,'mpa',valid,counts.float(),CFG)
    assert torch.equal(rng,torch.get_rng_state()) and all(torch.equal(v,native.state_dict()[k]) for k,v in before.items())
    pset={id(p) for group in native.actor_optimizer.param_groups for p in group['params']}
    assert all(id(p) in pset for p in native.actor_network.mpa.parameters())
    assert not any(id(p) in {id(x) for group in native.critic_optimizer.param_groups for x in group['params']}
                   for p in native.actor_network.mpa.parameters())
    torch.set_rng_state(policy_rng)
    with torch.no_grad():new_policy=native(obs,ph,attrs,pm,None)[0]
    assert torch.equal(base_policy,new_policy)
    report['checks']['zero_residual_full_native_policy_exact']=True
    report['checks']['initialization_preserves_native_weights_rng_and_optimizer_registration']=True
    # Exercise complete Adam serialization without performing a training step.
    for group in native.actor_optimizer.param_groups:
        for p in group['params']:
            native.actor_optimizer.state[p]=dict(step=torch.tensor(7.),exp_avg=torch.ones_like(p)*.01,exp_avg_sq=torch.ones_like(p)*.02)
    weights=copy.deepcopy(native.state_dict());optim=copy.deepcopy(native.actor_optimizer.state_dict())
    restored=Unicorn([4,8],2,56,1e-4,2e-4,ppo_variant='unicorn');attach_actor(restored,'mpa',valid,counts.float(),CFG)
    restored.load_state_dict(weights);restored.actor_optimizer.load_state_dict(optim)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in weights.items())
    saved=restored.actor_optimizer.state_dict()
    assert saved['param_groups']==optim['param_groups']
    for key,state in optim['state'].items():
        assert all(torch.equal(v,saved['state'][key][name]) for name,v in state.items())
    report['checks']['model_and_emulated_Adam_state_restore_exact_without_training']=True
    import numpy as np
    ref={f'buffer_{j}':np.array([1.,2.],dtype=np.float32) for j in range(10)}
    trial={k:v.copy() for k,v in ref.items()};trial['buffer_2'][0]+=np.float32(2e-7)
    assert all(compare_reference(trial,ref)['accepted'].values())
    trial['buffer_1'][0]+=1
    try:compare_reference(trial,ref)
    except ValueError:pass
    else:raise AssertionError('A changed sampled action must invalidate reference reuse')
    report['checks']['reference_roundoff_allowed_but_action_changes_rejected']=True
    # Probes must be passive even after the residual is nonzero. This is a
    # controlled parameter assignment, not fitting or an optimizer update.
    with torch.no_grad():
        native.actor_network.mpa.output.weight.copy_(torch.linspace(-.02,.02,native.actor_network.mpa.output.weight.numel()).reshape_as(native.actor_network.mpa.output.weight))
        native.actor_network.mpa.relation_bias.copy_(torch.tensor([[.3,.1,-.2]]*4))
    pm=torch.zeros_like(pm);head=native.actor_network.mpa
    start=torch.get_rng_state().clone();head.diagnose=False;head.record=False
    out0=native(obs,ph,attrs,pm,None);rng0=torch.get_rng_state().clone()
    loss0=out0[0][...,0].sum()+out0[2].square().mean()
    g0=torch.autograd.grad(loss0,list(native.parameters()),allow_unused=True)
    torch.set_rng_state(start);head.diagnose=True;head.record=True
    out1=native(obs,ph,attrs,pm,None);rng1=torch.get_rng_state().clone()
    loss1=out1[0][...,0].sum()+out1[2].square().mean()
    g1=torch.autograd.grad(loss1,list(native.parameters()),allow_unused=True)
    assert torch.equal(rng0,rng1) and all(torch.equal(a,b) for a,b in zip(out0,out1))
    assert all((a is None and b is None) or (a is not None and b is not None and torch.equal(a,b)) for a,b in zip(g0,g1))
    assert head.last_capture is not None and head.stats['policy_TV_no_mpa']>0
    assert 0<=head.stats['policy_TV_no_mpa']<=1 and head.stats['probe_recompute_max_logit_error']<1e-6
    report['checks']['nonzero_residual_probes_preserve_outputs_gradients_and_rng_exact']=True
    report['checks']['same_ISR_policy_sensitivity_detects_nonzero_branch']=True
    assert not torch.cuda.is_initialized()
    report['cuda_initialized']=False
    write(HERE/'results/unit_checks.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':execute()

"""Controlled structural/gradient checks only; no fit or optimizer step."""
import argparse
import copy
from pathlib import Path
import sys
import json
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')


def execute(folder):
    sys.path.insert(0,str(folder/'source'))
    import torch
    from types import SimpleNamespace
    from movement import MovementResidual,attach_actor,traffic_descriptors,MODES
    from models.Unicorn import ActorNet
    from lab_common import write
    torch.set_num_threads(1);torch.manual_seed(77113)
    cfg=json.loads((folder.parents[1]/'protocol.json').read_text())['mpa']
    valid=torch.tensor([[1,1,1,0],[1,1,0,0]],dtype=torch.bool)
    counts=torch.tensor([[2.,2.,1.,1.],[1.,1.,1.,1.]])
    raw=torch.rand(2,4,8)*.7;raw[...,0]=0;raw[...,7]=1
    phase=torch.tensor([[[1.,.5,0,0],[0,1.,.5,0]],[[1.,0,0,0],[0,.5,0,0]]])
    mask=torch.zeros(2,2);embedding=torch.randn(2,2,256);memory=torch.randn(2,1,256);base=torch.randn(2,2,256)
    q=raw.clone();q[0,:,1]=torch.tensor([1.,2.,3.,0.]);q[0,:,6]=torch.tensor([.2,.8,.3,0.])
    desc,_=traffic_descriptors(q,phase,valid,counts)
    assert abs(float(desc[0,0,0])-1.)<1e-6 and abs(float(desc[0,0,1])-3.5)<1e-6
    assert abs(float(desc[0,0,2])-.5)<1e-6
    assert torch.allclose(desc[...,0]+desc[...,1],(q[...,1]*valid/counts).sum(-1)[:,None].expand(-1,2))
    changed=q.clone();changed[...,6]+=.1;d2,_=traffic_descriptors(changed,phase,valid,counts)
    assert (d2[...,2]>=desc[...,2]).all() and (d2[...,5]<=desc[...,5]).all()
    results={};initial_states={}
    for mode in MODES:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg['initialization_seed']);head=MovementResidual(mode,valid,counts,cfg)
        initial_states[mode]=copy.deepcopy(head.state_dict())
        assert torch.equal(head(raw,phase,embedding,memory,mask,base),torch.zeros_like(base))
        with torch.no_grad():head.output.weight.normal_(0,.03)
        delta=head(raw,phase,embedding,memory,mask,base)
        poisoned=raw.clone();poisoned[~valid]=float('nan')
        assert torch.equal(delta,head(poisoned,phase,embedding,memory,mask,base))
        masked=mask.clone();masked[:,1]=1
        assert not head(raw,phase,embedding,memory,masked,base)[:,1].any()
        identical=raw[:,:1].expand(-1,4,-1).clone()
        a=head(identical,phase,embedding,memory,mask,base)
        b=head(identical,phase,embedding+7,memory-3,mask,base)
        assert torch.allclose(a,b,atol=2e-6,rtol=1e-5),'Q bypassed constant movement contents'
        perm=torch.tensor([2,0,3,1]);other=copy.deepcopy(head)
        other.valid=valid[:,perm];other.multiplicity=counts[:,perm]
        assert torch.allclose(delta,other(raw[:,perm],phase[:,:,perm],embedding,memory,mask,base),atol=2e-6,rtol=1e-5)
        loss=(delta*torch.randn_like(delta)).sum()
        grads=torch.autograd.grad(loss,list(head.parameters()),allow_unused=True)
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert all(float(g.norm())>0 for g in grads),'Unused trainable parameter'
        if mode=='traffic_attn_norm':
            with torch.no_grad():head.output.weight.mul_(10000)
            bounded=head(raw,phase,embedding,memory,mask,base)
            assert (bounded.square().mean(-1).sqrt()<=cfg['relative_rms_bound']*base.square().mean(-1).sqrt()+1e-6).all()
        # Native policy must be identical at attachment; observer on/off must
        # also preserve gradients and policy RNG after nonzero output assignment.
        actor=ActorNet([4,8],2,55);holder=SimpleNamespace(actor_network=actor,actor_optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4),actor_lr=1e-4)
        args=(raw[None],phase[None],torch.zeros(1,2,2,55),mask[None],None,1)
        start=torch.get_rng_state().clone();native=actor(*args)
        before={k:v.clone() for k,v in actor.state_dict().items()};rng=torch.get_rng_state().clone()
        attach_actor(holder,mode,valid,counts,cfg)
        assert torch.equal(rng,torch.get_rng_state())
        assert all(torch.equal(v,actor.state_dict()[k]) for k,v in before.items())
        torch.set_rng_state(start);attached=actor(*args)
        assert all(torch.equal(a,b) for a,b in zip(native,attached))
        with torch.no_grad():actor.mpa.output.weight.normal_(0,.03)
        initial=torch.get_rng_state().clone();actor.mpa.diagnose=False
        x=actor(*args);r0=torch.get_rng_state().clone()
        objective=x[0][...,0].sum()+x[2].square().mean()
        g0=torch.autograd.grad(objective,list(actor.parameters()),allow_unused=True)
        torch.set_rng_state(initial);actor.mpa.diagnose=True;actor.mpa.record=True
        y=actor(*args);r1=torch.get_rng_state().clone()
        objective=y[0][...,0].sum()+y[2].square().mean()
        g1=torch.autograd.grad(objective,list(actor.parameters()),allow_unused=True)
        assert all(torch.equal(a,b) for a,b in zip(x,y)) and torch.equal(r0,r1)
        assert all((a is None and b is None) or (a is not None and b is not None and torch.equal(a,b)) for a,b in zip(g0,g1))
        effect=actor.mpa.stats['policy_TV_dynamic_zero']
        assert effect>1e-9 and actor.mpa.last_capture is not None
        assert actor.mpa.stats['probe_recompute_max_logit_error']<1e-5
        assert not holder.actor_optimizer.state
        results[mode]=dict(parameters=sum(p.numel() for p in head.parameters()),
            initial_native_outputs_exact=True,initial_rng_unchanged=True,no_direct_query_bypass=True,
            padding_and_phase_masks=True,movement_permutation_alignment=True,all_parameters_receive_gradients=True,
            observer_preserves_outputs_gradients_and_rng_exact=True,
            controlled_nonzero_output_dynamic_TV=effect,relative_rms_bound_tested=mode=='traffic_attn_norm')
    assert all(torch.equal(v,initial_states['traffic_attn_norm'][k]) for k,v in initial_states['traffic_attn'].items())
    assert not torch.cuda.is_initialized()
    report=dict(ppo_updates=0,optimizer_steps=0,results=results,descriptor_conservation_and_receiving_monotonicity=True,
        attention_norm_pair_initial_parameters_exact=True,
        limitation='Nonzero output projections are controlled assignments, not trained policies or traffic-performance evidence.')
    write(folder.parents[1]/'unit_checks.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,required=True)
    execute(p.parse_args().case.resolve())

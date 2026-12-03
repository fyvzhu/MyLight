"""Traffic readouts: Q chooses movements but never directly enters the residual."""
import math
import torch
from torch import nn
from legacy_movement import topology,compare_reference

MODES=('readout_attn','traffic_pool','traffic_attn','traffic_attn_norm')


def traffic_descriptors(raw,phase,valid,counts):
    """Causal lane-detector proxies; neither turn-specific queues nor actual service."""
    x=raw.masked_fill(~valid[...,None],0)
    base=valid.float()/counts
    q=x[...,1].clamp_min(0);outq=x[...,2].clamp_min(0)
    free=1-x[...,6].clamp(0,1);served=phase*base[:,None,:]
    wait=(1-phase)*base[:,None,:]
    denominator=served.sum(-1).clamp_min(1e-8)
    weighted=lambda z:(served*z[:,None,:]).sum(-1)
    descriptors=torch.stack([weighted(q),(wait*q[:,None,:]).sum(-1),weighted(q*(1-free)),
        weighted(x[...,3]),weighted(outq),weighted(free)/denominator,
        weighted(x[...,0])/denominator,
        ((phase-x[:,None,:,0]).abs()*base[:,None,:]).sum(-1)/base.sum(-1)[:,None].clamp_min(1e-8),
        denominator/base.sum(-1)[:,None].clamp_min(1e-8),weighted(x[...,5])/denominator],-1)
    priors=torch.stack([served,wait,served*(1-free[:,None,:])],1)
    return descriptors,priors


class MovementResidual(nn.Module):
    def __init__(self,mode,valid,counts,cfg,original_width=256):
        super().__init__()
        if mode not in MODES:raise ValueError('Unsupported traffic readout '+mode)
        self.mode=mode;self.dim=cfg['dim'];self.heads=cfg['heads'];self.bound=cfg['residual_bound']
        self.relative_bound=cfg['relative_rms_bound'];self.grouped=mode!='readout_attn'
        self.learned=mode!='traffic_pool';self.groups=3 if self.grouped else 1
        if self.dim%self.heads:raise ValueError('Head dimension mismatch')
        self.register_buffer('valid',valid.bool(),persistent=False)
        self.register_buffer('multiplicity',counts.float(),persistent=False)
        self.encoder=nn.Sequential(nn.Linear(8,self.dim),nn.SiLU(),nn.Linear(self.dim,self.dim))
        self.query=nn.Linear(original_width*2,self.dim) if self.learned else None
        self.key=nn.Linear(self.dim,self.dim) if self.learned else None
        self.value=nn.Linear(self.dim,self.dim)
        width=self.groups*self.dim+(10 if self.grouped else 0)
        self.input_norm=nn.LayerNorm(width) if self.grouped else nn.Identity()
        self.mix=nn.Linear(width,self.dim);self.output=nn.Linear(self.dim,original_width)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
        if self.learned:self.relation_bias=nn.Parameter(torch.zeros(self.heads,3))
        self.diagnose=False;self.record=False;self.stats={};self.last_capture=None;self.last_weights=None
        self.probe=None;self.context=None;self.probe_limit=128;self.occupancy_threshold=.8

    def metadata(self,rows,device,indices=None):
        idx=torch.arange(rows,device=device)%len(self.valid) if indices is None else indices%len(self.valid)
        return self.valid[idx],self.multiplicity[idx]

    def calculate(self,raw,phase,embedding,memory,mask,indices=None,uniform=False,no_relation=False):
        rows,p,m=phase.shape;valid,counts=self.metadata(rows,raw.device,indices);legal=~mask.bool()
        if not valid.any(-1).all() or not legal.any(-1).all():raise ValueError('Empty physical junction')
        x=raw.masked_fill(~valid[...,None],0)
        phase=phase.masked_fill(~valid[:,None,:],0)
        observed=phase.masked_select(valid[:,None,:].expand_as(phase))
        if not ((observed==0)|(observed==.5)|(observed==1)).all():raise ValueError('Expected G/g/r phase encoding')
        token=self.encoder(x);value=self.value(token)
        descriptors,priors=traffic_descriptors(x,phase,valid,counts)
        if not self.grouped:priors=(valid.float()/counts)[:,None,None,:].expand(-1,1,p,-1)
        mass=priors.sum(-1);active=(mass>0)&legal[:,None,:]
        normalized=priors/mass[...,None].clamp_min(1e-12)
        d=self.dim//self.heads;vh=value.reshape(rows,m,self.heads,d).transpose(1,2)
        q=None
        if self.learned:
            q=self.query(torch.cat([embedding,memory.expand(-1,p,-1)],-1))
            k=self.key(token).reshape(rows,m,self.heads,d).transpose(1,2)
            qh=q.reshape(rows,p,self.heads,d).transpose(1,2)
            score=qh@k.transpose(-1,-2)/math.sqrt(d)
            relation=torch.where(phase==1,0,torch.where(phase==.5,1,2)).long()
            if not no_relation:score=score+self.relation_bias[:,relation].permute(1,0,2,3)
        else:score=raw.new_zeros(rows,self.heads,p,m)
        if uniform or not self.learned:
            weights=normalized[:,:,None,:,:].expand(-1,-1,self.heads,-1,-1)
        else:
            supported=priors>0
            logits=score[:,None]+priors.clamp_min(1e-12).log()[:,:,None]
            logits=logits.masked_fill(~supported[:,:,None],-1e9)
            weights=logits.softmax(-1)*supported[:,:,None]
            weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
        weights=weights*legal[:,None,None,:,None]
        context=(weights@vh[:,None]).permute(0,3,1,2,4).reshape(rows,p,self.groups,self.dim)
        visualization=weights.sum(1)/active.sum(1)[:,None,:,None].clamp_min(1)
        return dict(context=context,descriptors=descriptors,weights=weights,visualization=visualization,
            valid=valid,counts=counts,legal=legal,active=active,group_mass=mass,q=q,raw=x)

    def render(self,parts,base,context=None,descriptors=None):
        c=parts['context'] if context is None else context
        desc=parts['descriptors'] if descriptors is None else descriptors
        features=c.flatten(-2)
        if self.grouped:features=torch.cat([features,desc],-1)
        # No direct Q feature: Q has only the attention-score path above.
        u=self.output(torch.nn.functional.silu(self.mix(self.input_norm(features))))
        if self.mode=='traffic_attn_norm':
            limit=self.relative_bound*base.detach().square().mean(-1,keepdim=True).sqrt()
            delta=limit*u/(1+u.square().mean(-1,keepdim=True)).sqrt()
        else:delta=self.bound*u.tanh()
        return delta*parts['legal'][...,None],u

    def forward(self,raw,phase,embedding,memory,mask,base):
        self.probe=None
        parts=self.calculate(raw,phase,embedding,memory,mask)
        delta,u=self.render(parts,base)
        with torch.no_grad():
            legal=parts['legal'];den=legal.sum().clamp_min(1);w=parts['visualization']
            self.stats=dict(residual_rms=float(delta.square().mean().sqrt()),
                residual_relative_norm=float(delta.norm()/base.detach().norm().clamp_min(1e-12)),
                residual_saturation_fraction=float((delta.abs()>=.9*self.bound).float().mean()) if self.mode!='traffic_attn_norm' else None,
                preactivation_rms=float(u.square().mean().sqrt()),query_direct_path_rms=0.,
                attention_entropy=float(-(w*w.clamp_min(1e-12).log()).sum()/(den*self.heads)),
                padding_attention_mass=float((w*(~parts['valid'][:,None,None,:])).sum()/(den*self.heads)),
                rms_bound_utilization=float((delta.square().mean(-1).sqrt() /
                    (self.relative_bound*base.detach().square().mean(-1).sqrt()).clamp_min(1e-12))[legal].mean()) if self.mode=='traffic_attn_norm' else None)
        if self.diagnose or self.record:
            from diagnostics import summarize
            summarize(self,parts,delta,u,base,raw,phase,embedding,memory,mask)
        self.last_weights=parts['visualization'].detach().mean(1).cpu() if self.record else None
        return delta


def attach_actor(model,mode,valid,counts,cfg):
    actor=model.actor_network
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(cfg['initialization_seed']).get_state())
        actor.mpa=MovementResidual(mode,valid,counts,cfg,actor.hidden_dim)
    def capture(module,args):
        raw,phase,attrs,mask=args[:4];m=module.input_dim[0];actor.mpa.last_capture=None
        actor.mpa.context=(raw.reshape(-1,m,8),phase.reshape(-1,phase.shape[-2],m),mask.reshape(-1,mask.shape[-1]))
    def fuse(module,args,output):
        branch=actor.mpa;raw,phase,mask=branch.context;branch.context=None
        delta=branch(raw,phase,args[0],args[1],mask,output)
        if branch.probe is not None:branch.probe['base']=output[branch.probe['rows']].detach()
        return output+delta
    actor.register_forward_pre_hook(capture);actor.decoder.register_forward_hook(fuse)
    from diagnostics import policy_probe
    actor.policy_layer.register_forward_hook(lambda m,a,o:policy_probe(actor.mpa,m,a,o))
    model.actor_optimizer.add_param_group({'params':actor.mpa.parameters(),'lr':model.actor_lr})

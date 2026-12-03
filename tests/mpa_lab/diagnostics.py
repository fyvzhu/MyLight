"""RNG-free, detached probes. These never change actions, losses or parameters."""
import numpy as np
import torch


def selected_rows(rows,limit,device):
    return torch.linspace(0,rows-1,min(rows,limit),device=device).long()


def summarize_attention(branch,weights,content,q,delta,relation,valid,counts,legal,raw,scores):
    """Bounded subset for learner probes; full sampled junctions for rollout export."""
    with torch.no_grad():
        limit=raw.shape[0] if branch.record else branch.probe_limit
        idx=selected_rows(raw.shape[0],limit,raw.device)
        a=weights[idx].detach();rel=relation[idx];ok=valid[idx];legal=legal[idx]
        cnt=counts[idx];x=raw[idx].detach().masked_fill(~ok[...,None],0);r,h,p,m=a.shape;den=(legal.sum()*h).clamp_min(1)
        prior=(ok/cnt);prior=prior/prior.sum(-1,keepdim=True)
        uniform=prior[:,None,None,:].expand(-1,h,p,-1)*legal[:,None,:,None]
        entropy=-(a*a.clamp_min(1e-12).log()).sum(-1)
        normalizer=ok.sum(-1).float().log().clamp_min(1e-12)[:,None,None]
        stats=dict(probe_junction_rows=r,probe_legal_phase_rows=int(legal.sum()),
            attention_normalized_entropy=float((entropy/normalizer).sum()/den),
            attention_max_weight=float(a.max(-1).values.sum()/den))
        diversity=[]
        for i in range(h):
            for j in range(i):diversity.append((a[:,i]-a[:,j]).abs().sum(-1)*.5)
        stats['attention_head_pair_TV']=float(torch.stack(diversity).sum()/(legal.sum()*len(diversity)).clamp_min(1)) if diversity else 0.
        phases=[]
        for i in range(p):
            for j in range(i):
                mask=legal[:,i]&legal[:,j]
                if mask.any():phases.append((a[:,:,i]-a[:,:,j]).abs().sum(-1)[mask].mean()*.5)
        stats['attention_phase_pair_TV']=float(torch.stack(phases).mean()) if phases else None
        for k,label in enumerate(('protected','permissive','red')):
            group=(rel[:,None]==k)
            mass=(a*group).sum()/den;expected=(uniform*group).sum()/den
            stats['attention_prior_mass_'+label]=float(expected)
            stats['attention_enrichment_'+label]=float(mass/expected) if float(expected)>1e-12 else None
        stats['attention_weighted_upstream_stopped_normalized']=float((a*x[:,None,None,:,1]).sum()/den)
        stats['attention_weighted_downstream_occupancy']=float((a*x[:,None,None,:,6]).sum()/den)
        saturated=x[:,:,6]>=branch.occupancy_threshold
        stats['attention_mass_high_downstream_occupancy']=float((a*saturated[:,None,None,:]).sum()/den)
        stats['residual_saturation_fraction']=float((delta[idx].detach().abs()>=.9*branch.bound).float().mean())
        def read(ww):
            z=(ww@content[idx].detach()).transpose(1,2).reshape(r,p,branch.dim)
            z=branch.output(torch.nn.functional.silu(branch.mix(z+q[idx].detach())))
            return branch.bound*z.tanh()*legal[...,None]
        alternatives={'uniform_attention':read(uniform)}
        if branch.mode=='mpa':
            bias=branch.relation_bias[:,rel].permute(1,0,2,3)
            unbiased=(scores[idx].detach()-bias).masked_fill(~ok[:,None,None,:],-torch.inf).softmax(-1)
            alternatives['no_relation_bias']=read(unbiased*legal[:,None,:,None])
        else:alternatives['no_relation_bias']=delta[idx].detach()
        branch.stats.update(stats)
        branch.probe=dict(rows=idx,legal=legal,alternatives=alternatives,raw=x,
                          head_weights=a,original_delta=delta[idx].detach())


def policy_probe(branch,module,inputs,output):
    """Same trained weights, GRU history and exact same sampled ISR latent z."""
    probe=branch.probe;branch.probe=None
    if probe is None:return
    with torch.no_grad():
        idx=probe['rows'];x=inputs[0][idx].detach();legal=probe['legal'];base=probe['base']
        d=base.shape[-1];latent=x[...,d:]
        def logits(features):return module[2](module[1](module[0](features))).squeeze(-1)
        def probabilities(z):return z.masked_fill(~legal,-torch.inf).softmax(-1)
        actual=output[idx].detach().squeeze(-1);full_logits=logits(x);full=probabilities(full_logits)
        distributions={'full':probabilities(actual)};rows={}
        branch.stats['probe_recompute_max_logit_error']=float((actual-full_logits).abs().max())
        variants={'no_mpa':torch.zeros_like(probe['original_delta']),**probe['alternatives']}
        for name,delta in variants.items():
            alt_logits=logits(torch.cat([base+delta,latent],-1));alt=probabilities(alt_logits)
            tv=(full-alt).abs().sum(-1)*.5
            kl=(full*(full.clamp_min(1e-12).log()-alt.clamp_min(1e-12).log())).sum(-1)
            changed=full.argmax(-1)!=alt.argmax(-1)
            branch.stats['policy_TV_'+name]=float(tv.mean())
            branch.stats['policy_KL_'+name]=float(kl.mean())
            branch.stats['policy_greedy_flip_'+name]=float(changed.float().mean())
            rows['policy_TV_'+name]=tv;rows['policy_KL_'+name]=kl
            rows['policy_greedy_flip_'+name]=changed.float()
            distributions[name]=alt
        if branch.record:
            branch.last_capture=dict(rows=idx.cpu().numpy(),raw=probe['raw'].cpu().numpy(),
                probabilities={k:v.cpu().numpy() for k,v in distributions.items()},
                effects={k:v.cpu().numpy() for k,v in rows.items()},head_weights=probe['head_weights'].cpu().numpy(),
                scalars=dict(branch.stats))


def mean_scalars(records):
    keys=set().union(*(r.keys() for r in records)) if records else set()
    return {k:float(np.mean([r[k] for r in records if isinstance(r.get(k),(float,int))]))
            for k in keys if any(isinstance(r.get(k),(float,int)) for r in records)}


def save_rollout(folder,stem,records,head,traffic,env,layout):
    """Join actual actions/outcomes with instantaneous computational ablations."""
    import json
    folder.mkdir(parents=True,exist_ok=True)
    rows=records[0]['rows'];assert all(np.array_equal(r['rows'],rows) for r in records)
    raw=np.asarray([r['raw'] for r in records]);actions=np.asarray(traffic.actions)
    assert len(raw)==len(actions)
    arrays=dict(effect_tls_indices=rows,raw_movements=raw,actions=actions,
        attention_head_mean=np.asarray([r['head_weights'].mean(1) for r in records]),
        valid_movements=head.valid.cpu().numpy(),incoming_lane_multiplicity=head.multiplicity.cpu().numpy(),
        decision_time_seconds=np.arange(len(records))*env.sumo_steps_green_phase)
    stride=12;selected=np.arange(0,len(records),stride)
    arrays['full_head_step_indices']=selected
    arrays['sampled_full_head_attention']=np.asarray([records[i]['head_weights'] for i in selected],dtype=np.float16)
    if hasattr(head,'relation_bias'):arrays['relation_bias_per_head']=head.relation_bias.detach().cpu().numpy()
    for name in records[0]['probabilities']:arrays['policy_'+name]=np.asarray([r['probabilities'][name] for r in records])
    for key in records[0]['effects']:arrays[key]=np.asarray([r['effects'][key] for r in records])
    layout_data=layout
    (folder/'layout.json').write_text(json.dumps(layout_data,ensure_ascii=False,indent=2)+'\n')
    counts=arrays['incoming_lane_multiplicity'][rows];valid=arrays['valid_movements'][rows]
    upstream=(raw[...,1]*valid/counts).sum(-1)
    maxocc=np.where(valid,raw[...,6],-1).max(-1)
    qmean=(raw[...,1]*valid/counts).sum(-1)/(valid/counts).sum(-1)
    variance=(((raw[...,1]-qmean[...,None])**2)*valid/counts).sum(-1)/(valid/counts).sum(-1)
    imbalance=np.sqrt(variance)/(qmean+1e-8)
    actual_actions=actions[:,rows]
    known=np.ones_like(actual_actions,dtype=bool);known[0]=False
    switched=np.zeros_like(known);switched[1:]=actual_actions[1:]!=actual_actions[:-1]
    masks=dict(all=np.ones_like(known),high_downstream_occupancy=maxocc>=head.occupancy_threshold,
        upstream_stopped_sum_ge_1=upstream>=1.,upstream_stopped_sum_ge_3=upstream>=3.,
        directional_queue_imbalance_gt_1=(imbalance>1)&(upstream>0),
        actual_switch=switched&known,actual_hold=(~switched)&known)
    arrays.update(condition_high_downstream_occupancy=masks['high_downstream_occupancy'],
                  condition_upstream_stopped_sum=upstream,actual_switch=switched)
    period=getattr(traffic,'periods',[])
    if period:
        arrays['physical_period']=np.asarray(period)
        arrays['physical_queue_before']=np.asarray(traffic.queue_before)
        arrays['physical_queue_after']=np.asarray(traffic.queue_after)
        arrays['physical_stock_before']=np.asarray(traffic.stock_before)
        arrays['physical_stock_after']=np.asarray(traffic.stock_after)
    conditions={}
    for name,mask in masks.items():
        row=dict(junction_decisions=int(mask.sum()))
        if mask.any():
            for key in records[0]['effects']:row[key]=float(arrays[key][mask].mean())
            chosen=np.take_along_axis(arrays['policy_full'],actual_actions[...,None],-1)[...,0]
            alternative=np.take_along_axis(arrays['policy_no_mpa'],actual_actions[...,None],-1)[...,0]
            row['actual_action_probability_change_no_mpa']=float((chosen-alternative)[mask].mean())
            if period:
                values=arrays['physical_period'][:,rows]
                for j,key in enumerate(traffic.PERIOD_COLUMNS):row[key+'_mean']=float(values[...,j][mask].mean())
                row['queue_change_mean']=float((arrays['physical_queue_after'][:,rows]-arrays['physical_queue_before'][:,rows])[mask].mean())
        conditions[name]=row
    metrics=mean_scalars([r['scalars'] for r in records])
    metrics.update(decisions=len(records),junction_decisions=len(records)*len(rows),conditions=conditions,
        physical=traffic.summary(),meaning='Same-state model interventions; not closed-loop traffic causal effects.',
        full_head_stride=stride,full_head_storage_dtype='float16')
    np.savez_compressed(folder/(stem+'.npz'),**arrays)
    (folder/(stem+'.json')).write_text(json.dumps(metrics,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return metrics

"""Bounded same-ISR interventions and full traffic/group exports for new readouts."""
import json
import numpy as np
import torch
from legacy_diagnostics import mean_scalars,selected_rows,policy_probe as original_policy_probe
from legacy_diagnostics import save_rollout as original_save_rollout
from legacy_diagnostics import summarize_attention  # legacy module import compatibility; not used by new heads


def summarize(head,parts,delta,u,base,raw,phase,embedding,memory,mask):
    with torch.no_grad():
        idx=selected_rows(len(raw),len(raw) if head.record else head.probe_limit,raw.device)
        take=lambda x:x[idx].detach()
        p={k:(take(v) if isinstance(v,torch.Tensor) else v) for k,v in parts.items()}
        original=take(delta);ref=take(base);legal=p['legal'];r=len(idx)
        def render(context=None,descriptors=None):return head.render(p,ref,context,descriptors)[0]
        alternatives={}
        blank=take(raw).clone();blank[:,:,1:7]=0
        counter=head.calculate(blank,take(phase),take(embedding),take(memory),take(mask),idx)
        alternatives['dynamic_zero']=head.render(counter,ref)[0]
        permutation=torch.arange(raw.shape[1],device=raw.device)[None].repeat(r,1)
        for i in range(r):
            valid=torch.where(p['valid'][i])[0];permutation[i,valid]=valid.roll(1)
        shuffled=take(raw).clone();rotated=shuffled.gather(1,permutation[...,None].expand_as(shuffled))
        shuffled[:,:,1:7]=rotated[:,:,1:7]
        counter=head.calculate(shuffled,take(phase),take(embedding),take(memory),take(mask),idx)
        alternatives['dynamic_permutation']=head.render(counter,ref)[0]
        uniform=head.calculate(take(raw),take(phase),take(embedding),take(memory),take(mask),idx,uniform=True)
        alternatives['uniform_attention']=head.render(uniform,ref)[0]
        alternatives['no_relation_bias']=original
        if head.learned:
            unbiased=head.calculate(take(raw),take(phase),take(embedding),take(memory),take(mask),idx,no_relation=True)
            alternatives['no_relation_bias']=head.render(unbiased,ref)[0]
            head.stats['relation_bias_protected_minus_red']=float((head.relation_bias[:,0]-head.relation_bias[:,2]).mean())
            head.stats['relation_bias_permissive_minus_red']=float((head.relation_bias[:,1]-head.relation_bias[:,2]).mean())
        if head.grouped:
            alternatives['contexts_only']=render(descriptors=torch.zeros_like(p['descriptors']))
            alternatives['descriptors_only']=render(context=torch.zeros_like(p['context']))
            for i,name in enumerate(('service','waiting','receiving')):
                changed=p['context'].clone();changed[:,:,i]=0
                alternatives[name+'_context_zero']=render(context=changed)
        den=legal.sum().clamp_min(1)
        rms=lambda z:float((z.square()*legal[...,None]).sum().div(den*z.shape[-1]).sqrt())
        head.stats.update(movement_context_rms=rms(p['context'].flatten(-2)),
            query_rms=rms(p['q']) if p['q'] is not None else None,traffic_descriptors_rms=rms(p['descriptors']),
            direct_query_skip_present=0.,
            local_tanh_derivative_mean=float((1-take(u).tanh().square())[legal].mean()) if head.mode!='traffic_attn_norm' else None,
            smooth_rms_denominator_mean=float((1+take(u).square().mean(-1)).sqrt()[legal].mean()) if head.mode=='traffic_attn_norm' else None)
        for i,name in enumerate(('service','waiting','receiving') if head.grouped else ('all',)):
            head.stats['group_'+name+'_active_fraction']=float(p['active'][:,i].float().mean())
            head.stats['group_'+name+'_context_rms']=rms(p['context'][:,:,i])
        for i,name in enumerate(('service_queue','waiting_queue','restricted_service_queue','service_moving_proxy',
            'service_out_queue','service_receiving_proxy','current_service_overlap','phase_change_distance','service_fraction','service_in_occupancy')):
            head.stats['descriptor_'+name]=float(p['descriptors'][...,i][legal].mean())
        a=p['visualization'];entropy=-(a*a.clamp_min(1e-12).log()).sum(-1)
        normalizer=p['valid'].sum(-1).float().log().clamp_min(1e-12)[:,None,None]
        head.stats['attention_normalized_entropy']=float((entropy/normalizer).sum()/(den*head.heads))
        head.probe=dict(rows=idx,legal=legal,alternatives=alternatives,raw=p['raw'],head_weights=a,
            original_delta=original,group_head_weights=p['weights'],group_demands=p['group_mass'],descriptors=p['descriptors'])


def policy_probe(head,module,args,out):
    extra=head.probe
    original_policy_probe(head,module,args,out)
    if extra is not None and head.record:
        head.last_capture.update(group_head_weights=extra['group_head_weights'].cpu().numpy(),
            group_demands=extra['group_demands'].cpu().numpy(),descriptors=extra['descriptors'].cpu().numpy())


def save_rollout(folder,stem,records,head,traffic,env,layout):
    result=original_save_rollout(folder,stem,records,head,traffic,env,layout)
    path=folder/(stem+'.npz')
    with np.load(path) as data:arrays={k:data[k].copy() for k in data.files}
    stride=result['full_head_stride'];chosen=range(0,len(records),stride)
    arrays['group_head_mean']=np.asarray([r['group_head_weights'].mean(2) for r in records])
    arrays['sampled_full_group_heads']=np.asarray([records[i]['group_head_weights'] for i in chosen],dtype=np.float16)
    arrays['group_prior_mass']=np.asarray([r['group_demands'] for r in records])
    arrays['traffic_descriptors']=np.asarray([r['descriptors'] for r in records])
    arrays['group_names']=np.asarray(['service','waiting','receiving_restricted'] if head.grouped else ['all'])
    states=getattr(traffic,'states',None)
    if states is None:
        source=folder.parent/'traffic'/(stem+'.npz')
        with np.load(source) as data:states=data['state'].copy()
    states=np.asarray(states);rows=records[0]['rows'];raw=arrays['raw_movements']
    # These diagnostic labels use real lane footprint/entry-tail observations,
    # and never enter the Actor. They do not depend on an unpopulated 0.8 bin.
    masks=dict(downstream_entry_tail=states[:,rows,2]>0,
        receiving_free_below_0_2=states[:,rows,1]<.2,
        queue_with_entry_tail=(states[:,rows,2]>0)&(raw[...,1].sum(-1)>0))
    for label,mask in masks.items():
        stats=dict(junction_decisions=int(mask.sum()))
        if mask.any():
            for key in records[0]['effects']:stats[key]=float(arrays[key][mask].mean())
            if 'physical_period' in arrays:
                periods=arrays['physical_period'][:,rows]
                for j,col in enumerate(traffic.PERIOD_COLUMNS):stats[col+'_mean']=float(periods[...,j][mask].mean())
        result['conditions'][label]=stats;arrays['condition_'+label]=mask
    result.update(architecture=head.mode,group_names=arrays['group_names'].tolist(),
        attention_visualization='Equal mean of active group-normalized weights before nonlinear fusion; not exact output attribution.',
        receiving_proxy='1 - outgoing detector occupancy; excludes gaps and may cover only a detector region.',
        descriptor_columns=['service_queue','waiting_queue','restricted_service_queue','service_moving_proxy',
            'service_out_queue','service_receiving_proxy','current_service_overlap','phase_change_distance','service_fraction','service_in_occupancy'])
    np.savez_compressed(path,**arrays)
    (folder/(stem+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return result

def finite_returns(rewards,horizon):
    import torch
    if not 1<=horizon<=len(rewards): raise ValueError('Invalid return horizon')
    from parameters import NETWORK_PARAMS
    length=len(rewards)-horizon+1
    result=torch.zeros_like(rewards[:length])
    for k in range(horizon): result+=NETWORK_PARAMS.GAMMA**k*rewards[k:k+length]
    return result


def prediction_metrics(prediction,target):
    import torch
    prediction,target=prediction.double(),target.double()
    error=prediction-target; variance=target.var(unbiased=False)
    return {'count':target.numel(),'rmse':float(error.square().mean().sqrt()),
            'mae':float(error.abs().mean()),'mean_bias':float(error.mean()),
            'ev':float(1-error.var(unbiased=False)/variance) if variance>1e-12 else None,
            'return_mean':float(target.mean()),'return_std':float(variance.sqrt()),
            'normalized_rmse':float(error.square().mean().sqrt()/variance.sqrt()) if variance>1e-12 else None}


def gradient_probe(network,buffers,method,experiment,old_values):
    import torch
    from parameters import NETWORK_PARAMS as P
    from disppo import quantile_huber_loss
    from _diagnostic_losses import losses
    is_quantile=network.ppo_variant=='disppo'
    batch={'buffers':buffers[:10], 'old_q':old_values[:-1].detach()}
    if method=='disppo':
        kind='C3'; batch['qtarget']=buffers[9]; batch['reference']=buffers[9].mean(-1)
    else:
        kind='hybrid' if method.startswith('hybrid_') else 'C1' if method=='scalar_td_lambda' else 'C0'
        batch['reference']=buffers[9]; batch['td_lambda']=buffers[9]
    parts,extra=losses(network,batch,kind,eta=experiment.get('eta',0.),kappa=P.DISPPO['huber_kappa'])
    mse=P.VL_FACTOR*(extra['value']-batch['reference']).square().mean()
    shared=[p for name,p in network.critic_network.named_parameters()
            if not name.startswith(('quantile_head.','value_layer.2.'))]
    def vector(loss):
        grads=torch.autograd.grad(loss,shared,allow_unused=True,retain_graph=True)
        return torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten() for p,g in zip(shared,grads)])
    g_mse=vector(mse); norms={name:float(vector(parts[name]).norm()) for name in ('value','vae','contrastive')}
    result={'weighted_shared_gradient_norms':norms,'mse_direction_norm':float(g_mse.norm()),
            'mse_is_actual_objective':method!='disppo','meta_workers':1,
            'timesteps':len(buffers[0]),'grad_clip':P.GRAD_CLIP}
    g_value=vector(parts['value']); g_vae=vector(parts['vae'])
    g_aux=vector(parts['vae']+parts['contrastive'])
    def cosine(a,b):
        denominator=a.norm()*b.norm()
        return float((a@b)/denominator) if denominator>0 else None
    result.update(value_vae_gradient_cosine=cosine(g_value,g_vae),
        value_auxiliary_gradient_cosine=cosine(g_value,g_aux),
        value_to_auxiliary_norm_ratio=float(g_value.norm()/g_aux.norm()) if g_aux.norm()>0 else None)
    if is_quantile:
        q=extra['quantiles']
        target=buffers[9] if method=='disppo' else buffers[9][...,None].expand_as(q)
        coefficient=P.VL_FACTOR if method=='disppo' else experiment['eta']
        qr=coefficient*quantile_huber_loss(q,target,batch['old_q'],kappa=P.DISPPO['huber_kappa'])
        g_qr=vector(qr); denominator=g_mse.norm()*g_qr.norm()
        error=target.unsqueeze(-2)-q.unsqueeze(-1)
        result.update(quantile_gradient_norm=float(g_qr.norm()),
            quantile_to_mse_norm_ratio=float(g_qr.norm()/g_mse.norm()) if g_mse.norm()>0 else None,
            mse_quantile_gradient_cosine=float((g_mse@g_qr)/denominator) if denominator>0 else None,
            quantile_spread_mean=float((q[...,-1]-q[...,0]).mean().detach()),
            residual_above_kappa_fraction=float((error.abs()>P.DISPPO['huber_kappa']).float().mean()),
            quantile_coefficient=coefficient)
    gradients=torch.autograd.grad(parts['total'],list(network.critic_network.parameters()),allow_unused=True)
    norm=torch.cat([g.flatten() for g in gradients if g is not None]).norm()
    result.update(total_gradient_norm_before_clip=float(norm),
                  global_clip_scale=min(1.,P.GRAD_CLIP/(float(norm)+1e-6)))
    return result

"""Causal features, complete future windows and small matched regression heads."""
import numpy as np

LEVELS = (np.arange(17)+.5)/17
TARGETS = ('all_unfinished', 'pending', 'queued_proxy')


def lag(x, steps):
    x=np.asarray(x)
    return x[np.maximum(0,np.arange(len(x))-steps)]


def features(a, n):
    """Everything here is known BEFORE the current window action, including history."""
    counters=np.asarray(a['second_counters'])
    starts=np.arange(n)*15
    prev=np.maximum(0,starts-1)
    pending=counters[prev,3].astype(float).copy(); pending[0]=0
    backlog=np.asarray(a['unfinished_start'][:n],float)
    queue=np.asarray(a['full_queue'][:n],float)
    occ=np.asarray(a['downstream_occupancy'][:n],float)
    # SUMO getLastStepOccupancy is percent, unlike the normalized V1 occupancy channel.
    current=np.column_stack([backlog,pending,queue.mean(1),queue.max(1),queue.std(1),
                             occ.mean(1)/100,occ.max(1)/100])
    if 'junction_physical' in a:
        extra=np.asarray(a['junction_physical'][:n],float)
        current=np.column_stack([current,extra[:,:,2].min(1),extra[:,:,2].mean(1),extra[:,:,3].mean(1)])
    t=starts/3600
    clock=np.column_stack([t,t*t,t*t*t])
    physical=np.column_stack([clock,current])
    history=np.column_stack([physical]+[current-lag(current,h) for h in (1,2,4,8)])
    persistence={'all_unfinished':backlog,'pending':pending,'queued_proxy':queue.sum(1)}
    if 'junction_physical' in a:persistence['blocked_green_proxy']=np.asarray(a['junction_physical'][:n,:,4],float).mean(1)
    return {'current':physical,'history':history},persistence


def targets(a, n, horizon):
    counters=np.asarray(a['second_counters'])
    queue=np.asarray(a['full_queue'],float).sum(1)
    if len(counters)<15*(n+horizon) or len(queue)<n+horizon:
        raise ValueError('Incomplete future windows; extend simulation, never zero-pad labels')
    def future(col):
        c=np.r_[0,np.cumsum(counters[:,col].astype(float))]
        start=np.arange(n)*15
        return (c[start+15*horizon]-c[start])/(15*horizon)
    # Cached queue is a boundary snapshot, NOT one-second queue area or proven spillback.
    result={'all_unfinished':future(4),'pending':future(3),
        'queued_proxy':np.array([queue[i+1:i+1+horizon].mean() for i in range(n)])}
    if 'blocked_green_proxy' in a:
        blocked=np.asarray(a['blocked_green_proxy'],float)
        result['blocked_green_proxy']=np.array([blocked[i*15:(i+horizon)*15].mean()for i in range(n)])
    return result


def fit_heads(x,y,test,steps=200,seed=9017):
    """Same standardized linear input; MSE, one .8 quantile, 17 ordered quantiles.

    SGD batches are private and deterministic. No Unicorn weights/optimizers are imported.
    Full quantiles use a location plus state-dependent positive gaps. No test-label scaling.
    """
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    x,y,test=np.asarray(x,float),np.asarray(y,float),np.asarray(test,float)
    if min(len(x),len(test))<1 or not all(np.isfinite(v).all()for v in (x,y,test)):
        raise ValueError('Empty or nonfinite regression data')
    mean,sd=x.mean(0),x.std(0);sd=np.where(sd>1e-8,sd,1.)
    z=(x-mean)/sd;v=(test-mean)/sd
    ym,ys=y.mean(),max(float(y.std()),1.)
    yy=(y-ym)/ys
    # Ridge is the deterministic squared-loss optimum, shared feature basis including intercept.
    zz=np.column_stack([np.ones(len(z)),z]);vv=np.column_stack([np.ones(len(v)),v])
    penalty=np.eye(zz.shape[1])*.01;penalty[0,0]=0
    w=np.linalg.solve(zz.T@zz/len(z)+penalty,zz.T@yy/len(z))
    mean_prediction=np.maximum(0.,ym+ys*(vv@w))
    residual=yy-zz@w
    empirical_residual=np.quantile(residual,LEVELS)
    zt=torch.as_tensor(z,dtype=torch.float32);vt=torch.as_tensor(v,dtype=torch.float32)
    yt=torch.as_tensor(yy,dtype=torch.float32)
    results={'mean':mean_prediction[:,None],
             'mean_residual_distribution':np.maximum(0.,ym+ys*((vv@w)[:,None]+empirical_residual))}
    for name,width in [('single_q80',1),('distribution',17)]:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            head=torch.nn.Linear(z.shape[1],width)
            with torch.no_grad():
                head.weight.zero_();head.bias.zero_()
                head.weight[0].copy_(torch.tensor(w[1:],dtype=head.weight.dtype))
                if width==1:head.bias[0]=float(w[0]+np.quantile(residual,.8))
                else:
                    gaps=np.maximum(np.diff(empirical_residual),2e-4)
                    head.bias[0]=float(w[0]+empirical_residual.mean())
                    head.bias[1:].copy_(torch.tensor(np.log(np.expm1(gaps-1e-4)),dtype=head.bias.dtype))
            opt=torch.optim.Adam(head.parameters(),lr=.03)
            rng=torch.Generator().manual_seed(seed+1)
            levels=torch.tensor([.8]if width==1 else LEVELS,dtype=torch.float32)
            def ordered(raw):
                if width==1:return raw
                gaps=F.softplus(raw[:,1:])+1e-4
                offsets=torch.cat([torch.zeros_like(raw[:,:1]),gaps.cumsum(-1)],-1)
                return raw[:,:1]+offsets-offsets.mean(-1,keepdim=True)
            for _ in range(steps):
                ids=torch.randint(len(zt),(min(256,len(zt)),),generator=rng)
                q=ordered(head(zt[ids]));err=yt[ids,None]-q
                loss=torch.maximum(levels*err,(levels-1)*err).mean()+.005*head.weight.square().sum()
                opt.zero_grad();loss.backward();opt.step()
            with torch.no_grad():pred=ordered(head(vt)).numpy()
        results[name]=np.maximum(0.,ym+ys*pred)
    return results


def average_precision(y,score):
    """Tie-correct step AP; undefined if either event class is absent."""
    y=np.asarray(y,bool);score=np.asarray(score,float)
    if not y.any() or y.all():return None
    order=np.argsort(-score,kind='stable');s=score[order];labels=y[order]
    end=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tp=np.cumsum(labels)[end];recall=tp/y.sum();precision=tp/(end+1)
    return float(np.sum(np.diff(np.r_[0.,recall])*precision))


def quantile_at(q,level):
    return np.array([np.interp(level,LEVELS,row)for row in q])


def metrics(q,y,event_threshold,kind):
    y=np.asarray(y,float);q=np.asarray(q,float)
    if kind=='single_q80':
        q80=q[:,0];point=None;crps=None
        coverage=None;event_score=q80
    elif q.shape[1]==1:
        point=q[:,0];q80=point;crps=float(np.abs(point-y).mean());coverage=None;event_score=point
    else:
        point=q.mean(1);q80=quantile_at(q,.8)
        error=y[:,None]-q
        crps=float(2*np.maximum(LEVELS*error,(LEVELS-1)*error).mean())
        coverage=[float(np.mean(y<=q[:,i]))for i in range(len(LEVELS))]
        # Upper-tail expected cost, integrating the quantile atoms with partial end-bin weights.
        weights=np.maximum(0,np.minimum(1/17,(np.arange(17)+1)/17-.8))/.2
        event_score=(q*weights).sum(1)
    err=y-q80
    event=y>event_threshold
    lower=float(np.mean(y<q80));upper=float(np.mean(y<=q80))
    return dict(mean_rmse=None if point is None else float(np.sqrt(np.mean((point-y)**2))),
        mean_mae=None if point is None else float(np.abs(point-y).mean()),
        q80_pinball=float(np.maximum(.8*err,-.2*err).mean()),q80_coverage=upper,
        q80_strict_coverage=lower,q80_calibration_violation=max(0.,lower-.8,.8-upper),
        quantile_coverage=coverage,crps=crps,pr_auc_ap=average_precision(event,event_score),
        event_threshold=float(event_threshold),positive=int(event.sum()),negative=int((~event).sum()),
        event_note='Training-fold q90 cost threshold; high-cost event, not confirmed spillback.',
        metric_note='AP convention for PR-AUC. CRPS uses midpoint quantile quadrature; single q80 has no full CDF.',
        count=len(y))

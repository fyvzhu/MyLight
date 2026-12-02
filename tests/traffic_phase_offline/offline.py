"""Small nested, traffic-seed-grouped offline probes; no SUMO, Torch or PPO."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT = ROOT/'tests/traffic_phase_branches/results/pilot_v3'
INPUTS = ('phase_geometry', 'raw', 'isr', 'free_nats_isr', 'raw_history')
ALPHAS = (0.0001, 0.001, 0.01, 0.1, 1., 10.)
KERNELS = ('linear', 'rbf')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def center(y):
    return y-y.mean(axis=1, keepdims=True)


def past_statistics(seconds, t, i, n=25):
    """Every interval is [t-window,t); rows at or after t are forbidden."""
    features = []
    for window in (15, 30, 60):
        past = seconds[max(0,t-window):t].astype(float)
        if not len(past): raise ValueError('History needs a positive snapshot time')
        local_q = past[:,6+i]
        features.extend([local_q.mean(), local_q.std(), local_q[-1]-local_q[0],
                         past[:,6+n+i].sum()/len(past), past[:,4].mean(),
                         past[:,2].mean(), past[:,3].mean(),
                         (past[-1,1]-past[0,1])/len(past),
                         (past[-1,0]-past[0,0])/len(past)])
    return np.asarray(features)


def load(source):
    source = Path(source)
    original = json.loads((source/'results.json').read_text())
    if not original['frozen_weights_unchanged']: raise ValueError('Source models changed')
    if not all(c['repeat_exact'] and c['uninterrupted_exact'] for c in original['restore_checks']):
        raise ValueError('Source branch consistency failed')
    states = original['states']; features = {k:[] for k in INPUTS}; hashes = {}
    def read_npz(p):
        hashes[str(p.relative_to(source))] = sha(p)
        with np.load(p, allow_pickle=False) as z: return {k:z[k] for k in z.files}
    cache = {}
    for s in states:
        seed,t,i = s['seed'],s['time'],s['i']
        folder = source/f'traffic_{seed}'
        for filename in ('baseline.npz',s['feature_file']):
            p=folder/filename
            if p not in cache: cache[p]=read_npz(p)
        data=cache[folder/s['feature_file']]; trajectory=cache[folder/'baseline.npz']
        if len(s['branches'])!=5: raise ValueError('This small probe requires the recorded five legal phases')
        if any(b['phase']!=a for a,b in enumerate(s['branches'])): raise ValueError('Phase indexing changed')
        if np.any(data['mask'][i]): raise ValueError('Unexpected masked candidate')
        previous=int(trajectory['actions'][t//15-1,i])
        raw=data['observation'][i].astype(float).ravel()
        history=past_statistics(trajectory['seconds'],t,i)
        aux=[]
        for a in range(5):
            # Common causal action/geometry inputs, identical for all feature groups.
            aux.append(np.r_[data['phase'][i,a], data['attributes'][i,a],
                             np.eye(5)[a], float(a==previous)])
        aux=np.asarray(aux)
        for name in INPUTS:
            if name=='phase_geometry':
                representation=np.empty((5,0))
            elif name in ('raw','raw_history'):
                context=np.r_[raw,history] if name=='raw_history' else raw
                # Explicit action interactions let the linear control use current state.
                representation=np.stack([np.r_[context,np.outer(np.eye(5)[a],context).ravel()]
                                         for a in range(5)])
            else:
                prefix='free_nats_' if name=='free_nats_isr' else ''
                representation=np.c_[data[prefix+'mu'][i],data[prefix+'logvar'][i]]
            features[name].append(np.c_[aux,representation])
        s['previous_phase']=previous
    hashes['results.json']=sha(source/'results.json')
    hashes['protocol.json']=sha(source/'protocol.json')
    x={k:np.asarray(v,dtype=float) for k,v in features.items()}
    if any(not np.isfinite(v).all() for v in x.values()): raise ValueError('Nonfinite input')
    return original,x,hashes


def choose(scores, states):
    out=[]
    for score,s in zip(scores,states):
        ties=np.flatnonzero(np.isclose(score,score.min(),rtol=0,atol=1e-9))
        prev=s['previous_phase'];out.append(int(prev if prev in ties else ties[0]))
    return np.asarray(out)


def kernel_pair(train, test, kind):
    n,a,d=train.shape
    tr=train.reshape(-1,d);te=test.reshape(-1,d)
    mean=tr.mean(axis=0);scale=tr.std(axis=0)
    keep=scale>1e-7
    tr=(tr[:,keep]-mean[keep])/scale[keep];te=(te[:,keep]-mean[keep])/scale[keep]
    divisor=max(tr.shape[1],1)
    if kind=='linear':
        kt=tr@tr.T/divisor;kx=te@tr.T/divisor
    else:
        dt=np.maximum(0,(tr*tr).sum(1)[:,None]+(tr*tr).sum(1)[None,:]-2*tr@tr.T)/divisor
        dx=np.maximum(0,(te*te).sum(1)[:,None]+(tr*tr).sum(1)[None,:]-2*te@tr.T)/divisor
        bandwidth=float(np.median(dt[dt>1e-10])) if np.any(dt>1e-10) else 1.
        kt=np.exp(-dt/(2*bandwidth));kx=np.exp(-dx/(2*bandwidth))
    def block_rows(k):
        return k-np.repeat(k.reshape(-1,a,k.shape[1]).mean(1),a,axis=0)
    # Only causal candidate features are used in these within-state contrasts.
    kt=block_rows(block_rows(kt).T).T
    kx=block_rows(block_rows(kx.T).T)
    norm=max(float(np.trace(kt)/len(kt)),1e-12)
    kt/=norm;kx/=norm
    eig,vec=np.linalg.eigh((kt+kt.T)/2)
    return np.maximum(eig,0),vec,kx


def calibrated_pressure(y, pressure_train, pressure_test):
    denom=float((pressure_train**2).sum())
    beta=max(0.,float((pressure_train*y).sum())/denom) if denom else 0.
    return beta*pressure_train,beta*pressure_test,beta


def predictions(train_x,test_x,y,p_train,p_test,mode,kind):
    if mode=='pressure_residual':
        base_tr,base_te,beta=calibrated_pressure(y,p_train,p_test)
    else:
        base_tr=np.zeros_like(y);base_te=np.zeros_like(p_test);beta=0.
    eig,vec,cross=kernel_pair(train_x,test_x,kind)
    projection=vec.T@(y-base_tr).ravel();n=y.size
    result={}
    for alpha in ALPHAS:
        coefficient=vec@(projection/(eig+alpha*n))
        result[alpha]=(base_te+(cross@coefficient).reshape(base_te.shape),
                       float((eig/(eig+alpha*n)).sum()),beta)
    return result


def score(y, selected):
    return y[np.arange(len(y)),selected]-y.min(axis=1)


def fit_nested(x,y,p,seeds,states,mode):
    out=np.zeros_like(y);folds=[]
    for held in sorted(set(seeds)):
        train=np.flatnonzero(seeds!=held);test=np.flatnonzero(seeds==held)
        assert not set(seeds[train]) & set(seeds[test])
        scores={(k,a):[] for k in KERNELS for a in ALPHAS}
        errors={k:[] for k in scores}
        inner_splits=[]
        for validation in sorted(set(seeds[train])):
            inner_train=np.flatnonzero((seeds!=held)&(seeds!=validation))
            inner_val=np.flatnonzero(seeds==validation)
            inner_splits.append(dict(train_seeds=sorted(set(seeds[inner_train].tolist())),validation_seed=int(validation)))
            assert held not in seeds[inner_train] and held not in seeds[inner_val]
            for kind in KERNELS:
                pred=predictions(x[inner_train],x[inner_val],y[inner_train],p[inner_train],p[inner_val],mode,kind)
                for alpha,(v,_,_) in pred.items():
                    key=(kind,alpha)
                    selected=choose(v,[states[i] for i in inner_val])
                    scores[key].append(float(score(y[inner_val],selected).mean()))
                    errors[key].append(float(np.mean((v-y[inner_val])**2)))
        best=min(scores,key=lambda k:(np.mean(scores[k]),np.mean(errors[k]),-k[1],k[0]))
        kind,alpha=best
        pred,df,beta=predictions(x[train],x[test],y[train],p[train],p[test],mode,kind)[alpha]
        out[test]=pred
        folds.append(dict(heldout_seed=int(held),train_seeds=sorted(set(seeds[train].tolist())),
            inner_splits=inner_splits,kernel=kind,alpha=alpha,effective_df=df,pressure_beta=beta,
            inner_mean_regret=float(np.mean(scores[best])),
            candidates=[dict(kernel=k,alpha=a,mean_regret=float(np.mean(v)),
                             mean_squared_error=float(np.mean(errors[(k,a)]))) for (k,a),v in scores.items()]))
    return out,folds


def metric(states, actions, horizon):
    outcomes=[];regrets=[];normalized=[];hits=[];agreements=[]
    for s,a in zip(states,actions):
        costs=[b['costs'][str(horizon)] for b in s['branches']]
        y=np.asarray([c['regional_queue_vehicle_seconds'] for c in costs])
        v=costs[int(a)];regret=float(y[a]-y.min());span=float(y.max()-y.min())
        regrets.append(regret);hits.append(regret<=1.)
        if span>0:normalized.append(regret/span)
        outcomes.append(v);agreements.append(int(a)==s['pressure'])
    return dict(regret=float(np.mean(regrets)),max_regret=max(regrets),
                normalized_regret=float(np.mean(normalized)) if normalized else None,
                best_hit=float(np.mean(hits)),pressure_agreement=float(np.mean(agreements)),
                outcomes={k:float(np.mean([v[k] for v in outcomes])) for k in outcomes[0]})


def run(source,output):
    started=time.monotonic();source=source.resolve();output=output.resolve()
    if not output.is_relative_to(HERE/'results'):raise ValueError('Use this framework results/ directory')
    if output.exists():raise ValueError('Choose a fresh --output; completed evidence must not be overwritten')
    original,x,hashes=load(source);states=original['states'];seeds=np.asarray([s['seed'] for s in states])
    if len(set(seeds))<4:raise ValueError('Need at least four whole traffic-seed groups')
    output.mkdir(parents=True)
    protocol=dict(source=str(source),source_hashes=hashes,code_sha256=sha(__file__),
                  primary_horizon=60,horizons=[15,30,60],inputs=list(INPUTS),alphas=ALPHAS,kernels=KERNELS,
                  feature_dimensions={k:v.shape[-1] for k,v in x.items()},
                  target='Within-state centered regional stopped vehicle seconds / horizon; action ranking only.',
                  history='Causal 15/30/60s aggregate queue, discharge, pending, outstanding and network flow statistics; not full past observations.',
                  common_inputs='Candidate phase, static attributes, phase identity, previous-phase indicator.',
                  validation='Outer leave-one-traffic-seed-out; inner leave-one-training-seed-out selects kernel/alpha by mean ranking regret, then MSE.',
                  ppo_updates=0,simulator_steps=0,offline_fitted=True,neural_network_gradient_steps=0,
                  limits=['Only 36 states / four traffic trajectories from one training seed; not independent 180 samples.',
                          'States were adaptively selected for queue/receiving proxies, not a representative population.',
                          'All input alternatives use the same causal geometry/action features; their dimensions differ.',
                          'ISR contains no temporal GRU state; raw_history is an extra-information control, not an isolated architecture comparison.',
                          'Kernel ridge failure cannot exclude a better predictor with more independent data.',
                          'These already examined development seeds are not a final untouched test set.',
                          'No whole-episode ATT gain or new Actor policy has been tested.'])
    write(output/'protocol.json',protocol)
    summaries={};prediction_records={};fits={}
    for horizon in protocol['horizons']:
        y=np.asarray([[b['costs'][str(horizon)]['regional_queue_vehicle_seconds']/horizon for b in s['branches']] for s in states])
        y=center(y);p=center(-np.asarray([s['pressure_scores'] for s in states],dtype=float))
        choices={m:np.asarray([s[m] for s in states]) for m in ('unicorn_argmax','free_nats_argmax','pressure','queue_model')}
        fitted_predictions={};fits[str(horizon)]={}
        for name in INPUTS:
            for mode in ('direct','pressure_residual'):
                method=f'{name}/{mode}'
                pred,folds=fit_nested(x[name],y,p,seeds,states,mode)
                choices[method]=choose(pred,states);fitted_predictions[method]=pred;fits[str(horizon)][method]=folds
                print(f'[Offline] H={horizon} {method} heldout_regret={score(y,choices[method]).mean()*horizon:.2f}',flush=True)
        groups={}
        selectors={'all':np.arange(len(states))}
        selectors.update({f'seed_{s}':np.flatnonzero(seeds==s) for s in sorted(set(seeds))})
        selectors.update({c:np.asarray([i for i,s in enumerate(states) if s['category']==c])
                          for c in sorted({s['category'] for s in states})})
        for group,idx in selectors.items():
            groups[group]={}
            for method,actions in choices.items():
                m=metric([states[i] for i in idx],actions[idx],horizon)
                if method in fitted_predictions:
                    pred=fitted_predictions[method]
                    m['centered_rmse']=float(np.sqrt(np.mean((pred[idx]-y[idx])**2))*horizon)
                    m['centered_mae']=float(np.mean(np.abs(pred[idx]-y[idx]))*horizon)
                    pairs=[(i,a,b) for i in idx for a in range(5) for b in range(a+1,5)
                           if abs((y[i,a]-y[i,b])*horizon)>1.]
                    m['pairwise_accuracy']=float(np.mean([np.sign(pred[i,a]-pred[i,b])==np.sign(y[i,a]-y[i,b]) for i,a,b in pairs])) if pairs else None
                    m['better_than_pressure_states']=int(sum(score(y[idx],actions[idx])<score(y[idx],choices['pressure'][idx])-1/horizon))
                    m['worse_than_pressure_states']=int(sum(score(y[idx],actions[idx])>score(y[idx],choices['pressure'][idx])+1/horizon))
                groups[group][method]=m
        summaries[str(horizon)]=groups
        prediction_records[str(horizon)]=[dict(seed=s['seed'],time=s['time'],tls=s['tls'],category=s['category'],
            centered_target=(y[i]*horizon).tolist(),actions={m:int(a[i]) for m,a in choices.items()},
            centered_predictions={m:(v[i]*horizon).tolist() for m,v in fitted_predictions.items()}) for i,s in enumerate(states)]
    for rel,h in hashes.items():
        if sha(source/rel)!=h:raise RuntimeError('Source data changed during fitting')
    report=dict(protocol=protocol,states=len(states),candidate_labels=sum(len(s['branches']) for s in states),
                independent_traffic_groups=len(set(seeds)),wall_seconds=time.monotonic()-started,summary=summaries,
                source_files_unchanged=True)
    write(output/'report.json',report);write(output/'folds.json',fits);write(output/'predictions.json',prediction_records)
    lines=['# Offline phase ranking probes','',f'States: {len(states)}; whole traffic groups: {len(set(seeds))}; PPO updates: 0. Small supervised kernel-ridge fits were performed.',
           '', '|Method|15s regret|30s regret|60s regret|60s best hit|60s centered RMSE|',
           '|---|---:|---:|---:|---:|---:|']
    for m,v in summaries['60']['all'].items():
        rmse=f"{v['centered_rmse']:.2f}" if 'centered_rmse' in v else 'N/A'
        lines.append(f"|{m}|{summaries['15']['all'][m]['regret']:.2f}|{summaries['30']['all'][m]['regret']:.2f}|{v['regret']:.2f}|{v['best_hit']:.3f}|{rmse}|")
    lines+=['',*protocol['limits']]
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print('[Complete]',output/'report.md',flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path,default=HERE/'results/probe_v2')
    args=parser.parse_args();run(args.source,args.output)

"""Fixed train/confirmation evaluation of short-horizon traffic mechanisms."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('reused_offline_probe',ROOT/'tests/traffic_phase_offline/offline.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
GROUPS=('phase_geometry','raw','isr','free_nats_isr','movement_history','movement_receiving')


def load(study):
    original,base,hashes=old.load(study/'collected')
    states=original['states'];features={k:[] for k in GROUPS}
    for s in states:
        folder=study/'collected'/f"traffic_{s['seed']}";path=folder/f"movement_{s['time']}.npz"
        hashes[str(path.relative_to(study/'collected'))]=old.sha(path)
        with np.load(path,allow_pickle=False) as z:
            if int(z['current_time'])!=s['time'] or not (z['past_times']<z['current_time']).all():
                raise ValueError('Future or misaligned movement feature')
            current=z['current'][s['i']].astype(float);past=z['past'][:,s['i']].astype(float)
            yellow=float(z['yellow_seconds']);period=float(z['green_seconds'])
        with np.load(folder/s['feature_file'],allow_pickle=False) as z:phase=z['phase'][s['i']].astype(float)
        h=np.c_[current[:,:3],(current[None,:,:3]-past[:,:,:3]).transpose(1,0,2).reshape(12,-1)]
        receive=np.c_[current[:,3:],(current[None,:,3:]-past[:,:,3:]).transpose(1,0,2).reshape(12,-1)]
        # Explicit demand/receiving couplings, so the linear control can use them.
        receive=np.c_[receive,current[:,0]*current[:,3],current[:,2]*current[:,3],
                       current[:,0]*current[:,5],np.minimum(current[:,0]+current[:,2],current[:,4])]
        history=[];receiving=[]
        switch_scores=[];receiving_scores=[]
        for a in range(5):
            switch=float(a!=s['previous_phase'])
            history.append(np.r_[h.ravel(),(h*phase[a,:,None]).ravel(),period-yellow*switch,yellow*switch])
            receiving.append(np.r_[receive.ravel(),(receive*phase[a,:,None]).ravel()])
            switch_scores.append(s['pressure_scores'][a]*(period-yellow*switch))
            receiving_scores.append(float((phase[a]*(current[:,0]*current[:,3]-current[:,1])).sum())*(period-yellow*switch))
        s['switch_pressure']=int(old.choose(-np.asarray([switch_scores]),[s])[0])
        s['receiving_switch_pressure']=int(old.choose(-np.asarray([receiving_scores]),[s])[0])
        for name in ('phase_geometry','raw','isr','free_nats_isr'):features[name].append(base[name][len(features[name])])
        features['movement_history'].append(np.c_[base['raw'][len(features['movement_history'])],np.asarray(history)])
        features['movement_receiving'].append(np.c_[features['movement_history'][-1],np.asarray(receiving)])
    features={k:np.asarray(v) for k,v in features.items()}
    if any(not np.isfinite(x).all() for x in features.values()):raise ValueError('Nonfinite feature')
    return original,features,hashes


def multi_predictions(train_x,test_x,y,p_train,p_test,mode,kind):
    beta=np.zeros(3)
    if mode=='pressure_residual':
        denominator=float((p_train**2).sum())
        if denominator:
            beta=(p_train[...,None]*y).sum(axis=(0,1))/denominator
            beta[:2]=np.maximum(beta[:2],0)
    train_base=p_train[...,None]*beta;test_base=p_test[...,None]*beta
    eigen,vectors,cross=old.kernel_pair(train_x,test_x,kind)
    projection=vectors.T@(y-train_base).reshape(-1,3);n=p_train.size
    out={}
    for alpha in old.ALPHAS:
        coefficient=vectors@(projection/(eigen[:,None]+alpha*n))
        pred=test_base+(cross@coefficient).reshape(*p_test.shape,3)
        out[alpha]=(pred,float((eigen/(eigen+alpha*n)).sum()),beta.tolist())
    return out


def train_and_predict(x,y,p,seeds,states,test_x,test_p,mode,heads,pairs):
    """There is deliberately no confirmation-label argument."""
    losses={head:{(kind,alpha):[] for kind in old.KERNELS for alpha in old.ALPHAS} for head in heads}
    errors={head:{key:[] for key in losses[head]} for head in heads}
    splits=[]
    for pair in pairs:
        validation=np.flatnonzero(np.isin(seeds,pair));train=np.flatnonzero(~np.isin(seeds,pair))
        if not len(validation) or not len(train):raise ValueError('Missing fixed training CV group')
        assert not set(seeds[train])&set(seeds[validation])
        splits.append(dict(training_seeds=sorted(set(seeds[train].tolist())),validation_seeds=pair))
        for kind in old.KERNELS:
            predicted=multi_predictions(x[train],x[validation],y[train],p[train],p[validation],mode,kind)
            for alpha,(pred,_,_) in predicted.items():
                for head in heads:
                    actions=old.choose(pred[:,:,head],[states[i] for i in validation])
                    losses[head][kind,alpha].append(float(old.score(y[validation,:,0],actions).mean()))
                    errors[head][kind,alpha].append(float(np.mean((pred[:,:,head]-y[validation,:,head])**2)))
    selected={h:min(losses[h],key=lambda key:(np.mean(losses[h][key]),np.mean(errors[h][key]),-key[1],key[0])) for h in heads}
    final={kind:multi_predictions(x,test_x,y,p,test_p,mode,kind) for kind in sorted({key[0] for key in selected.values()})}
    result={};records={}
    for head,(kind,alpha) in selected.items():
        pred,df,beta=final[kind][alpha];result[head]=pred
        records[head]=dict(kernel=kind,alpha=alpha,effective_df=df,pressure_scales=beta,splits=splits,
            selection_target='Actual regional cost regret on training CV seeds, not confirmation seeds.',
            candidates=[dict(kernel=k,alpha=a,cv_regret=float(np.mean(v)),cv_mse=float(np.mean(errors[head][k,a])))
                        for (k,a),v in losses[head].items()])
    return result,records


def screen(rows,seed_rows,rules,method):
    requirements=rules['advance_to_online_screen_requirements'];candidate=rows[method]
    pressure=rows['pressure'];geometry=rows['phase_geometry/pressure_residual']
    tests=dict(mean_regret_vs_pressure=candidate['regret']<=pressure['regret']*(1-requirements['primary_mean_regret_reduction_vs_pressure']),
               mean_regret_vs_geometry=candidate['regret']<=geometry['regret']*(1-requirements['primary_mean_regret_reduction_vs_phase_geometry_residual']))
    for control in ('switch_pressure','receiving_switch_pressure'):
        tests['mean_regret_vs_'+control]=candidate['regret']<=rows[control]['regret']*(1-requirements['primary_mean_regret_reduction_vs_each_fixed_traffic_control'])
    wins=sum(group[method]['regret']<group['pressure']['regret']-1 for group in seed_rows.values())
    tests['seed_wins']=wins>=requirements['confirmation_seeds_better_than_pressure_by_over_one_vehicle_second']
    c=candidate['outcomes'];b=pressure['outcomes']
    for metric,key in [('pending_vehicle_seconds','maximum_relative_pending_increase'),
                       ('all_unfinished_vehicle_seconds','maximum_relative_outstanding_increase'),
                       ('global_queue_vehicle_seconds','maximum_relative_global_queue_increase')]:
        tests[metric]=c[metric]<=b[metric]*(1+requirements[key])+1e-9
    for metric,key in [('network_completed','maximum_relative_completed_decrease'),
                       ('focal_discharge','maximum_relative_discharge_decrease')]:
        tests[metric]=c[metric]>=b[metric]*(1-requirements[key])-1e-9
    tests['teleports']=c['teleports']<=b['teleports']+1e-9
    return dict(pass_screen=bool(all(tests.values())),seed_wins=int(wins),tests={k:bool(v) for k,v in tests.items()})


def execute(study,output):
    start=time.monotonic();study=study.resolve();output=output.resolve()
    if not output.is_relative_to(HERE/'results') or output.exists():raise ValueError('Use a fresh directory in this framework/results')
    plan=json.loads((study/'plan.json').read_text());rules=json.loads((HERE/'screening.json').read_text())
    checks=json.loads((study/'collection_checks.json').read_text())
    if checks['smoke'] or checks['status']!='passed':raise ValueError('Use the completed full collection')
    original,x,hashes=load(study);states=original['states'];seeds=np.asarray([s['seed'] for s in states])
    train=np.flatnonzero(np.isin(seeds,rules['training_seeds']));test=np.flatnonzero(np.isin(seeds,rules['confirmation_seeds']))
    assert set(plan['training_traffic_seeds'])==set(rules['training_seeds'])
    assert set(plan['confirmation_traffic_seeds'])==set(rules['confirmation_seeds'])
    assert len(train)+len(test)==len(states) and not set(seeds[train])&set(seeds[test])
    if len(train)!=72 or len(test)!=36:raise ValueError('Registered 8+4 seeds must have nine states each')
    output.mkdir(parents=True)
    protocol=dict(plan=plan,screening_rules=rules,screening_sha256=old.sha(HERE/'screening.json'),
        source=str(study),source_sha256=hashes,
        feature_dimensions={k:v.shape[-1] for k,v in x.items()},
        execution_code_sha256=old.sha(__file__),reused_offline_sha256=old.sha(ROOT/'tests/traffic_phase_offline/offline.py'),
        training_states=len(train),confirmation_states=len(test),ppo_updates=0,offline_supervised_fit=True,
        targets=['centered regional queue vehicle seconds / horizon','centered focal endpoint queue','centered focal aggregate discharge'],
        limits=['The three outcome heads share a kernel but are independent ridge outputs; this is not learned multi-task representation improvement.',
                'Relative phase outcomes are predicted; absolute scene cost prediction is not evaluated.',
                'All alternatives are fixed development comparisons; no final holdout or whole-episode ATT improvement is claimed.'])
    old.write(output/'protocol.json',protocol)
    report={};predictions={};models={}
    for horizon in (15,30):
        y=np.asarray([[[b['costs'][str(horizon)]['regional_queue_vehicle_seconds']/horizon,
                       b['costs'][str(horizon)]['focal_queue_end'],b['costs'][str(horizon)]['focal_discharge']]
                      for b in s['branches']] for s in states]);y=old.center(y)
        pressure=old.center(-np.asarray([s['pressure_scores'] for s in states],dtype=float))
        test_states=[states[i] for i in test]
        choices={m:np.asarray([s[m] for s in test_states]) for m in ('pressure','switch_pressure','receiving_switch_pressure',
                                                                'queue_model','unicorn_argmax','free_nats_argmax')}
        choices['keep_phase']=np.asarray([s['previous_phase'] for s in test_states])
        fitted={};records={}
        for name in GROUPS:
            modes=('direct','pressure_residual') if name=='raw' else ('pressure_residual',)
            for mode in modes:
                heads=(0,1) if name in ('raw','free_nats_isr','movement_receiving') and mode=='pressure_residual' else (0,)
                predicted,cv=train_and_predict(x[name][train],y[train],pressure[train],seeds[train],
                    [states[i] for i in train],x[name][test],pressure[test],mode,heads,rules['training_cv_validation_pairs'])
                for head,pred in predicted.items():
                    suffix='/terminal_queue' if head==1 else ''
                    method=f'{name}/{mode}{suffix}'
                    choices[method]=old.choose(pred[:,:,head],test_states);fitted[method]=pred
                    records[method]=cv[head]
                    value=old.score(y[test,:,0],choices[method]).mean()*horizon
                    print(f'[Confirmation] H={horizon} {method} regional_regret={value:.2f}',flush=True)
        summaries={};selectors={'all':np.arange(len(test))}
        selectors.update({f'seed_{s}':np.flatnonzero(seeds[test]==s) for s in rules['confirmation_seeds']})
        selectors.update({c:np.asarray([i for i,s in enumerate(test_states) if s['category']==c])
                          for c in ('normal','high_queue','receiving_pressure_proxy')})
        for group,idx in selectors.items():
            summaries[group]={}
            for method,actions in choices.items():
                value=old.metric([test_states[i] for i in idx],actions[idx],horizon)
                if method in fitted:
                    pred=fitted[method];error=pred[idx]-y[test][idx]
                    value['prediction_rmse']=dict(regional_cost=float(np.sqrt((error[:,:,0]**2).mean())*horizon),
                        terminal_queue=float(np.sqrt((error[:,:,1]**2).mean())),discharge=float(np.sqrt((error[:,:,2]**2).mean())))
                summaries[group][method]=value
        seed_rows={k:v for k,v in summaries.items() if k.startswith('seed_')}
        gating={m:screen(summaries['all'],seed_rows,rules,m) for m in fitted}
        report[str(horizon)]=dict(summary=summaries,screening=gating)
        models[str(horizon)]=records
        predictions[str(horizon)]=[dict(seed=s['seed'],time=s['time'],tls=s['tls'],category=s['category'],
            targets=y[test][i].tolist(),actions={m:int(v[i]) for m,v in choices.items()},
            predictions={m:v[i].tolist() for m,v in fitted.items()}) for i,s in enumerate(test_states)]
    assert all(old.sha(study/'collected'/rel)==value for rel,value in hashes.items())
    result=dict(protocol=protocol,horizons=report,source_files_unchanged=True,wall_seconds=time.monotonic()-start)
    old.write(output/'report.json',result);old.write(output/'models.json',models);old.write(output/'predictions.json',predictions)
    lines=['# New-development-seed traffic mechanism check','',
        'Frozen Unicorn; zero PPO updates; eight training traffic seeds and four separate confirmation seeds.',
        '', '|Selector|15s regret|30s regret|15s seed wins vs pressure|15s screen passed|',
        '|---|---:|---:|---:|---|']
    for m,v in report['15']['summary']['all'].items():
        screen_result=report['15']['screening'].get(m,{})
        lines.append(f"|{m}|{v['regret']:.2f}|{report['30']['summary']['all'][m]['regret']:.2f}|{screen_result.get('seed_wins','N/A')}|{screen_result.get('pass_screen','N/A')}|")
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    print('[Complete]',output/'report.md',flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=HERE/'results/mechanism_v1')
    p.add_argument('--output',type=Path,default=HERE/'results/offline_v1')
    args=p.parse_args();execute(args.study,args.output)

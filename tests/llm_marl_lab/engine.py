"""Owned traffic collection or offline optimization, with atomic full recovery."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import signal
import time
import numpy as np
import torch
from common import (read,write,digest,make_learner,seed_all,capture_rng,restore_rng,
    save_torch,append_jsonl,rollback_jsonl,lease,sha,OFFLINE,dataset_fingerprint,engine_lease,is_selection_round,selection_score)
from traffic_env import TrafficEnv
from worker import collect,evaluate_model


def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


def load(path):return torch.load(path,map_location='cpu',weights_only=False)


def valid_att(report):
    rows=report['episodes']
    if not rows or any(r['completed_vehicles']<=0 or not np.isfinite(r['ATT']) or r['ATT']<=0 for r in rows):return None
    return float(np.mean([r['ATT'] for r in rows]))


def execute(study,method,until,serial_workers=False):
    with engine_lease(Path(study)/'cases'/method) as generation:
        return _execute_locked(study,method,until,serial_workers,generation)


def _execute_locked(study,method,until,serial_workers,generation):
    torch.set_num_threads(1);study=Path(study)
    p=read(study/'protocol.json');case=study/'cases'/method;case.mkdir(parents=True,exist_ok=True)
    offline=method in OFFLINE
    config=p['learner_config'];device=p['device'];network=p['config']['training']['networks'][0]['name']
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    seed_all(p['seed'])
    probe=TrafficEnv(case/'probe',network,0,method,p['training_seconds'])
    try:spec=probe.spec;spec['hidden_dim']=config['hidden_dim']
    finally:probe.close()
    learner=make_learner(method,spec,config,device)
    data=[];holdout=[];data_info={}
    if offline:
        if not p['dataset_path']:raise ValueError('Offline method needs --dataset; collect shared data before creating study')
        directory=Path(p['dataset_path'])
        if dataset_fingerprint(directory)!=p['dataset_id']:raise ValueError('Immutable dataset changed')
        data=load(directory/'train.pt');holdout=load(directory/'holdout.pt');data_info=read(directory/'manifest.json')
        learner.ingest_dataset(data)
    workers=p['worker_count'];worker_rng=[np.random.RandomState(p['seed']+i+1).get_state() for i in range(workers)]
    committed=0;best_att=None;best_round=None;best_state=None;history=[]
    counters=dict(worker_episodes=0,sumo_seconds=0,gradient_updates=0,
                  offline_dataset_episodes=len(data)+len(holdout),
                  offline_collection_sumo_seconds=data_info.get('sumo_seconds',0),
                  validation_episodes=0,validation_sumo_seconds=0)
    checkpoint=case/'checkpoints/latest.pt';protocol_id=digest(p)
    if checkpoint.exists():
        state=load(checkpoint)
        if state['protocol_id']!=protocol_id or state['method']!=method:raise ValueError('Checkpoint protocol mismatch')
        learner.load_state_dict(state['learner']);worker_rng=state['worker_rng'];committed=state['round']
        best_att=state['best_att'];best_round=state['best_round'];best_state=state['best_state']
        history=state['validation_history'];counters=state['counters'];restore_rng(state['rng'])
        print(f'[Resume] {method} committed_round={committed} target={until}',flush=True)
    if until<committed:raise ValueError(f'Target {until} precedes committed round {committed}')
    for filename in ('training.jsonl','sampling.jsonl','learner.jsonl','validation.jsonl','diagnostic_validation.jsonl','holdout.jsonl'):
        rollback_jsonl(case/filename,committed)
    stop=False
    def request_stop(signum,frame):
        nonlocal stop
        stop=True;print('[Interrupt] Finish current owned round, commit, then stop; repeat the command to resume.',flush=True)
    signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
    pool=None if offline or serial_workers else ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'))
    started=time.monotonic();current=committed
    def progress(phase,**extra):
        write(case/'progress.json',dict(phase=phase,round=current,committed_round=committed,until=until,
            best_att=best_att,seconds=time.monotonic()-started,learning_mode='offline' if offline else 'online',**extra))
    def endpoint():
        target=case/'stages'/str(current);target.mkdir(parents=True,exist_ok=True)
        save_torch(target/'final.pt',dict(method=method,spec=spec,learner=cpu_tree(learner.state_dict()),round=current,protocol_id=protocol_id))
        if best_state is not None:
            save_torch(target/'best.pt',dict(method=method,spec=spec,learner=best_state,round=best_round,best_att=best_att,protocol_id=protocol_id))
        write(target/'summary.json',dict(round=current,best_att=best_att,best_round=best_round,
            validation_history=history,counters=counters,learning_mode='offline' if offline else 'online',
            dataset_id=p['dataset_id'] if offline else None))
    def commit():
        nonlocal committed
        payload=dict(version=1,method=method,spec=spec,protocol_id=protocol_id,round=current,
            learner=cpu_tree(learner.state_dict()),worker_rng=worker_rng,rng=capture_rng(),
            best_att=best_att,best_round=best_round,best_state=best_state,
            validation_history=history,counters=counters)
        if checkpoint.exists():
            import os
            previous=checkpoint.with_name('previous.pt')
            if previous.exists():previous.unlink()
            os.link(checkpoint,previous)
        save_torch(checkpoint,payload);committed=current
        if best_state is not None:
            save_torch(case/'best.pt',dict(method=method,spec=spec,learner=best_state,round=best_round,best_att=best_att,protocol_id=protocol_id))
        write(case/'committed.json',dict(round=current,counters=counters,best_att=best_att,best_round=best_round))
        progress('committed');print(f'[Checkpoint] {method} round={current} best_ATT={best_att}',flush=True)
    try:
        for current in range(committed+1,until+1):
            summaries=[];episodes=[];sample_seconds=0.
            if not offline:
                progress('sampling');begin=time.monotonic();sampling=cpu_tree(learner.state_dict())
                jobs=[dict(method=method,spec=spec,learner_config=config,learner=sampling,case=str(case),network=network,
                    worker=i,horizon=p['training_seconds'],round=current,traffic_rng=worker_rng[i],
                    policy_seed=p['seed']+1000003*current+i,epsilon=0.,
                    generation=generation,
                    detail=current==1 or current%25==0 or current==until) for i in range(workers)]
                with lease(study,'sampling',2):
                    results=list(pool.map(collect,jobs)) if pool else [collect(job) for job in jobs]
                for i,(episode,rng,summary) in enumerate(results):
                    worker_rng[i]=rng;episodes.append(episode);summaries.append(summary)
                    append_jsonl(case/'sampling.jsonl',summary)
                counters['worker_episodes']+=workers;counters['sumo_seconds']+=workers*p['training_seconds']
                sample_seconds=time.monotonic()-begin
            progress('offline_learning' if offline else 'learning')
            begin=time.monotonic();metrics=[]
            updates=config['offline_updates_per_round'] if offline else 1
            with lease(study,'update',1):
                for update in range(updates):
                    if offline:
                        indices=np.random.choice(len(data),size=min(config['batch_size'],len(data)),replace=False)
                        batch=[data[int(i)] for i in indices]
                    else:batch=episodes
                    measured=learner.learn(batch)
                    measured={k:float(v) for k,v in measured.items() if np.isscalar(v) and not isinstance(v,(str,bytes))}
                    if not measured or not all(np.isfinite(v) for v in measured.values()):
                        raise FloatingPointError(f'Invalid {method} metrics: {measured}')
                    metrics.append(measured);counters['gradient_updates']+=1
                    append_jsonl(case/'learner.jsonl',dict(round=current,update_in_round=update+1,**measured))
            training=dict(round=current,learning_mode='offline' if offline else 'online',
                sample_seconds=sample_seconds,learn_seconds=time.monotonic()-begin,**counters,
                reward_mean=float(np.mean([ep['rewards'].sum(0).mean() for ep in episodes])) if episodes else None,
                completed_mean=float(np.mean([s['completed'] for s in summaries])) if summaries else None,
                pending_mean=float(np.mean([s['pending'] for s in summaries])) if summaries else None,
                metrics={key:float(np.mean([r[key] for r in metrics if key in r])) for key in set().union(*(r.keys() for r in metrics))})
            append_jsonl(case/'training.jsonl',training)
            losses=' '.join(f'{k}={v:.4g}' for k,v in training['metrics'].items() if any(w in k for w in ('loss','stage','accuracy','gate')))
            print(f'[Round] {method} {current}/{until} sample={sample_seconds:.1f}s learn={training["learn_seconds"]:.1f}s {losses}',flush=True)
            eligible=is_selection_round(current,p)
            validation=eligible or current==until
            if validation:
                progress('validation');rng=capture_rng()
                candidate=case/('validation' if eligible else 'diagnostic_validation')/f'round_{current:08d}'/'candidate.pt'
                validation_state=copy.deepcopy(cpu_tree(learner.state_dict()))
                save_torch(candidate,dict(method=method,spec=spec,learner=validation_state,round=current,protocol_id=protocol_id))
                teacher_report=None
                try:
                    if offline and hasattr(learner,'diagnose'):
                        measured=learner.diagnose(holdout)
                        append_jsonl(case/'holdout.jsonl',dict(round=current,**measured))
                    evaluation_learner=make_learner(method,spec,config,'cpu')
                    evaluation_learner.load_state_dict(validation_state)
                    with lease(study,'validation',1):
                        report=evaluate_model(evaluation_learner,method,spec,p,candidate.parent)
                        if method=='mosdt' and (current%config.get('teacher_probe_every',100)==0 or current==until):
                            class TeacherView:
                                device='cpu'
                                def act(self,*args,**kwargs):return evaluation_learner.act_teacher(*args,**kwargs)
                            teacher_report=evaluate_model(TeacherView(),method,spec,p,
                                case/'teacher_validation'/f'round_{current:08d}')
                finally:
                    learner.load_state_dict(validation_state)
                    restore_rng(rng)
                counters['validation_episodes']+=len(p['config']['validation']['seeds'])
                counters['validation_sumo_seconds']+=len(p['config']['validation']['seeds'])*p['config']['validation']['max_steps']
                if teacher_report is not None:
                    counters['validation_episodes']+=len(p['config']['validation']['seeds'])
                    counters['validation_sumo_seconds']+=len(p['config']['validation']['seeds'])*p['config']['validation']['max_steps']
                report['checkpoint_sha256']=sha(candidate);write(candidate.parent/'data/metrics.json',report)
                report['selection_eligible']=eligible
                write(candidate.parent/'data/metrics.json',report)
                score=selection_score(report,p);selected=eligible and score is not None and (best_att is None or score<best_att)
                row=dict(round=current,ATT=score,selected=selected,
                    selection_eligible=eligible,
                    completed_mean=float(np.mean([r['completed_vehicles'] for r in report['episodes']])))
                if teacher_report is not None:
                    teacher_score=valid_att(teacher_report)
                    row.update(teacher_ATT=teacher_score,
                        teacher_ATT_delta=(teacher_score-score) if teacher_score is not None and score is not None else None,
                        teacher_completed_delta=float(np.mean([r['completed_vehicles'] for r in teacher_report['episodes']]))-row['completed_mean'],
                        teacher_performance_measured=True)
                if eligible:history.append(row)
                append_jsonl(case/('validation.jsonl' if eligible else 'diagnostic_validation.jsonl'),row)
                if selected:best_att=score;best_round=current;best_state=copy.deepcopy(cpu_tree(learner.state_dict()))
                # Full recovery lives in latest/previous and exported stages;
                # validation identity is preserved by hash without duplicate optimizers.
                candidate.unlink()
                print(f'[Validation] {method} round={current} ATT={score} selected={selected} best={best_att}',flush=True)
            if validation or current%p['config']['checkpoints']['interval']==0 or current%100==0 or stop:commit()
            if current%100==0:endpoint()
            if stop:break
        if current==until and not stop:
            endpoint();progress('stage_complete');print(f'[Stage complete] {method} round={until}',flush=True)
        return 130 if stop else 0
    finally:
        if pool:pool.shutdown(wait=True,cancel_futures=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--method',required=True)
    parser.add_argument('--until',type=int,required=True);parser.add_argument('--serial-workers',action='store_true')
    args=parser.parse_args();raise SystemExit(execute(args.study,args.method,args.until,args.serial_workers))

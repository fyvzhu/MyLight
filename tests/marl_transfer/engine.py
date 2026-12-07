"""Full-episode off-policy / asynchronous training with atomic resume boundaries."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
from common import (read,write,digest,make_learner,Replay,seed_all,capture_rng,restore_rng,
                    save_torch,append_jsonl,rollback_jsonl,lease,sha,is_selection_round,selection_score)
from traffic_env import TrafficEnv
from worker import collect,evaluate_model


def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value


def valid_att(report):
    rows=report['episodes']
    if not rows or any(r['completed_vehicles']<=0 or not np.isfinite(r['ATT']) or r['ATT']<=0 for r in rows):return None
    return float(np.mean([r['ATT'] for r in rows]))


def execute(study,method,until,serial_workers=False):
    torch.set_num_threads(1)
    p=read(study/'protocol.json');case=study/'cases'/method
    case.mkdir(parents=True,exist_ok=True)
    config=p['learner_config'];device=p['device'];network=p['config']['training']['networks'][0]['name']
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    seed_all(p['seed'])
    probe=TrafficEnv(case/'probe',network,0,method,p['training_seconds'])
    spec=probe.spec;spec['hidden_dim']=config['hidden_dim'];probe.close()
    learner=make_learner(method,spec,config,device)
    replay=Replay(config['replay_capacity'])
    workers=p['worker_count'];worker_rng=[np.random.RandomState(p['seed']+i+1).get_state() for i in range(workers)]
    committed=0;best_att=None;best_round=None;best_state=None;history=[]
    counters=dict(worker_episodes=0,sumo_seconds=0,gradient_updates=0)
    checkpoint=case/'checkpoints/latest.pt';protocol_id=digest(p)
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu')
        if state['protocol_id']!=protocol_id or state['method']!=method:raise ValueError('Checkpoint protocol mismatch')
        learner.load_state_dict(state['learner']);replay.load_state_dict(state['replay'])
        worker_rng=state['worker_rng'];committed=state['round'];best_att=state['best_att'];best_round=state['best_round']
        best_state=state['best_state'];history=state['validation_history'];counters=state['counters']
        restore_rng(state['rng'])
        print(f'[Resume] {method} committed_round={committed} target={until} replay={len(replay.episodes)}',flush=True)
    if until<committed:raise ValueError(f'Target {until} precedes committed round {committed}; use an exported stage')
    for filename in ('training.jsonl','sampling.jsonl','learner.jsonl','validation.jsonl','diagnostic_validation.jsonl'):
        rollback_jsonl(case/filename,committed)
    # Only checkpoints determine committed history, including after SIGKILL.
    if best_state is not None:save_torch(case/'best.pt',dict(method=method,spec=spec,learner=best_state,
                      round=best_round,best_att=best_att,protocol_id=protocol_id))
    elif (case/'best.pt').exists():(case/'best.pt').unlink()
    stop=False
    def request_stop(signum,frame):
        nonlocal stop
        stop=True;print('[Interrupt] finishing the owned round before committing; repeat the same command to resume.',flush=True)
    signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
    pool=None if serial_workers else ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'))
    started=time.monotonic();current=committed
    def progress(phase,**extra):
        write(case/'progress.json',dict(phase=phase,round=current,committed_round=committed,until=until,
                                      best_att=best_att,seconds=time.monotonic()-started,**extra))
    def commit():
        nonlocal committed
        rng=capture_rng()
        payload=dict(version=1,method=method,spec=spec,protocol_id=protocol_id,round=current,
                     learner=cpu_tree(learner.state_dict()),replay=replay.state_dict(),worker_rng=worker_rng,
                     rng=rng,best_att=best_att,best_round=best_round,best_state=best_state,
                     validation_history=history,counters=counters)
        # Keep the last two full states; an atomic replace is the commit point.
        if checkpoint.exists():
            previous=checkpoint.with_name('previous.pt')
            if previous.exists():previous.unlink()
            os.link(checkpoint,previous)
        save_torch(checkpoint,payload);committed=current
        if best_state is not None:
            save_torch(case/'best.pt',dict(method=method,spec=spec,learner=best_state,
                                          round=best_round,best_att=best_att,protocol_id=protocol_id))
        write(case/'committed.json',dict(round=current,counters=counters,best_att=best_att,best_round=best_round))
        progress('committed')
        print(f'[Checkpoint] {method} round={current} best_ATT={best_att}',flush=True)
    def export_endpoint():
        endpoint=case/'stages'/str(current);endpoint.mkdir(parents=True,exist_ok=True)
        save_torch(endpoint/'final.pt',dict(method=method,spec=spec,learner=cpu_tree(learner.state_dict()),
                                          round=current,protocol_id=protocol_id))
        if best_state is not None:
            save_torch(endpoint/'best.pt',dict(method=method,spec=spec,learner=best_state,round=best_round,
                                             best_att=best_att,protocol_id=protocol_id))
        write(endpoint/'summary.json',dict(round=current,best_att=best_att,best_round=best_round,
                                          validation_history=history,counters=counters))
    try:
        for current in range(committed+1,until+1):
            progress('sampling')
            epsilon=config['epsilon_end']+(config['epsilon_start']-config['epsilon_end'])*max(0.,1.-(current-1)/config['epsilon_rounds'])
            sampling=cpu_tree(learner.state_dict())
            jobs=[dict(method=method,spec=spec,learner_config=config,learner=sampling,case=str(case),network=network,
                       worker=i,horizon=p['training_seconds'],round=current,traffic_rng=worker_rng[i],
                       policy_seed=p['seed']+1000003*current+i,epsilon=0. if method=='acac' else epsilon,
                       detail=current==1 or current%25==0 or current==until) for i in range(workers)]
            begin=time.monotonic()
            with lease(study,'sampling',2):
                if pool:
                    futures=[pool.submit(collect,j) for j in jobs]
                    while not all(f.done() for f in futures):
                        time.sleep(.2)
                    results=[f.result() for f in futures]
                else:results=[collect(j) for j in jobs]
            episodes=[];summaries=[]
            for i,(episode,rng,summary) in enumerate(results):
                worker_rng[i]=rng;episodes.append(episode);summaries.append(summary);replay.add(episode)
                append_jsonl(case/'sampling.jsonl',summary)
            counters['worker_episodes']+=workers;counters['sumo_seconds']+=workers*p['training_seconds']
            sample_seconds=time.monotonic()-begin;progress('learning')
            metrics=[];begin=time.monotonic()
            updates=1 if method=='acac' else config['updates_per_round']
            with lease(study,'update',1):
                for update in range(updates):
                    batch=episodes if method=='acac' else replay.sample(config['batch_size'])
                    measured=learner.learn(batch)
                    measured={k:float(v) for k,v in measured.items() if np.isscalar(v)}
                    if not measured or not all(np.isfinite(v) for v in measured.values()):raise FloatingPointError(f'Invalid learner metrics: {measured}')
                    metrics.append(measured);counters['gradient_updates']+=1
                    append_jsonl(case/'learner.jsonl',dict(round=current,update_in_round=update+1,**measured))
            training=dict(round=current,epsilon=epsilon,replay_episodes=len(replay.episodes),
                          replay_total_inserted=replay.inserted,sample_seconds=sample_seconds,
                          learn_seconds=time.monotonic()-begin,
                          reward_mean=float(np.mean([ep['rewards'].sum(0).mean() for ep in episodes])),
                          completed_mean=float(np.mean([r['completed'] for r in summaries])),
                          pending_mean=float(np.mean([r['pending'] for r in summaries])),
                          unfinished_mean=float(np.mean([r['inserted_unfinished'] for r in summaries])),
                          all_unfinished_vehicle_seconds_mean=float(np.mean([r['unfinished_vehicle_seconds'] for r in summaries])),
                          **counters)
            append_jsonl(case/'training.jsonl',training)
            print(f'[Round] {method} {current}/{until} reward={training["reward_mean"]:.3f} '
                  f'completed={training["completed_mean"]:.1f} replay={len(replay.episodes)} '
                  f'sample={sample_seconds:.1f}s learn={training["learn_seconds"]:.1f}s '
                  f'learner_updates={counters["gradient_updates"]}',flush=True)
            eligible=is_selection_round(current,p)
            validation=eligible or current==until
            if validation:
                progress('validation');rng=capture_rng()
                candidate=case/('validation' if eligible else 'diagnostic_validation')/f'round_{current:08d}'/'candidate.pt'
                validation_state=copy.deepcopy(cpu_tree(learner.state_dict()))
                save_torch(candidate,dict(method=method,spec=spec,learner=validation_state,
                                          round=current,protocol_id=protocol_id))
                try:
                    # Official validation uses a separate CPU model. Never advance
                    # the live learner's private sampling RNG or recurrent state.
                    evaluation_learner=make_learner(method,spec,config,'cpu')
                    evaluation_learner.load_state_dict(validation_state)
                    with lease(study,'validation',1):
                        report=evaluate_model(evaluation_learner,method,spec,p,candidate.parent)
                finally:restore_rng(rng)
                report['checkpoint_sha256']=sha(candidate)
                report['selection_eligible']=eligible
                write(candidate.parent/'data/metrics.json',report)
                score=selection_score(report,p);selected=eligible and score is not None and (best_att is None or score<best_att)
                row=dict(round=current,ATT=score,selected=selected,selection_eligible=eligible,
                         completed_mean=float(np.mean([r['completed_vehicles'] for r in report['episodes']])))
                if eligible:history.append(row)
                append_jsonl(case/('validation.jsonl' if eligible else 'diagnostic_validation.jsonl'),row)
                if selected:
                    best_att=score;best_round=current;best_state=validation_state
                print(f'[Validation] {method} round={current} ATT={score} selected={selected} best={best_att}',flush=True)
            if validation or current%p['config']['checkpoints']['interval']==0 or current%100==0 or stop:commit()
            if current%100==0:export_endpoint()
            if stop:break
        if current==until and not stop:
            export_endpoint()
            progress('stage_complete');print(f'[Stage complete] {method} round={until}',flush=True)
        return 130 if stop else 0
    finally:
        if pool:pool.shutdown(wait=True,cancel_futures=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--method',required=True)
    parser.add_argument('--until',type=int,required=True);parser.add_argument('--serial-workers',action='store_true')
    args=parser.parse_args();raise SystemExit(execute(args.study,args.method,args.until,args.serial_workers))

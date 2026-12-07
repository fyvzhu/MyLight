"""Owned SUMO rollout jobs. Spawned processes never attach to a Ray cluster."""
from pathlib import Path
import gzip
import json
import time
import numpy as np
import torch
from common import make_learner,seed_all,write
from traffic_env import TrafficEnv


def reset_evaluation_seed(learner,seed):
    """Seed once for the entire ordered validation/test seed list."""
    seed_all(seed)
    if hasattr(learner,'reset_sampling_seed'):learner.reset_sampling_seed(seed)
    else:
        if hasattr(learner,'generator'):learner.generator.manual_seed(seed)
        if hasattr(learner,'rng'):
            learner.rng=(np.random.RandomState(seed) if isinstance(learner.rng,np.random.RandomState)
                         else np.random.default_rng(seed))


def policy_selection(method):
    if method=='acac':return 'seeded categorical macro-action Actor policy'
    if method in ('ddfg','spectra','s2q','dmcg','trama'):
        return 'native greedy Q policy (S2Q uses frozen eval_candidate; no added softmax)'
    if method=='dof':return 'seeded generated traffic trajectories and categorical phase policy'
    return 'seeded categorical phase policy'


def collect(job):
    torch.set_num_threads(1)
    seed_all(job['policy_seed'])
    learner=make_learner(job['method'],job['spec'],job['learner_config'],'cpu')
    learner.load_state_dict(job['learner'])
    # Model/optimizer state is shared; policy sampling streams are worker-specific.
    # These streams never decide the following episode's traffic seed.
    if hasattr(learner,'rng'):
        learner.rng=(np.random.RandomState(job['policy_seed']) if isinstance(learner.rng,np.random.RandomState)
                     else np.random.default_rng(job['policy_seed']))
    if hasattr(learner,'generator'):learner.generator.manual_seed(job['policy_seed'])
    env=TrafficEnv(Path(job['case'])/'train',job['network'],job['worker'],job['method'],job['horizon'])
    started=time.monotonic();progress=Path(job['case'])/f"worker_{job['worker']}_progress.json"
    try:
        frame,traffic_rng=env.reset(traffic_rng=job['traffic_rng'],round_number=job['round'])
        episode=dict(frames=[frame],actions=[],rewards=[],terminated=[],dt=[],infos=[],events=[])
        memory=None;last_notice=-60
        while True:
            actions,memory,info=learner.act(frame,memory,job['epsilon'],False)
            next_frame,rewards,done,dt,events=env.step(actions)
            episode['actions'].append(actions);episode['rewards'].append(rewards)
            # Finite simulation horizon is truncation, not an absorbing terminal.
            episode['terminated'].append(False);episode['dt'].append(dt)
            episode['infos'].append(info);episode['events'].append(events);episode['frames'].append(next_frame)
            frame=next_frame
            if env.time-last_notice>=150 or done:
                write(progress,dict(round=job['round'],worker=job['worker'],sim_seconds=env.time,
                                    horizon=job['horizon'],seed=env.seed,elapsed=time.monotonic()-started))
                last_notice=env.time
            if done:break
        for key in ('actions','rewards','terminated','dt','events'):episode[key]=np.asarray(episode[key])
        summary=env.finish();summary.update(worker=job['worker'],round=job['round'],seconds=time.monotonic()-started,
                                          policy_seed=job['policy_seed'])
        infos=episode['infos']
        if infos and 'candidate' in infos[0]:
            summary['candidate_counts']=np.bincount([i['candidate'] for i in infos],minlength=3).tolist()
        if infos and 'predicted_classes' in infos[0]:
            labels=np.asarray([i['predicted_classes'] for i in infos]).ravel()
            summary['predicted_class_counts']=np.bincount(labels,minlength=4).tolist()
        if infos and 'graph_scopes' in infos[0]:
            arities=[len(scope) for info in infos for scope in info['graph_scopes']]
            summary['factor_arity_counts']=np.bincount(arities,minlength=4).tolist()
            summary['mean_active_factors']=len(arities)/len(infos)
        if infos and 'joint_q' in infos[0]:summary['joint_q_mean']=float(np.mean([i['joint_q'] for i in infos]))
        episode['summary']=summary
        if job.get('detail'):
            detail=Path(job['case'])/'diagnostics'/f"round_{job['round']:08d}_worker_{job['worker']}.npz"
            detail.parent.mkdir(parents=True,exist_ok=True)
            movement_ids=np.asarray([list(env.env.tls_dict[tls].traffic_movement_list)+
                [['','']]*(env.phase.shape[-1]-len(env.env.tls_dict[tls].traffic_movement_list))
                for tls in env.ids],dtype=str)
            np.savez_compressed(detail,obs=np.stack([f['obs'] for f in episode['frames']]),
                                context=np.stack([f['context'] for f in episode['frames']]),
                                phase=episode['frames'][0]['phase'],valid=episode['frames'][0]['valid'],
                                adj=episode['frames'][0]['adj'],actions=episode['actions'],
                                rewards=episode['rewards'],dt=episode['dt'],events=episode['events'],
                                traffic=np.asarray(env.step_rows),node_queue=np.asarray(env.ledger['node_queues']),
                                tls_ids=np.asarray(env.ids),movement_lane_ids=movement_ids,
                                observation_columns=np.asarray(['phase','stopped_in_div10','stopped_out_div10',
                                    'moving_in_div10','moving_out_div10','occupancy_in','occupancy_out','out_controlled']),
                                context_columns=np.asarray(['elapsed_green_div60','remaining_option_div60','time_div3600','decision_event']),
                                traffic_columns=np.asarray(['seconds','departed','completed','pending','teleports',
                                    'normalized_movement_queue_mean','empty_service_proxy','blocked_service_proxy']))
            def serializable(value):
                if isinstance(value,np.ndarray):return value.tolist()
                if isinstance(value,np.generic):return value.item()
                if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
                raise TypeError(type(value).__name__)
            with gzip.open(detail.with_suffix('.policy.json.gz'),'wt',encoding='utf-8') as f:
                json.dump(infos,f,default=serializable,allow_nan=False)
        return episode,traffic_rng,summary
    finally:env.close()


def evaluate_model(learner,method,spec,p,output,stage='validation'):
    """Same original metrics, seed order and ATT selection population."""
    import pandas as pd
    from evaluation_metrics import EvaluationReport,TRIP_COLUMNS
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    setting=p['config'][stage if stage=='validation' else 'evaluation']
    reset_evaluation_seed(learner,setting['policy_seed'])
    network=p['config']['training']['networks'][0]['name']
    env=TrafficEnv(output,network,0,method,setting['max_steps'],evaluate=True)
    report=EvaluationReport(env.run,network,15)
    all_traffic=[];all_trips=[];summaries=[]
    try:
        for index,seed in enumerate(setting['seeds']):
            print(f'[Validation progress] {stage} {index+1}/{len(setting["seeds"])} seed={seed}',flush=True)
            frame,_=env.reset(seed=seed,round_number=index);memory=None
            while True:
                actions,memory,info=learner.act(frame,memory,epsilon=0.,evaluate=True)
                frame,_,done,_,_=env.step(actions)
                if done:break
            summary=env.finish();summaries.append(summary)
            env.env.collect_trip_data()
            traffic=pd.DataFrame(env.env.traffic_data)
            trips=pd.DataFrame(env.env.trip_data,columns=TRIP_COLUMNS)
            report.add_episode(traffic,trips,index,seed)
            all_traffic.append(traffic);all_trips.append(trips)
        result=report.save()
        result.update(stage=stage,seeds=setting['seeds'],num_seeds=len(setting['seeds']),policy_seed=setting['policy_seed'],
                      max_steps=setting['max_steps'],traffic_diagnostics=summaries,
                      timing='asynchronous effective-green options' if method=='acac' else 'native15s',
                      policy_selection=policy_selection(method),
                      policy_rng_scope='seed once before the complete ordered traffic seed list',
                      policy_device=str(getattr(learner,'device','unknown')))
        write(env.run.data/'metrics.json',result)
        pd.concat(all_traffic,ignore_index=True).to_csv(env.run.data/f'{network}_traffic.csv',index=False)
        pd.concat(all_trips,ignore_index=True).to_csv(env.run.data/f'{network}_trip.csv',index=False)
        return result
    finally:env.close()

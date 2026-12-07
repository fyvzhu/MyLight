"""Existing owned worker/evaluation lifecycle, extended with learning diagnostics."""
import gzip
import json
import fcntl
from pathlib import Path
import numpy as np
from common import shared_module,append_jsonl,read

_base=shared_module('_llm_workers','worker.py')


def evaluate_model(learner,method,spec,p,output,stage='validation'):
    # The frozen shared evaluator owns the complete seed-list RNG stream and
    # persists actual categorical/generative policy metadata, not a greedy label.
    return _base.evaluate_model(learner,method,spec,p,output,stage)


def collect(job):
    case=Path(job['case'])
    with (case/'worker_io.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH)
        if job.get('generation') is not None and read(case/'worker_generation.json')['generation']!=job['generation']:
            raise RuntimeError('Stale Worker generation; refusing to write into a resumed experiment')
        return _collect_locked(job)


def _collect_locked(job):
    # Reuse collection but encode recurrent vectors as arrays, not enormous JSON.
    episode,rng,summary=_base.collect({**job,'detail':False})
    values={}
    for info in episode['infos']:
        for key,value in info.items():
            if np.isscalar(value) and not isinstance(value,(str,bytes,bool)) and np.isfinite(value):
                values.setdefault(key,[]).append(float(value))
    summary['policy_diagnostics']={k:float(np.mean(v)) for k,v in values.items()}
    if job.get('detail'):
        import torch
        out=Path(job['case'])/'diagnostics'/f"round_{job['round']:08d}_worker_{job['worker']}.npz"
        out.parent.mkdir(parents=True,exist_ok=True);f=episode['frames'][0]
        arrays=dict(obs=np.stack([x['obs'] for x in episode['frames']]),
            context=np.stack([x['context'] for x in episode['frames']]),
            int_attr=f['int_attr'],neighbor_owner=f['neighbor_owner'],neighbor_activation=f['neighbor_activation'],
            phase=f['phase'],valid=f['valid'],move_valid=f['move_valid'],adj=f['adj'],
            actions=episode['actions'],rewards=episode['rewards'],dt=episode['dt'],
            traffic_global=np.stack([x['traffic_global'] for x in episode['frames']]),
            traffic_columns=np.asarray(['departed','completed','pending','teleports','unfinished_vehicle_seconds','pending_vehicle_seconds']),
            observation_columns=np.asarray(['phase','stopped_in_div10','stopped_out_div10','moving_in_div10',
                'moving_out_div10','occupancy_in','occupancy_out','out_controlled']),
            tls_ids=np.asarray(job['spec'].get('tls_ids',[])),
            movement_lane_ids=np.asarray(job['spec'].get('movement_lane_ids',[]),dtype=str))
        # Keep complete collection-time hidden states, including absent t=0 masks.
        memory_keys=set().union(*(i.get('native_memory',{}).keys() for i in episode['infos']))
        for key in memory_keys:
            template=next(i['native_memory'][key] for i in episode['infos'] if key in i.get('native_memory',{}))
            template=template.cpu().numpy() if torch.is_tensor(template) else np.asarray(template)
            rows=[];present=[]
            for info in episode['infos']:
                value=info.get('native_memory',{}).get(key)
                present.append(value is not None)
                rows.append(np.zeros_like(template) if value is None else value.cpu().numpy() if torch.is_tensor(value) else np.asarray(value))
            arrays['rnn_'+key]=np.stack(rows);arrays['rnn_'+key+'_present']=np.asarray(present)
        np.savez_compressed(out,**arrays)
        def serializable(value):
            if isinstance(value,np.ndarray):return value.tolist()
            if isinstance(value,np.generic):return value.item()
            if torch.is_tensor(value):return value.detach().cpu().tolist()
            raise TypeError(type(value).__name__)
        with gzip.open(out.with_suffix('.policy.json.gz'),'wt',encoding='utf-8') as stream:
            json.dump([{k:v for k,v in info.items() if k!='native_memory'} for info in episode['infos']],
                      stream,default=serializable,allow_nan=False)
    episode['summary']=summary
    return episode,rng,summary

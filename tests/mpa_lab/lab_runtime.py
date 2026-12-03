"""Reuse the native training engine; install static metadata and passive diagnostics."""
import json
import os
from pathlib import Path
import numpy as np
import torch
import engine_runtime as engine
import lab_method
from movement import topology,compare_reference
from diagnostics import save_rollout

METHOD=engine.METHOD
Update=engine.Update
install_model=engine.install_model
ENV_LAYOUT=None


def install_env(cls):
    original=cls.__init__
    def init(self,*args,**kwargs):
        global ENV_LAYOUT
        original(self,*args,**kwargs)
        lab_method.METADATA=topology(self)
        phases,masks=self.get_phase_vec_mask_dict()
        ENV_LAYOUT=dict(tls_ids=list(self.tls_list),movement_dim=self.tls_obs_space[0],
            movement_pairs={t:[list(pair) for pair in self.tls_dict[t].traffic_movement_list] for t in self.tls_list},
            phase_movements={t:phases[t].tolist() for t in self.tls_list},phase_masks={t:masks[t].tolist() for t in self.tls_list},
            observation_columns=['current_signal','stopped_in_div10','stopped_out_div10','moving_in_div10',
                'moving_out_div10','occupancy_in','occupancy_out','out_lane_controlled'],
            physical_period_columns=list(__import__('lab_traffic').Traffic.PERIOD_COLUMNS),
            limitations='Lane-based movement proxies; no ground-truth turning demand or causal attention claim.')
    cls.__init__=init


def install_runner(remote):
    engine.install_runner(remote)
    base=remote.__ray_metadata__.modified_class.__ray_actor_class__;modified=remote.__ray_metadata__.modified_class
    original_episode=base.run_episode_single_threaded;original_job=base.job
    def episode(self):
        model=self.local_network;head=getattr(model.actor_network,'mpa',None)
        detail=self.id==0 and (self.curr_episode==1 or self.curr_episode%25==0)
        self.env.mpa_profile=detail
        records=[];handle=None
        if head is not None:
            head.record=detail
            def record(module,args,out):
                if detail:
                    if head.last_capture is None:raise RuntimeError('Missing policy diagnostics')
                    records.append(head.last_capture)
            handle=model.actor_network.register_forward_hook(record)
        try:
            result=original_episode(self)
            stem=f'update_{self.curr_episode:08d}_worker_{self.id}'
            if records:save_rollout(engine.CASE/'attention_traces',stem,records,head,self.lab_traffic,self.env,ENV_LAYOUT)
            if detail:
                data=self.lab_traffic.arrays();folder=engine.CASE/'physical_profiles';folder.mkdir(exist_ok=True)
                np.savez_compressed(folder/(stem+'.npz'),**{k:v for k,v in data.items() if k.startswith('physical_') or k in ('tls_ids','state','actions')})
            return result
        finally:
            if handle:handle.remove()
            self.env.mpa_profile=False
            if head is not None:head.record=False;head.diagnose=False;head.last_weights=None;head.last_capture=None
    def job(self,number):
        result,metrics,info=original_job(self,number)
        reference=os.environ.get('UNICORN_MPA_REFERENCE')
        if reference and self.id==0 and number==1:
            path=Path(reference)/'cases/unicorn/traces/update_00000001_worker_0.npz'
            with np.load(path) as ref:
                checked=compare_reference({f'buffer_{j}':self.return_buffers[j].cpu().numpy() for j in range(10)},ref)
            (engine.CASE/'initial_reference_check.json').write_text(json.dumps(dict(reference=str(path),**checked),indent=2)+'\n')
        return result,metrics,info
    for cls in (base,modified):cls.run_episode_single_threaded=episode;cls.job=job


def install_evaluator(cls):
    engine.install_evaluator(cls)
    original=cls.evaluate
    def evaluate(self,index,seed):
        head=getattr(self.local_network.actor_network,'mpa',None)
        if head is None:return original(self,index,seed)
        records=[];head.record=True
        def record(module,args,out):
            if head.last_capture is None:raise RuntimeError('Missing validation policy diagnostics')
            records.append(head.last_capture)
        handle=self.local_network.actor_network.register_forward_hook(record)
        try:
            result=original(self,index,seed)
            # Engine already exported the real trajectory; reconstruct the thin
            # container from those passive arrays without another simulation.
            from types import SimpleNamespace
            with np.load(self.run.root/'traffic'/f'seed_{seed}.npz') as a:
                actions=a['actions'].copy();periods=a['physical_period'].copy()
                queue_before=a['physical_queue_before'].copy();queue_after=a['physical_queue_after'].copy()
                stock_before=a['physical_stock_before'].copy();stock_after=a['physical_stock_after'].copy()
            physical=json.loads((self.run.root/'traffic'/f'seed_{seed}.json').read_text())
            from lab_traffic import Traffic
            tr=SimpleNamespace(actions=actions,periods=list(periods),queue_before=queue_before,queue_after=queue_after,
                stock_before=stock_before,stock_after=stock_after,PERIOD_COLUMNS=Traffic.PERIOD_COLUMNS,summary=lambda:physical)
            summary=save_rollout(self.run.root/'attention',f'seed_{seed}',records,head,tr,self.env,ENV_LAYOUT)
            summary['traffic_seed']=int(seed)
            (self.run.root/'attention'/f'seed_{seed}.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
            return result
        finally:handle.remove();head.record=False;head.diagnose=False;head.last_weights=None;head.last_capture=None
    cls.evaluate=evaluate


def __getattr__(name):return getattr(engine,name)

"""One full-state continuation branch. Native Runner, batching and six-epoch PPO."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from common import digest, read, sha, verify, write


def tensors_hash(tensors):
    h=hashlib.sha256()
    for key,v in sorted(tensors.items()):
        v=v.detach().cpu().contiguous();h.update(str((key,tuple(v.shape),str(v.dtype))).encode());h.update(v.numpy().tobytes())
    return h.hexdigest()


def recover(folder,identity,method):
    """Accept a fully written orphan, or fall back past an incomplete interrupted write.

    A mismatched committed checksum is corruption and is never silently ignored.
    """
    import torch
    for path in sorted(Path(folder).glob('checkpoint_????????.pkl'),reverse=True):
        marker=path.with_suffix('.json');checksum=sha(path)
        if marker.exists()and read(marker)['sha256']!=checksum:raise ValueError('Recovery checkpoint hash mismatch')
        try:value=torch.load(path,map_location='cpu',weights_only=False)
        except (EOFError,RuntimeError,ValueError,KeyError,__import__('pickle').UnpicklingError):
            if marker.exists():raise
            print('[Recovery] skipped uncommitted incomplete file',path.name,flush=True);continue
        state=value.get('training_state',{})
        if state.get('identity')!=identity or value.get('receiving',{}).get('method')!=method:
            raise ValueError('Checkpoint belongs to another study/arm')
        if not {'optimizers','rng','workers','selection'}<=state.keys():raise ValueError('Incomplete recovery state')
        if not marker.exists():
            write(marker,dict(sha256=checksum,branch_updates=value['receiving']['branch_updates']))
            print('[Recovery] adopted fully written checkpoint',path.name,flush=True)
        return value
    return None


def run(study,method,until,local=False):
    p=verify(study);case=study/'cases'/method;case.mkdir(parents=True,exist_ok=True)
    src=study/'source';sys.path.insert(0,str(src))
    import torch
    import ray
    import driver_unicorn as driver
    import parameters as P
    import training
    from model_io import atomic_save,capture_rng,restore_rng,weights_snapshot
    from run_paths import RunPaths
    from utils import set_env
    from receiving_adapter import initialize,combine,update
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    P.TRAIN_PARAMS.USE_GPU=p['device']=='cuda';P.TRAIN_PARAMS.NUM_GPU=int(P.TRAIN_PARAMS.USE_GPU)
    P.SAMPLING_RUNTIME_ENV.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if local and (not p['smoke']or p['device']!='cpu'):raise ValueError('Local transport is CPU correctness-only')
    if ray.is_initialized():raise RuntimeError('Must not attach to another Ray cluster')
    device=torch.device(p['device'])
    if device.type=='cuda'and not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable')
    os.nice(10)
    parent=torch.load(study/'inputs/parent.pkl',map_location='cpu',weights_only=False)
    if parent['completed_updates']!=2500 or len(parent['training_state']['workers'])!=6:
        raise ValueError('Expected the original full 2500-update DisPPO checkpoint with six Worker states')
    for key,value in parent['training_state']['contract']['network'].items():
        if getattr(P.NETWORK_PARAMS,key,None)!=value:
            raise ValueError('Native PPO setting differs from parent: '+key)
    root=case/'train';root.mkdir(exist_ok=True)
    runpath=RunPaths(root,'train','Unicorn')
    for folder in (runpath.model,runpath.tensorboard,runpath.simulation):folder.mkdir(exist_ok=True)
    saved=recover(runpath.model/'checkpoints',digest(p),method)
    start=saved['receiving']['branch_updates']if saved else 0
    if start>until:raise ValueError('Requested stage is older than current checkpoint')
    env=set_env(None,runpath)
    model=driver.Unicorn(env.tls_obs_space,env.tls_all_agent_space,env.tls_int_attr_space,
                         P.NETWORK_PARAMS.A_LR_Q,P.NETWORK_PARAMS.C_LR_Q).to(device)
    if saved:
        model.load_state_dict(saved['model_state_dict'])
        for opt,state in zip((model.actor_optimizer,model.critic_optimizer),saved['training_state']['optimizers']):opt.load_state_dict(state)
        selection=saved['training_state']['selection']
    else:
        initialize(model,parent)
        selection=dict(best_score=None,best_update=None,best_weights=None,history=[])
    worker_state=saved['training_state']['workers']if saved else parent['training_state']['workers'][:P.TRAIN_PARAMS.NUM_META_AGENTS]
    root_rng=copy.deepcopy(saved['training_state']['rng']if saved else parent['training_state']['rng'])
    if device.type=='cpu':root_rng['cuda']=[]
    initial=dict(common_weights=tensors_hash({k:v for k,v in model.state_dict().items()if not k.startswith('critic_network.receiving.')}),
                 full_weights=tensors_hash(model.state_dict()),parent_sha256=p['parent_sha256'])
    write(case/'initialization.json',initial if not saved else read(case/'initialization.json'))
    workers=[];runtime=None
    class Local:
        def __init__(self,i):
            cls=driver.Runner.__ray_metadata__.modified_class.__ray_actor_class__
            outer=capture_rng()
            try:self.obj=cls(i,runpath);self.state=capture_rng()
            finally:restore_rng(outer)
        def call(self,name,*args):
            outer=capture_rng();restore_rng(self.state)
            try:
                value=getattr(self.obj,name)(*args);self.state=capture_rng();return value
            finally:restore_rng(outer)
    def call_all(name,arguments):
        if local:return [w.call(name,*a)for w,a in zip(workers,arguments)]
        return ray.get([getattr(w,name).remote(*a)for w,a in zip(workers,arguments)])
    def snapshot(n):
        payload=weights_snapshot(model,env,'Unicorn',2500+n)
        payload['receiving']=dict(version=p['version'],method=method,branch_updates=n,parent_sha256=p['parent_sha256'])
        return payload
    def export(payload,n):
        stage=case/'stages'/str(n);stage.mkdir(parents=True,exist_ok=True)
        weights={k:v for k,v in payload.items()if k!='training_state'}
        atomic_save(weights,stage/'final.pkl')
        if selection['best_weights']is not None:atomic_save(selection['best_weights'],stage/'best_att.pkl')
        write(stage/'complete.json',dict(identity=digest(p),branch_updates=n,absolute_updates=2500+n,
            best_update=selection['best_update'],best_score=selection['best_score'],smoke=p['smoke'],
            endpoint_hashes={f.name:sha(f)for f in stage.glob('*.pkl')}))
    def boundary(n,stage=False):
        payload=snapshot(n)
        payload['training_state']=dict(identity=digest(p),optimizers=[model.actor_optimizer.state_dict(),model.critic_optimizer.state_dict()],
            rng=capture_rng(),workers=call_all('sampling_state',[()for _ in workers]),selection=selection)
        path=runpath.model/'checkpoints'/f'checkpoint_{n:08d}.pkl'
        atomic_save(payload,path)
        # Read back before rotating any previous recovery point.
        test=torch.load(path,map_location='cpu',weights_only=False)
        if test['receiving']['branch_updates']!=n:raise ValueError('Checkpoint readback failed')
        write(path.with_suffix('.json'),dict(sha256=sha(path),branch_updates=n))
        for old in sorted(path.parent.glob('checkpoint_????????.pkl'))[:-2]:old.unlink();old.with_suffix('.json').unlink(missing_ok=True)
        write(root/'resume.json',dict(checkpoint=str(path.relative_to(root)),sha256=sha(path),branch_updates=n))
        write(case/'selection.json',{k:v for k,v in selection.items()if k!='best_weights'})
        if stage:export(payload,n)
        print(f'[Checkpoint] {method} branch={n} absolute={2500+n}',flush=True)
    log=case/'mechanism.jsonl'
    if log.exists():
        rows=[]
        for line in log.read_text().splitlines():
            try:
                r=json.loads(line)
                if r['branch_updates']<=start:rows.append(r)
            except json.JSONDecodeError:pass
        log.write_text(''.join(json.dumps(r)+'\n'for r in rows))
    try:
        if local:workers=[Local(i)for i in range(P.TRAIN_PARAMS.NUM_META_AGENTS)]
        else:
            runtime=tempfile.mkdtemp(prefix='receiving-ray-',dir='/tmp')
            ray.init(address='local',num_cpus=P.TRAIN_PARAMS.NUM_META_AGENTS,num_gpus=int(device.type=='cuda'),
                include_dashboard=False,object_store_memory=512*1024**2,_temp_dir=runtime,
                runtime_env={'env_vars':{'UNICORN_SETTINGS_JSON':json.dumps(p['config']),
                    'UNICORN_RECEIVING_ARM':method,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}})
            workers=[driver.Runner.remote(i,runpath)for i in range(P.TRAIN_PARAMS.NUM_META_AGENTS)]
        call_all('restore_sampling_state',[(s,)for s in worker_state]);restore_rng(root_rng)
        if not saved:boundary(0)
        if start==until:
            marker=case/'stages'/str(until)/'complete.json'
            if marker.exists():
                m=read(marker)
                if m['identity']!=digest(p)or any(sha(marker.parent/name)!=value for name,value in m['endpoint_hashes'].items()):
                    raise ValueError('Completed endpoint changed')
            else:export(saved,start)
            print('[Cached stage]',method,until,flush=True);return
        for n in range(start+1,until+1):
            began=time.monotonic();atomic_save(snapshot(n-1),runpath.model/'sampling_weights.pth')
            jobs=call_all('job',[(2500+n,)for _ in workers])
            buffers,metrics=combine(driver.get_global_train_buffer,jobs)
            if n==1:
                identity=dict(common_buffers=tensors_hash({str(i):x for i,x in enumerate(buffers[:8])}),
                    advantages=tensors_hash({'a':buffers[8]}),targets=tensors_hash({'y':buffers[9]}),
                    old_quantiles=tensors_hash({'q':buffers[10]}),features=tensors_hash({'f':buffers[-1]}))
                ref=study/'pairing.json'
                if method=='r0':
                    if ref.exists()and read(ref)!=identity:raise RuntimeError('R0 initial rollout changed')
                    write(ref,identity)
                elif not ref.exists()or read(ref)!=identity:raise RuntimeError('Initial actions/advantages/targets/features not paired; refusing update')
                write(case/'paired_rollout.json',identity)
                import numpy as np
                tmp=case/'first_features.npz.tmp'
                with tmp.open('wb')as f:np.savez_compressed(f,features=buffers[-1].cpu().numpy())
                os.replace(tmp,case/'first_features.npz')
                if method!='r0'and read(study/'cases/r0/initialization.json')!=initial:
                    raise RuntimeError('Full original model weights differ between branches')
            before=tensors_hash({k:v for k,v in model.critic_network.receiving.state_dict().items()})
            out=update(driver.calculate_gradients_ma_ppo,model,device,buffers)
            head=model.critic_network.receiving
            if not all(torch.isfinite(x).all()for x in model.parameters()):raise RuntimeError('Nonfinite parameters')
            row=dict(branch_updates=n,absolute_updates=2500+n,seconds=time.monotonic()-began,
                sampling_reward=float(metrics[0]),policy_loss=float(out[0]),value_loss=float(out[1]),
                feature_abs_max=float(buffers[-1].abs().max()),head_weight_norm=float(head.net[-1].weight.detach().norm()),
                head_changed=before!=tensors_hash(head.state_dict()),worker_count=len(workers),epochs=P.NETWORK_PARAMS.K_EPOCH)
            with log.open('a')as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print(f'[PPO] {method} branch={n}/{until} value={row["value_loss"]:.4f} head={row["head_weight_norm"]:.5f}',flush=True)
            if n%p['config']['validation']['interval']==0 or n==until:
                candidate=snapshot(n);atomic_save(candidate,runpath.model/'sampling_weights.pth')
                report=training.run_validation(runpath,f'branch_{n:08d}','Unicorn',runpath.model/'sampling_weights.pth')
                score,reason=training.validation_score(report,p['config']['validation']['seeds'],['grid_network_5_5'])
                if score is not None and(selection['best_score']is None or score<selection['best_score']):
                    selection.update(best_score=score,best_update=n,best_weights=candidate)
                selection['history'].append(dict(branch_updates=n,score=score,reason=reason,report=report))
            if n%p['config']['checkpoints']['interval']==0 or n==until:boundary(n,stage=n==until)
            del buffers,jobs
    finally:
        if not local:
            for worker in workers:ray.kill(worker)
            if ray.is_initialized():ray.shutdown()
        if local and(torch.cuda.is_initialized()or ray.is_initialized()):raise RuntimeError('CPU check started CUDA/Ray')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--study',type=Path,required=True)
    a.add_argument('--method',choices=['r0','r1','r2'],required=True);a.add_argument('--until',type=int,required=True)
    a.add_argument('--local-check',action='store_true');args=a.parse_args()
    case=args.study/'cases'/args.method;case.mkdir(parents=True,exist_ok=True)
    with (case/'operation.lock').open('w')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(args.study,args.method,args.until,args.local_check)

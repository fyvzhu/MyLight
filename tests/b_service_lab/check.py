"""Owned CPU short integration and exact native checkpoint restart checks."""
import argparse,copy,json,os,shutil,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
from common import HERE,ROOT,REFERENCE,prepare,read,write,shared,environment
from run import execute

def equal(a,b):
    import numpy as np,torch
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b

def selection_semantics(value):
    # Artifact hashes include study-specific lab manifests; numeric selection
    # and evaluation outcomes must nevertheless match after exact replay.
    if isinstance(value,dict):return {k:selection_semantics(v) for k,v in value.items() if k!='checkpoint_sha256'}
    if isinstance(value,list):return [selection_semantics(v) for v in value]
    return value

def launch(study,until,local=True):
    execute(SimpleNamespace(study=study,methods=['b_service'],parallel=1,until=until,budget=4,seed=0,device='cpu',smoke=True,local_check=local))

def payload(study,n=2):
    import torch
    return torch.load(study/f'cases/b_service/stages/{n}/full.pkl',map_location='cpu',weights_only=False)

def inference(study,output):
    case=study/'cases/b_service';p=read(study/'protocol.json');env=environment(study,case,p)
    cfg=json.loads(env['UNICORN_SETTINGS_JSON']);cfg['validation']['max_steps']=600;env['UNICORN_SETTINGS_JSON']=json.dumps(cfg)
    cmd=[sys.executable,'-B','-u',str(case/'source/validation_runner.py'),'--output',str(output),
         '--algorithm','Unicorn','--checkpoint',str(case/'stages/2/final.pkl')]
    with output.with_suffix('.log').open('w') as log:
        done=subprocess.run(cmd,env=env,cwd=case/'source',stdout=log,stderr=subprocess.STDOUT,timeout=180)
    if done.returncode:raise RuntimeError(output.with_suffix('.log').read_text()[-5000:])
    data=read(output/'data/metrics.json');episodes=data['episodes']
    assert all(x['completed_vehicles']>0 and x['ATT']>0 for x in episodes)
    return dict(completed=[x['completed_vehicles'] for x in episodes],valid_ATT=True)

def fullshape(study,output):
    case=study/'cases/b_service';env=environment(study,case,read(study/'protocol.json'))
    cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--shape-child',str(study),'--output',str(output)]
    with output.with_suffix('.log').open('w') as log:
        done=subprocess.run(cmd,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=180)
    if done.returncode:raise RuntimeError(output.with_suffix('.log').read_text()[-5000:])
    return read(output)

def shape_child(study,output):
    import numpy as np,torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    case=study/'cases/b_service';sys.path.insert(0,str(case/'source'))
    import driver_unicorn as driver,lab_runtime as runtime
    driver.TRAIN_PARAMS.NUM_META_AGENTS=6;driver.NETWORK_PARAMS.K_EPOCH=1
    frame=np.load(case/'traces/update_00000001_worker_0.npz');t=239
    def repeat(a):
        a=torch.as_tensor(a).repeat(6,*([1]*(a.ndim-1)))
        return a.unsqueeze(0).expand(t,*a.shape).contiguous()
    buffers=[repeat(frame[f'buffer_{i}'][0]) for i in range(10)]
    extra=dict(actor_context=repeat(frame['actor_context'][0]),old_policy=repeat(frame['policies'][0]),
        groups=torch.zeros(t,150,dtype=torch.long),teacher_labels=torch.full((t,150),-1,dtype=torch.long),teacher_margins=torch.zeros(t,150))
    model=driver.Unicorn([12,8],25,55,1e-4,1e-4);runtime.METHOD.prepare(model,extra)
    losses=runtime.modified_ppo(driver.calculate_gradients_ma_ppo)(model,torch.device('cpu'),buffers)
    assert all(np.isfinite(float(v)) for v in losses)
    stats=runtime.METHOD.path_stats(model)
    assert stats['gradient_norm']>0
    write(output,dict(six_workers=True,seconds=3600,time_steps=t,nodes=150,finite_losses=True,
        service_path_gradient_nonzero=True,scope='Repeated real smoke frame; one in-memory PPO epoch, no saved formal update'))

def check(output,ray=True):
    output=Path(output).resolve()
    if not output.is_relative_to(HERE/'results') or output.exists():raise ValueError('Use a fresh owned output')
    output.mkdir(parents=True);started=time.monotonic();before=shared.inventory(ROOT)
    old={str(f):shared.sha(f) for f in [REFERENCE/'protocol.json',REFERENCE/'cases/b/source/features.py',REFERENCE/'cases/b/source/methods.py']}
    split=output/'split';continuous=output/'continuous'
    launch(split,1);launch(split,2)
    continuous.mkdir()
    for n in ('native','framework'):shutil.copytree(split/n,continuous/n)
    shutil.copy2(split/'protocol.json',continuous/'protocol.json')
    launch(continuous,2)
    a,b=payload(split),payload(continuous)
    for key in ('model_state_dict',):assert equal(a[key],b[key]),key
    for key in ('optimizers','rng','workers','summary_window','lab'):
        assert equal(a['training_state'][key],b['training_state'][key]),key
    assert equal(selection_semantics(a['training_state']['selection']),selection_semantics(b['training_state']['selection']))
    rows=[json.loads(x) for x in (split/'cases/b_service/training.jsonl').read_text().splitlines()]
    assert [x['completed_updates'] for x in rows]==[1,2]
    assert rows[-1]['mechanism']['context_path']['gradient_norm']>0
    # Same request performs no additional PPO update.
    launch(split,2);assert equal(a['model_state_dict'],payload(split)['model_state_dict'])
    ray_exact=False
    if ray:
        r=output/'ray';launch(r,2,False);other=payload(r)
        for key in ('model_state_dict',):assert equal(a[key],other[key]),'private Ray '+key
        ray_exact=True
    good_inference=inference(split,output/'inference600')
    shape=fullshape(split,output/'shape.json')
    assert shared.inventory(ROOT)==before,'Production files changed'
    assert all(shared.sha(Path(f))==v for f,v in old.items()),'Old B changed'
    write(output/'checks.json',dict(status='passed',real_SUMO=True,split_resume_exact=True,optimizers_root_worker_rng_exact=True,
        private_ray_exact=ray_exact,cache_no_update=True,production_unchanged=True,original_b_unchanged=True,
        inference600=good_inference,formal_shape=shape,wall_seconds=time.monotonic()-started,
        limits='Two short 150s updates, CPU; correctness only, no traffic efficacy claim'))
    print('[Checks passed]',output/'checks.json',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shape-child',type=Path);p.add_argument('--no-ray',action='store_true');a=p.parse_args()
    if a.shape_child:shape_child(a.shape_child,a.output)
    else:check(a.output,not a.no_ray)

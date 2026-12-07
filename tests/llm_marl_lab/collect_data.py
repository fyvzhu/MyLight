"""Collect one reusable rule-controller corpus; no neural training or LLM calls."""
import argparse
import copy
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from common import (HERE,ROOT,SHARED,DEFAULT_BASELINE,DEFAULT_DATASET,read,write,
    sha,digest,verify_files,child_environment,seed_all,save_torch,engine_lease)


def behavior_action(frame,controller,step):
    import numpy as np
    valid=frame['valid']
    if controller=='fixedtime':
        return np.asarray([np.flatnonzero(row)[(step//4)%int(row.sum())] for row in valid])
    # Same pressure definition as native incoming/outgoing queue channels.
    pressure=frame['obs'][...,1]-frame['obs'][...,2]
    scores=np.einsum('nam,nm->na',frame['phase'],pressure*frame['move_valid'])
    return np.where(valid,scores,-np.inf).argmax(-1)


def child(output):
    with engine_lease(output):
        return _collect_locked(output)


def _collect_locked(output):
    import numpy as np
    import torch
    from traffic_env import TrafficEnv
    torch.set_num_threads(1);p=read(output/'collection.json');seed_all(p['seed'])
    schedule=p['schedule'];records=[];episodes=[];teacher=None
    for index,item in enumerate(schedule):
        path=output/'episodes'/f'{index:05d}.pt';start=time.monotonic()
        marker=path.with_suffix('.json')
        if path.exists() and marker.exists():
            if read(marker)['sha256']!=sha(path):raise ValueError('Dataset episode changed: '+str(path))
            ep=torch.load(path,map_location='cpu',weights_only=False)
            if ep['seed']!=item['seed'] or ep['controller']!=item['controller']:raise ValueError('Dataset schedule mismatch')
            print(f'[Data resume] {index+1}/{len(schedule)} seed={item["seed"]}',flush=True)
        else:
            env=TrafficEnv(output/'simulation',p['network'],0,item['controller'],p['horizon'])
            try:
                frame,_=env.reset(seed=item['seed']);frames=[frame];actions=[];rewards=[];dt=[]
                step=0;memory=None
                if item['controller']=='unicorn':
                    # Read existing trained weights only. Never trains the baseline.
                    from model_io import evaluation_model,load_weights
                    if teacher is None:
                        teacher=evaluation_model(env.env,'Unicorn',output/'teacher.pkl')
                        load_weights(output/'teacher.pkl',teacher,env.env,'Unicorn','cpu');teacher.eval()
                    seed_all(item['seed']+700003)
                while True:
                    if item['controller']=='unicorn':
                        with torch.no_grad():
                            probs,memory,*_=teacher(torch.as_tensor(frame['obs']),torch.as_tensor(frame['phase']),
                                torch.as_tensor(frame['int_attr']),torch.as_tensor(~frame['valid']),memory)
                            action=torch.distributions.Categorical(probs).sample().reshape(-1).numpy()
                    else:action=behavior_action(frame,item['controller'],step)
                    frame,reward,done,seconds,_=env.step(action)
                    actions.append(action);rewards.append(reward);dt.append(seconds);frames.append(frame);step+=1
                    if step%40==0 or done:
                        print(f'[Data progress] {index+1}/{len(schedule)} {item["controller"]} seed={item["seed"]} {env.time}/{p["horizon"]}s',flush=True)
                    if done:break
                summary=env.finish()
                ep=dict(frames=frames,actions=np.asarray(actions),rewards=np.asarray(rewards),
                    dt=np.asarray(dt),terminated=np.zeros(step,bool),infos=[{} for _ in actions],
                    summary=summary,seed=item['seed'],controller=item['controller'],split=item['split'])
                save_torch(path,ep);write(marker,dict(sha256=sha(path)))
            finally:env.close()
        records.append(dict(seed=item['seed'],controller=item['controller'],split=item['split'],summary=ep['summary']))
        episodes.append(ep)
        print(f'[Data complete] {index+1}/{len(schedule)} {time.monotonic()-start:.1f}s',flush=True)
    for split in ('train','holdout'):save_torch(output/(split+'.pt'),[e for e in episodes if e['split']==split])
    manifest=dict(version=1,smoke=p['smoke'],network=p['network'],horizon=p['horizon'],
        seed=p['seed'],train_seeds=[r['seed'] for r in records if r['split']=='train'],
        holdout_seeds=[r['seed'] for r in records if r['split']=='holdout'],
        sumo_seconds=len(records)*p['horizon'],native_hashes=p['native_hashes'],
        source=p['controllers'],teacher=p.get('teacher'),
        files={name:sha(output/name) for name in ('train.pt','holdout.pt')},episodes=records)
    write(output/'manifest.json',manifest)
    print('[Dataset ready] '+str(output/'manifest.json'),flush=True)


def execute(args):
    output=args.output.resolve()
    if not output.is_relative_to(HERE/'results'):raise ValueError('Dataset output must stay in tests/llm_marl_lab/results')
    if args.episodes<4 or args.episodes%4:raise ValueError('--episodes must be a multiple of four, at least four')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'collection.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('This dataset is already being collected')
        baseline=args.baseline_study.resolve();base=read(baseline/'protocol.json')
        if base.get('smoke'):raise ValueError('Use formal baseline provenance')
        forbidden=set(base['config']['validation']['seeds'])|set(base['config']['evaluation']['seeds'])
        seeds=[39000+args.seed*1000+i for i in range(args.episodes)]
        if max(seeds)>=100000 or forbidden.intersection(seeds):raise ValueError('Dataset seed plan overlaps validation/test or SUMO seed bounds')
        cfg=copy.deepcopy(base['config']);cfg['ppo_variant']='unicorn';cfg['advanced_vae']=False;cfg['aes']=False
        cfg['output_ild']=False
        teacher=None
        if args.unicorn_checkpoint:
            source=args.unicorn_checkpoint.resolve()
            import torch
            saved=torch.load(source,map_location='cpu',weights_only=False)
            if saved.get('ppo',{}).get('variant','unicorn')!='unicorn':raise ValueError('Offline teacher must be the registered scalar Unicorn')
            teacher=dict(path=str(source),sha256=sha(source),completed_updates=saved.get('completed_updates'),
                note='Previously trained teacher; its pretraining is additional provenance, not free new-algorithm compute.')
        controllers=['fixedtime','maxpressure']+(['unicorn'] if teacher else [])
        protocol=dict(seed=args.seed,smoke=args.smoke,episodes=args.episodes,network='grid_network_5_5',
            horizon=600 if args.smoke else 3600,native_hashes=base['native_hashes'],config=cfg,
            controllers=controllers,teacher=teacher,
            schedule=[dict(seed=seed,controller=controllers[i%len(controllers)],
                split='holdout' if i>=3*args.episodes//4 else 'train') for i,seed in enumerate(seeds)])
        if (output/'collection.json').exists():
            frozen=read(output/'collection.json')
            if any(frozen[k]!=v for k,v in protocol.items()):raise ValueError('Dataset protocol changed; use same command or new output')
            verify_files(output/'native',frozen['native_hashes']);verify_files(output/'framework',frozen['framework_hashes'])
            if (output/'manifest.json').exists():
                from common import dataset_fingerprint
                dataset_fingerprint(output);print('[Dataset already complete] '+str(output),flush=True);return
        else:
            verify_files(baseline/'native',base['native_hashes'])
            shutil.copytree(baseline/'native',output/'native');framework=output/'framework';framework.mkdir()
            for file in HERE.glob('*.py'):
                if not file.name.startswith('test_'):shutil.copy2(file,framework/file.name)
            for name in ('common.py','traffic_env.py','worker.py','analyze.py'):
                shutil.copy2(SHARED/name,framework/('_shared_'+name))
            protocol['framework_hashes']={f.name:sha(f) for f in framework.glob('*.py')}
            if teacher:shutil.copy2(args.unicorn_checkpoint,output/'teacher.pkl')
            write(output/'collection.json',protocol)
        if teacher and sha(output/'teacher.pkl')!=teacher['sha256']:raise ValueError('Frozen offline teacher changed')
        env=child_environment(output,output,dict(device='cpu',config=cfg));env['CUDA_VISIBLE_DEVICES']=''
        command=[sys.executable,'-B','-u',str(output/'framework/collect_data.py'),'--child','--output',str(output)]
        with (output/'console.log').open('a',buffering=1) as log:
            process=subprocess.Popen(command,cwd=output/'framework',env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            try:
                for line in process.stdout:log.write(line);print(line.rstrip(),flush=True)
                code=process.wait()
                if code:raise RuntimeError('Dataset collection failed; see '+str(output/'console.log'))
            finally:
                if process.poll() is None:process.terminate();process.wait()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_DATASET)
    parser.add_argument('--baseline-study',type=Path,default=DEFAULT_BASELINE)
    parser.add_argument('--episodes',type=int,default=120);parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--unicorn-checkpoint',type=Path,help='Optional existing baseline weights; copied read-only, never retrained')
    parser.add_argument('--smoke',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    try:child(args.output) if args.child else execute(args)
    except KeyboardInterrupt:print('[Data interrupted] Repeat same command to reuse committed episodes.',flush=True);raise SystemExit(130)
    except ValueError as error:parser.error(str(error))

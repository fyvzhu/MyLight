"""Six matched 2500-update arms, four parallel slots, full rotating recovery."""
import argparse
import asyncio
import copy
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'driver_unicorn.py').exists() and (p/'.venv/bin/python').exists())
SUITE=ROOT/'tests/disppo_suite'
sys.path.insert(0,str(SUITE))
from suite_common import inventory,read,write,sha,stream_process
from adapter import METHODS,CANDIDATES

REFERENCE=SUITE/'results/grid5x5_400'
OUTPUT=SUITE/'results/final2500_grid5x5_v1'
VERSION='disppo_four_candidates_2500_v1'


def replace(text,old,new):
    if text.count(old)!=1:raise ValueError('Review frozen trainer hook: '+old[:70])
    return text.replace(old,new)


def scripts():return {p.name:sha(p) for p in HERE.glob('*.py')}


def child_env(study,config=None,experiment=None,cpu=False):
    env={**os.environ,'PYTHONPATH':str(Path(study)/'source'),'PYTHONDONTWRITEBYTECODE':'1',
         'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','OMP_WAIT_POLICY':'PASSIVE',
         'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0'),'RAY_DEDUP_LOGS':'0'}
    env.pop('RAY_ADDRESS',None)
    env.pop('UNICORN_SETTINGS_JSON',None);env.pop('UNICORN_EXPERIMENT_CASE',None)
    if config is not None:env['UNICORN_SETTINGS_JSON']=json.dumps(config)
    if experiment is not None:env['UNICORN_EXPERIMENT_CASE']=json.dumps(experiment)
    if cpu:env['CUDA_VISIBLE_DEVICES']=''
    return env


def prepare(study,device='cuda',smoke=False):
    study=Path(study).resolve()
    if not study.is_relative_to(ROOT/'tests') or study==REFERENCE or study.is_relative_to(REFERENCE):
        raise ValueError('Use a NEW output under tests/')
    if (study/'protocol.json').exists():raise FileExistsError('Already prepared')
    parent=read(REFERENCE/'protocol.json')
    if inventory(REFERENCE/'source')!=parent['source_hashes']:raise ValueError('Reference source changed')
    study.mkdir(parents=True,exist_ok=True)
    marker=study/'preparing.json'
    if (study/'source').exists():
        if not marker.exists() or list((study/'cases').glob('*/train/models/checkpoints/*.pkl')):
            raise ValueError('Unrecognized partial output')
        for folder in ('source','test_code','cases','risk_runtime','calibration'):
            shutil.rmtree(study/folder,ignore_errors=True)
    write(marker,{'version':VERSION})
    source=study/'source';shutil.copytree(REFERENCE/'source',source,ignore=shutil.ignore_patterns('__pycache__'))
    (study/'test_code').mkdir()
    for path in HERE.glob('*.py'):shutil.copy2(path,study/'test_code'/path.name)
    shutil.copy2(HERE/'adapter.py',source/'long_adapter.py')
    shutil.copy2(SUITE/'cost_aux/adapter.py',source/'long_trace.py')
    shutil.copy2(SUITE/'cost_aux/analyze.py',source/'long_gates.py')
    (study/'risk_runtime').mkdir()
    for name in ('worker.py','common.py','randomness.py','diagnostics.py','risk_math.py'):
        shutil.copy2(SUITE/'risk'/name,study/'risk_runtime'/name)
    # Reuse the checked conditional-return evaluator; remove only obsolete two-head diagnostics.
    probe=(SUITE/'cost_aux/probe.py').read_text()
    start=probe.index('            # Passive forward hooks only:')
    end=probe.index('            if not all(torch.equal',start)
    probe=probe[:start]+'            value, arrays = worker.collect(evaluator, job)\n'+probe[end:]
    probe=replace(probe,"choices=['baseline','disppo','disppo_cost_aux']",'choices='+repr(list(METHODS)))
    probe=replace(probe,"for method in ('baseline','disppo','disppo_cost_aux'):",'for method in '+repr(METHODS)+':')
    (source/'long_probe.py').write_text(probe)
    model=source/'models/Unicorn.py'
    model.write_text(replace(model.read_text(),'        self.actor_lr = actor_lr\n',
        '        from long_adapter import attach\n        attach(self)\n        self.actor_lr = actor_lr\n'))
    adapt=source/'adapt.py'
    adapt.write_text(replace(adapt.read_text(),'    from target_variant import install_runner as target_install\n',
                            '    from long_adapter import install_runner as target_install\n'))
    native=source/'_native_entry.py';text=native.read_text()
    text=replace(text,'    driver.calculate_gradients_ma_ppo = hybrid_update(driver.calculate_gradients_ma_ppo, experiment, hybrid_log)\n',
        "    from long_adapter import update_function\n    driver.calculate_gradients_ma_ppo = update_function(driver.calculate_gradients_ma_ppo, experiment, case/'mechanism.jsonl')\n")
    text=replace(text,'    original_combine = driver.get_global_train_buffer\n',
        '    from long_adapter import combine as long_combine\n    driver.get_global_train_buffer = long_combine(driver.get_global_train_buffer)\n    original_combine = driver.get_global_train_buffer\n')
    anchor="        print(f'[PPO] update={updates_seen[0]+1} Actor+Critic"
    text=replace(text,anchor,"        if os.environ.get('DISPPO_PAIRING_ONLY') == '1':\n            write(case/'preflight.json', {'optimizer_updates': 0, 'captured_update': updates_seen[0]})\n            print('[Pairing preflight] first rollout verified; ZERO PPO updates',flush=True)\n            raise Pause()\n"+anchor)
    native.write_text(text)
    (source/'experiment_entry.py').write_text('''import fcntl, json, os, sys
from pathlib import Path
from adapt import install_value_scale, install_checkpoint_rotation, recover
install_value_scale(json.loads(os.environ['UNICORN_EXPERIMENT_CASE']))
install_checkpoint_rotation()
case=Path(sys.argv[sys.argv.index('--case')+1]);mode=sys.argv[sys.argv.index('--mode')+1]
with (case/'operation_worker.lock').open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if mode=='train':
        completed=recover(case)
        from long_trace import trim_log
        trim_log(case/'mechanism.jsonl',completed)
        import torch, parameters
        parameters.SAMPLING_RUNTIME_ENV.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        if os.environ.get('UNICORN_EXPERIMENT_DEVICE')=='cuda':
            torch.set_num_threads(1)
            torch.cuda.set_per_process_memory_fraction(float(os.environ.get('DISPPO_GPU_FRACTION','0.20')))
    from _native_entry import main
    main()
''')
    seconds,cap,interval=(600,2,1) if smoke else (3600,2500,50)
    if smoke:
        path=source/'parameters.py';path.write_text(replace(path.read_text(),'MAX_SUMO_STEP       = 3600','MAX_SUMO_STEP       = 600'))
    calibration_seeds=[62011] if smoke else [62011,62012,62013]
    screen=[55001] if smoke else list(range(55001,55006))
    reserved=sorted(set(parent['additional_traffic_seeds_excluded_from_training']+calibration_seeds+screen+list(range(45001,45006))+[32361]))
    path=source/'env/matsc.py';text=path.read_text();anchor='reserved = set(VALIDATION_PARAMS.SEEDS) | set(EVALUATION_PARAMS.SEEDS)'
    if text.count(anchor)!=2:raise ValueError('Review training seed exclusion')
    path.write_text(text.replace(anchor,anchor+' | '+repr(set(reserved))))
    config=copy.deepcopy(parent['base_config'])
    config.update(max_episodes=cap,output_ild=False,aes=False,advanced_vae=False,clipping='fixed_clipping',ppo_variant='unicorn')
    config['training']['networks'][0]['workers']=1 if smoke else 6
    config['validation'].update(interval=interval,max_steps=seconds,seeds=[22001] if smoke else list(range(22001,22006)))
    config['evaluation']['max_steps']=seconds
    config['checkpoints']={'interval':interval,'keep':1};config['early_stopping']['enabled']=False
    calibration=study/'calibration';calibration.mkdir()
    job={'source':str(source),'output':str(calibration),'seconds':seconds,'seeds':calibration_seeds}
    write(calibration/'job.json',job)
    stream_process([sys.executable,'-B','-u',str(study/'test_code/calibrate.py'),'--job',str(calibration/'job.json')],
                   cwd=source,env=child_env(study,config,cpu=True),log=calibration/'console.log')
    budget=read(calibration/'budget.json')['budget_per_junction']
    cases={}
    for method in METHODS:
        cfg=copy.deepcopy(config);cfg['ppo_variant']='unicorn' if method=='baseline' else 'disppo'
        exp={'version':VERSION,'method':method,'eta':0.,'value_multiplier':1.,'cost_horizons':[2,4] if smoke else [40,80],
             'congestion_percentile':.8,'congestion_weight':3.,'mean_gradient_ratio':.1,
             'scale_decay':.99,'scale_floor':.25,'scale_ceiling':20.,'cost_budget_per_junction':budget,
             'cost_gae_lambda':.95,'cost_value_coefficient':.5,'dual_learning_rate':.05,'dual_max':10.}
        case=study/'cases'/f'{method}_seed_0';write(case/'config.json',cfg);write(case/'experiment.json',exp)
        cases[method]={name:sha(case/name) for name in ('config.json','experiment.json')}
    p={'version':VERSION,'updates':cap,'seconds':seconds,'checkpoint_interval':interval,'keep_recovery_points':1,
       'device':device,'smoke':smoke,'methods':list(METHODS),'candidates':list(CANDIDATES),'training_seeds':[0],
       'base_config':config,'cases':cases,'source_hashes':inventory(source),'scripts':scripts(),
       'risk_helper_hashes':{x.name:sha(x) for x in (study/'risk_runtime').glob('*.py')},
       'budget_sha256':sha(calibration/'budget.json'),'production_before':inventory(ROOT),
       'parent_protocol_sha256':sha(REFERENCE/'protocol.json'),'primary_endpoint':'best_att',
       'screen_seeds':screen,'screen_policy_seeds':[21] if smoke else [21,121,221],
       'known_failure_seeds':[1400],'known_failure_policy_seeds':[21],
       'additional_traffic_seeds_excluded_from_training':reserved,'final_test_seeds_used':False,
       'selection_rule':'unchanged trex_inspired_validation_att_v1',
       'plan':'Zero-update baseline pairing preflight; FOUR candidates concurrently; two controls automatically queued. 2500 updates EACH. No performance early stopping.'}
    write(study/'protocol.json',p);marker.unlink()
    return p


def verify(study):
    p=read(Path(study)/'protocol.json');study=Path(study)
    if p['version']!=VERSION or p['scripts']!=scripts() or inventory(study/'source')!=p['source_hashes']:
        raise ValueError('Frozen implementation changed; use a new output, never mix on resume')
    if sha(study/'calibration/budget.json')!=p['budget_sha256']:raise ValueError('Frozen cost budget changed')
    for method,files in p['cases'].items():
        for name,value in files.items():
            if sha(study/'cases'/f'{method}_seed_0'/name)!=value:raise ValueError('Frozen arm config changed')
    for name,value in p['scripts'].items():
        if sha(study/'test_code'/name)!=value:raise ValueError('Archived test script changed')
    for name,value in p['risk_helper_hashes'].items():
        if sha(study/'risk_runtime'/name)!=value:raise ValueError('Frozen diagnostic helper changed')
    return p


def invoke(study,case,mode,until=None,endpoint=None,preflight=False):
    """Descendants stay in the arm's owned process group; independent Ray is native."""
    p=read(Path(study)/'protocol.json');case=Path(case)
    env=child_env(study,read(case/'config.json'),read(case/'experiment.json'),cpu=p['device']=='cpu' or mode!='train')
    env['UNICORN_EXPERIMENT_DEVICE']=p['device']
    if preflight:env['DISPPO_PAIRING_ONLY']='1'
    else:env.pop('DISPPO_PAIRING_ONLY',None)
    command=[sys.executable,'-B','-u',str(Path(study)/'source/experiment_entry.py'),'--case',str(case),'--mode',mode,
             '--reference',str(Path(study)/'reference'),'--split','validation']
    if until is not None:command+=['--stop-after',str(until)] if mode=='train' else ['--stage',str(until)]
    if endpoint:command+=['--endpoint',endpoint]
    # An optional check-only transport wrapper never affects the actual long command.
    if mode=='train' and os.environ.get('DISPPO_LOCAL_CHECK')=='1':
        command=[sys.executable,'-B','-u',str(Path(study)/'test_code/check.py'),'--local-worker','--study',str(study),
                 '--case',str(case),'--until',str(until)]+(['--pairing-only'] if preflight else [])
    import selectors,time
    proc=subprocess.Popen(command,cwd=Path(study)/'source',env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    label=mode+('_'+endpoint if endpoint else '')
    with (case/(label+'.log')).open('a') as log:
        selector=selectors.DefaultSelector();selector.register(proc.stdout,selectors.EVENT_READ)
        pending=b'';last=time.monotonic()
        try:
            while selector.get_map():
                for key,_ in selector.select(timeout=1):
                    chunk=os.read(key.fd,16384)
                    if not chunk:selector.unregister(key.fileobj);continue
                    pending+=chunk
                    while b'\n' in pending:
                        raw,pending=pending.split(b'\n',1);line=raw.decode(errors='replace')
                        log.write(line+'\n');log.flush();print(line,flush=True)
                    last=time.monotonic()
                if time.monotonic()-last>=30:
                    print(f'[Heartbeat] {case.name} {label} active',flush=True);last=time.monotonic()
            if pending:log.write(pending.decode(errors='replace')+'\n')
            code=proc.wait()
        finally:
            selector.close()
            if proc.poll() is None:
                # Let native training finally close ONLY its own Ray actors/cluster.
                import signal
                proc.send_signal(signal.SIGINT)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
    if code:raise RuntimeError(f'{case.name} {mode} failed ({code}); see {case/label}.log')


def arm(study,method,until):
    study=Path(study);p=verify(study);case=study/'cases'/f'{method}_seed_0'
    with (case/'arm.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        stage=case/'stages'/str(until)
        if not (stage/'selection.json').exists():invoke(study,case,'train',until)
        selected=read(stage/'selection.json')
        if selected['completed_updates']!=until:raise ValueError('Training has not reached the requested budget')
        for endpoint,record in selected['endpoints'].items():
            path=stage/'endpoints'/f'{endpoint}.pkl'
            if not path.exists():invoke(study,case,'train',until)
            if sha(path)!=record['sha256']:raise ValueError('Endpoint hash mismatch')
            report=stage/'evaluation/validation'/endpoint/'data/metrics.json'
            if not report.exists() or read(report).get('comparison',{}).get('checkpoint_sha256')!=record['sha256']:
                invoke(study,case,'evaluate',until,endpoint)
            for csv in report.parent.glob('*.csv'):csv.unlink()
            canonical=case/'endpoints'/f'{endpoint}.pkl'
            if canonical.exists() and sha(canonical)==sha(path) and path.stat().st_ino!=canonical.stat().st_ino:
                temp=path.with_suffix('.link');os.link(canonical,temp);os.replace(temp,path)
        if not (stage/'endpoints/best_att.pkl').exists():raise ValueError('No valid ATT model; cannot rank')
        env=child_env(study,cpu=True)
        # Same group as the arm wrapper: controlled interrupts affect this experiment only.
        command=[sys.executable,'-B','-u',str(study/'source/long_probe.py'),'--study',str(study),
                 '--until',str(until),'--method',method]
        folder=study/'stages'/str(until);folder.mkdir(parents=True,exist_ok=True)
        subprocess.run(command,cwd=study,env=env,check=True)
        write(case/f'completed_{until}.json',{'status':'passed','completed_updates':until,'method':method})
    print(f'[Arm complete] {method} {until}/{p["updates"]}',flush=True)


def execute(study,p,until,parallel=4):
    study=Path(study)
    if until<1 or until>p['updates'] or until%p['checkpoint_interval']:
        raise ValueError('Use a recovery boundary within the FROZEN budget')
    base=study/'cases/baseline_seed_0'
    reference=study/'reference/data/metrics.json'
    if not reference.exists():invoke(study,base,'reference')
    lock=study/'reference.lock.json'
    if lock.exists() and sha(reference)!=read(lock)['sha256']:raise ValueError('MaxPressure reference changed')
    write(lock,{'sha256':sha(reference)})
    if not all((base/name).exists() for name in ('initialization.json','first_rollout.json')):
        print('[Preflight] matched initialization and first rollout; no PPO updates',flush=True)
        invoke(study,base,'train',until,preflight=True)
    jobs=[]
    # EXACTLY four new candidates can occupy the first four slots; controls follow automatically.
    for method in (*CANDIDATES,'baseline','disppo'):
        jobs.append({'name':method,'command':[sys.executable,'-B','-u',str(study/'test_code/run.py'),
                     '--output',str(study),'--arm',method,'--until',str(until)],
                     'cwd':str(study),'env':child_env(study)})
    from scheduler import pool
    asyncio.run(pool(jobs,parallel,study/'stages'/str(until)/'parallel'))
    from analyze import analyze
    analyze(study,until)
    verify(study)
    current=inventory(ROOT);changed=[k for k in sorted(set(current)|set(p['production_before'])) if current.get(k)!=p['production_before'].get(k)]
    write(study/'isolation.json',{'production_code_unchanged':all(k=='config.yaml' for k in changed),
        'root_config_changed_externally':'config.yaml' in changed,'changed_files':changed,
        'frozen_config_used':True,'unrelated_processes_managed':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--until',type=int,default=None)
    parser.add_argument('--parallel',type=int,default=4)
    parser.add_argument('--device',choices=['cpu','cuda'],default=None)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--arm',choices=METHODS,help=argparse.SUPPRESS)
    args=parser.parse_args();study=args.output.resolve()
    if not study.is_relative_to(ROOT/'tests') or not 1<=args.parallel<=4:
        parser.error('Output under tests/ and parallel between 1 and 4 required')
    if args.arm:return arm(study,args.arm,args.until or read(study/'protocol.json')['updates'])
    study.mkdir(parents=True,exist_ok=True)
    with (study/'coordinator.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:parser.error('This output already has a running coordinator')
        if (study/'protocol.json').exists():
            p=verify(study)
            if args.device is not None and args.device!=p['device']:parser.error('Device is frozen on resume')
            print('[Resume] source/config/budget verified',flush=True)
        else:
            if args.resume:parser.error('No study to resume')
            p=prepare(study,args.device or 'cuda')
        until=args.until or p['updates']
        print(f'Study: {study}\nBudget: {p["updates"]} updates EACH, six arms; parallel={args.parallel}; recovery={p["checkpoint_interval"]}, keep=1',flush=True)
        if not args.prepare_only:execute(study,p,until,args.parallel)


if __name__=='__main__':main()

"""Manual sequential replay/collection. No Ray cluster, no optimizer, isolated outputs."""
import argparse
import copy
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys

from common import FORMAL, HERE, ROOT, RISK, TRAFFIC_SEEDS, VERSION, code_hashes, digest, low_priority, output_path, read, sha, write


def prepare(output, options):
    import yaml
    output=output_path(output)
    parent=read(RISK/'protocol.json')
    models={};configs={}
    for method in options['methods']:
        cfg=yaml.safe_load((FORMAL[method]/'config.yaml').read_text())
        if sha(Path(cfg['checkpoint']['path']))!=cfg['checkpoint']['sha256']:
            raise ValueError('Original formal checkpoint changed')
        if parent['inputs'][method]['sha256']!=cfg['checkpoint']['sha256']:
            raise ValueError('Archived runtime/model provenance mismatch')
        models[method]=dict(checkpoint=cfg['checkpoint'],evaluation=cfg['evaluation'],
                            formal_metrics_sha256=sha(FORMAL[method]/'data/metrics.json'))
        train_name='Unicorn_20261126_170219_933188'if method=='baseline'else'Unicorn_20261127_144326_423813'
        config=yaml.safe_load((ROOT/'train_outputs/Unicorn'/train_name/'config.yaml').read_text())['settings']
        config=copy.deepcopy(config);config['output_ild']=False
        config['evaluation'].update(checkpoint=str(output/'inputs'/f'{method}.pkl'),seeds=options['seeds'],
                                    policy_seed=21,max_steps=options['seconds'])
        configs[method]=config
    for rel,expected in parent['runtime_hashes'].items():
        if sha(RISK/'source'/rel)!=expected:raise ValueError('Frozen runtime mismatch: '+rel)
    expected=dict(version=VERSION,options=options,models=models,scripts=code_hashes(),
        source_hashes=parent['runtime_hashes'],configurations=configs,reference_protocol_sha256=sha(RISK/'protocol.json'),
        rng_protocol='Seed before model construction ONCE per model; preserve ordered episode stream. '
            'At the ranking cutoff, save policy RNG; the additional future continuation must not shift next episode RNG.',
        optimizer_updates=0,limits=['CPU and CUDA stochastic streams differ; CPU sequence is a new diagnostic protocol.',
            'Only require-original-match CUDA runs can attribute original trajectory failures.',
            'Blocked green and lane entry queues are physical proxies, not a causal spillback theorem.'])
    marker=output/'protocol.json'
    if marker.exists():
        if read(marker)!=expected:raise ValueError('Frozen collection options/code changed; use a NEW --output')
        for rel,value in expected['source_hashes'].items():
            if sha(output/'source'/rel)!=value:raise ValueError('Collection source changed')
        for name,value in expected['scripts'].items():
            if sha(output/'test_code'/name)!=value:raise ValueError('Frozen collection scripts changed')
        for method,item in models.items():
            if sha(output/'inputs'/f'{method}.pkl')!=item['checkpoint']['sha256']:
                raise ValueError('Frozen checkpoint changed')
            if read(output/'inputs'/f'{method}_config.json')!=configs[method]:raise ValueError('Frozen configuration changed')
            if sha(output/'inputs'/f'{method}_formal_metrics.json')!=item['formal_metrics_sha256']:
                raise ValueError('Frozen formal metrics changed')
        return expected
    if output.exists()and any(p.name!='operation.lock'for p in output.iterdir()):
        raise ValueError('Unrecognized partial output; choose a new output directory')
    for rel in expected['source_hashes']:
        dest=output/'source'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(RISK/'source'/rel,dest)
    for p in HERE.glob('*.py'):
        dest=output/'test_code'/p.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(p,dest)
    for method,item in models.items():
        dest=output/'inputs'/f'{method}.pkl';dest.parent.mkdir(exist_ok=True)
        shutil.copy2(item['checkpoint']['path'],dest)
        if sha(dest)!=item['checkpoint']['sha256']:raise ValueError('Checkpoint changed during copy')
        write(output/'inputs'/f'{method}_config.json',configs[method])
        shutil.copy2(FORMAL[method]/'data/metrics.json',output/'inputs'/f'{method}_formal_metrics.json')
    write(marker,expected)
    return expected


def execute(output,options):
    low_priority();output=output_path(output);output.mkdir(parents=True,exist_ok=True)
    with (output/'operation.lock').open('w')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=prepare(output,options)
        for method in options['methods']:
            config=read(output/'inputs'/f'{method}_config.json')
            env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                 'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','OMP_WAIT_POLICY':'PASSIVE',
                 'PYTHONPATH':str(output/'source'),'UNICORN_SETTINGS_JSON':__import__('json').dumps(config),
                 'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0')}
            for key in ('RAY_ADDRESS','UNICORN_EXPERIMENT_CASE'):env.pop(key,None)
            if options['device']=='cpu':env['CUDA_VISIBLE_DEVICES']=''
            command=[sys.executable,'-B','-u',str(output/'test_code/capture.py'),
                     '--study',str(output),'--method',method]
            # The existing launcher touches only its own new subprocess group on exceptional exit.
            sys.path.insert(0,str(ROOT/'tests/disppo_suite'))
            from suite_common import stream_process
            stream_process(command,cwd=output/'source',env=env,log=output/f'{method}.log')
        from replay_report import execute as report
        report(output)
    return protocol


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'results/replay_cpu')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--require-original-match',action='store_true')
    p.add_argument('--smoke',action='store_true',help='CPU 120s/2 seeds, correctness only')
    p.add_argument('--methods',nargs='+',choices=['baseline','disppo'],default=['baseline','disppo'])
    p.add_argument('--passive-check',action='store_true',help='Smoke-only paired replay with probes disabled')
    a=p.parse_args()
    if a.require_original_match and (a.device!='cuda'or a.smoke):
        p.error('Exact original replay requires --device cuda and a full-size run')
    if a.passive_check and not a.smoke:p.error('passive-check is only for correctness smoke')
    opt=dict(device=a.device,require_original_match=a.require_original_match,smoke=a.smoke,
             methods=a.methods,seeds=[1000,1600]if a.smoke else TRAFFIC_SEEDS,
             seconds=120 if a.smoke else 3600,continuation=60 if a.smoke else 1200,
             passive_check=a.passive_check)
    execute(a.output,opt)

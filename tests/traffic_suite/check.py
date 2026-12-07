"""Bounded real CPU/SUMO training, native equivalence and exact restart checks."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import os
import shutil
import time
from common import HERE,ROOT,shared,read,write
from run import execute
from check_native import equal,execute as check_native


METHODS=['unicorn','a','b','c','d','e','f','f_uniform']


def launch(study,methods,until,local=True,parallel=2):
    execute(SimpleNamespace(study=study,methods=methods,until=until,budget=4,seed=0,
        device='cpu',parallel=parallel,smoke=True,local_check=local))


def checkpoint(study,method):
    import torch
    return torch.load(study/'cases'/method/'stages/2/full.pkl',map_location='cpu',weights_only=False)


def check(output,ray_check=False):
    output=Path(output).resolve()
    if not output.is_relative_to(HERE/'results'):raise ValueError('Use output inside this suite/results')
    if output.exists():raise ValueError('Use a new --output; correctness checks never overwrite studies')
    started=time.monotonic();before=shared.inventory(ROOT)
    a,b=output/'resumed',output/'continuous'
    for group in (METHODS[:4],METHODS[4:]):launch(a,group,1)
    check_native(a,output/'native_equivalence')
    for group in (METHODS[:4],METHODS[4:]):launch(a,group,2)
    b.mkdir(parents=True,exist_ok=True)
    for name in ('native','framework'):
        if not (b/name).exists():shutil.copytree(a/name,b/name)
    if not (b/'protocol.json').exists():shutil.copy2(a/'protocol.json',b/'protocol.json')
    for group in (METHODS[:4],METHODS[4:]):launch(b,group,2)
    for method in METHODS:
        x,y=checkpoint(a,method),checkpoint(b,method)
        if not equal(x['model_state_dict'],y['model_state_dict']):raise AssertionError(method+' model restart differs')
        for key in ('optimizers','rng','workers','summary_window','lab'):
            if not equal(x['training_state'][key],y['training_state'][key]):raise AssertionError(method+' '+key+' restart differs')
        case=a/'cases'/method
        import json
        rows=[json.loads(line) for line in (case/'training.jsonl').read_text().splitlines()]
        if [r['completed_updates'] for r in rows]!=[1,2]:raise AssertionError(method+' logs duplicate or missing')
        progress=read(case/'progress.json')
        if progress['committed_updates']!=2 or progress['computed_updates']!=2:raise AssertionError(method+' progress stale')
    # Completing an export can be interrupted after the authoritative atomic commit.
    # Remove only our generated export, then rerun; no additional PPO update is allowed.
    stage=a/'cases/f/stages/2';shutil.rmtree(stage)
    write(a/'cases/f/progress.json',dict(computed_updates=3,committed_updates=2,until=3))
    launch(a,['f'],2)
    if not (stage/'complete.json').exists():raise AssertionError('Interrupted export was not rebuilt')
    if read(a/'cases/f/progress.json')['computed_updates']!=2:raise AssertionError('Cached recovery retained stale progress')
    if ray_check:
        ray=output/'ray'
        launch(ray,['a','e','f'],2,False,2)
        for method in ('a','e','f'):
            x,y=checkpoint(a,method),checkpoint(ray,method)
            for key in ('model_state_dict',):
                if not equal(x[key],y[key]):raise AssertionError(method+' local/Ray model differs')
    if shared.inventory(ROOT)!=before:raise AssertionError('Production source changed during checks')
    evidence=dict(status='passed',methods=METHODS,real_SUMO=True,native_PPO_equivalence=True,
        exact_split_1_plus_1_vs_continuous_2=True,complete_optimizer_RNG_Worker_curriculum_restore=True,
        cached_export_recovery=True,production_unchanged=True,ray_checked=ray_check,
        limits='150-second, two-Worker CPU correctness checks; no traffic efficacy claim or formal 300-update training.',
        wall_seconds=time.monotonic()-started)
    write(output/'checks.json',evidence);print(output/'checks.json',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/checks_v1')
    parser.add_argument('--ray',action='store_true')
    args=parser.parse_args();check(args.output,args.ray)

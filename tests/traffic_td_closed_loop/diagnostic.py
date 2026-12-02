"""Preserve rejected strict calibration; freeze a nonzero diagnostic protocol."""
import argparse
import copy
import datetime
import json
import os
from pathlib import Path
from common import HERE,ROOT,old


def prepare(source,output):
    if output.exists() or not output.resolve().is_relative_to(HERE/'results'):raise ValueError('Use a new result directory')
    output.mkdir(parents=True);(output/'heads').mkdir()
    plan=json.loads((source/'plan.json').read_text());cal=json.loads((source/'calibration.json').read_text())
    plan=copy.deepcopy(plan)
    plan.update(created_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        strict_calibration_source=str(source.resolve()),diagnostic_nonzero=True,
        calibration='Minimum expected regional cost in training-only nested cross-fit, without forcing the teleport guard to pass. Strict failures retained.',
        interpretation='Exploratory intervention test; nonzero candidates failed strict training teleport guard and are NOT prevalidated safe improvements.')
    plan['full_episode_screening']=dict(att_mean_must_decrease=True,minimum_att_winning_seeds=3,
        completed_relative_tolerance=.005,pending_seconds_relative_tolerance=.005,
        outstanding_seconds_relative_tolerance=.005,teleports_must_not_increase=True,
        geometry_is_attribution_control=True,small_development_screen_not_statistical_significance=True)
    plan['dependencies_sha256']={str(p.relative_to(ROOT)):old.sha(p) for p in HERE.glob('*.py')}
    for name,method in cal['methods'].items():
        selected=min(method['candidates'],key=lambda c:(c['expected']['regional_queue_vehicle_seconds'],c['strength']))
        method['strict_strength']=method['strength'];method['strength']=selected['strength']
        method['strict_training_guard_pass']=selected['guard_pass']
        os.link(source/'heads'/f'{name}.npz',output/'heads'/f'{name}.npz')
        print('[Diagnostic strength]',name,method['strength'],'strict_guard',selected['guard_pass'],flush=True)
    old.write(output/'plan.json',plan);old.write(output/'calibration.json',cal)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE/'results/closed_v1')
    p.add_argument('--output',type=Path,default=HERE/'results/closed_diagnostic_v1')
    args=p.parse_args();prepare(args.source.resolve(),args.output.resolve())

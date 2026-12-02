"""Audit completed frozen-model evaluation without rerunning simulation."""
import argparse
import json
from pathlib import Path
import numpy as np
from common import HERE,ROOT,SOURCE,old


def verify(study):
    plan=json.loads((study/'plan.json').read_text());cal=json.loads((study/'calibration.json').read_text())
    for rel,h in plan['dependencies_sha256'].items():assert old.sha(ROOT/rel)==h,rel
    for name,m in cal['methods'].items():
        assert old.sha(study/'heads'/f'{name}.npz')==m['head_sha256']
        assert m['strict_strength']==0 and not m['strict_training_guard_pass']
        for outer in m['nested_crossfit']:
            for inner in outer['inner']['splits']:
                assert not set(outer['validation_seeds'])&(set(inner['training_seeds'])|set(inner['validation_seeds']))
    original=json.loads((SOURCE/'protocol.json').read_text())
    assert not set(plan['traffic_seeds'])&set(original['final_holdout_seeds'])
    assert not set(plan['traffic_seeds'])&set(cal['training_seeds'])
    assert not set(plan['traffic_seeds'])&set(cal['excluded_confirmation_seeds'])
    for rel,h in original['source_hashes'].items():assert old.sha(SOURCE/'source'/rel)==h,rel
    rows=[];requested={}
    for method in plan['methods']:
        for seed in plan['traffic_seeds']:
            folder=study/'episodes'/method/f'traffic_{seed}';r=json.loads((folder/'result.json').read_text())
            assert r['frozen_weights_unchanged'] and not r['cuda_initialized'] and r['ppo_updates']==0
            assert r['metrics']['simulation_seconds']==3600
            assert r['traffic']['completed']==r['metrics']['completed_vehicles']
            assert r['intervention']['tv_max']<=.200002
            if method in cal['methods']:
                assert r['intervention']['active_decisions']==236 and r['intervention']['tv_mean']>0
                assert r['strength']==cal['methods'][method]['strength']
            with np.load(folder/'trajectory.npz') as z:
                assert z['actions'].shape==(240,25) and z['seconds'].shape==(3600,56)
            demand=r['traffic']['departed']+r['traffic']['pending']
            if seed in requested:assert requested[seed]==demand
            requested[seed]=demand;rows.append(r)
    strict=Path(plan['strict_calibration_source'])
    zero=json.loads((strict/'episodes/zero_check/traffic_65001/result.json').read_text())
    assert zero['original_3600s_zero_residual_exact']
    result=dict(status='passed',completed_episodes=len(rows),all_simulation_seconds=3600,
        native_baseline_zero_residual_3600s_exact=True,all_active_residuals_within_probability_bound=True,
        original_native_source_and_weights_unchanged=True,no_cuda=True,ppo_updates=0,
        training_calibration_excludes_new_evaluation_seeds=True,equal_requested_demand_per_seed=True,
        strict_calibration_rejection_preserved=True,verification_code_sha256=old.sha(Path(__file__)))
    old.write(study/'verification.json',result);print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=HERE/'results/closed_diagnostic_v1')
    args=p.parse_args();verify(args.study.resolve())

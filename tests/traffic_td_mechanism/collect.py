"""Reuse the checked frozen branch collector with a new, declared seed split."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SOURCE=ROOT/'tests/isr_traffic_diagnostics/results/pilot_grid5x5_v1'
OLD=ROOT/'tests/traffic_phase_branches'
TRAIN=list(range(65001,65009));CHECK=list(range(65009,65013))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(output,smoke=False):
    output=output.resolve()
    if not output.is_relative_to(HERE/'results'):raise ValueError('Output must remain under this framework/results')
    if output.exists():raise ValueError('Use a fresh output directory')
    os.nice(10)
    output.mkdir(parents=True)
    original=json.loads((SOURCE/'protocol.json').read_text())
    final=original['final_holdout_seeds']
    assert not set(TRAIN+CHECK)&set(final)
    hashes={str(p.relative_to(ROOT)):digest(p) for p in [HERE/'collect.py',HERE/'traffic_measurements.py',
        OLD/'run.py',OLD/'measurements.py',OLD/'branch_analysis.py',SOURCE/'protocol.json']}
    plan=dict(training_traffic_seeds=TRAIN,confirmation_traffic_seeds=CHECK,
        original_final_holdout_untouched=final,primary_horizon=15,secondary_horizon=30,
        times=[900,1800,2700],focal_categories=['normal','high_queue','receiving_pressure_proxy'],
        samples_per_seed=9,ppo_updates=0,policy_seed=21,cpu_threads=1,smoke=smoke,
        dependencies_sha256=hashes,
        movement_columns=['incoming_stopped','outgoing_stopped','incoming_moving_eta15_proxy',
                          'outgoing_free_fraction','outgoing_free_vehicles','outgoing_entry_tail',
                          'outgoing_moving_eta15_proxy','downstream_current_green'],
        input_groups=['phase_geometry','raw','isr','free_nats_isr','movement_history','movement_receiving'],
        primary_prediction='regional queue cost residual on calibrated negative pressure',
        semantic_predictions=['focal_queue_end','focal_discharge'],
        secondary_selector='min predicted terminal focal queue; evaluate actual regional costs and guards',
        selection='Internal grouped cross-validation on training seeds only; confirmation seeds never select hyperparameters.',
        guards=['pending_vehicle_seconds','all_unfinished_vehicle_seconds','network_completed','teleports',
                'global_queue_vehicle_seconds','focal_discharge'],
        limits=['Single frozen baseline training seed; local first-action interventions, not a new policy.',
                'Confirmation uses new development traffic seeds, not the reserved final paper test set.',
                'Receiving tail and arrival features are physical proxies, not confirmed spillback/turn counts.'])
    (output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    # A small read-only facade points at the original frozen source and checkpoints.
    # Only the new declaration of development seeds is local to this study.
    facade=output/'source_view';facade.mkdir()
    (facade/'source').symlink_to(SOURCE/'source',target_is_directory=True)
    (facade/'cases').symlink_to(SOURCE/'cases',target_is_directory=True)
    original['representation_seeds']=[];original['development_seeds']=TRAIN+CHECK
    (facade/'protocol.json').write_text(json.dumps(original,indent=2)+'\n')
    import traffic_measurements
    sys.modules['measurements']=traffic_measurements
    sys.path.append(str(OLD))
    spec=importlib.util.spec_from_file_location('reused_phase_collector',OLD/'run.py')
    collector=importlib.util.module_from_spec(spec);spec.loader.exec_module(collector)
    collector.HERE=HERE
    args=SimpleNamespace(study=facade,output=output/'collected',
        seeds=TRAIN[:1] if smoke else TRAIN+CHECK,times=[900] if smoke else plan['times'],
        horizons=[15,30],tls_per_state=1 if smoke else 3)
    collector.execute(args)
    assert all(digest(ROOT/rel)==value for rel,value in hashes.items())
    for seed in args.seeds:
        folder=output/'collected'/f'traffic_{seed}'
        for t in args.times:
            import numpy as np
            with np.load(folder/f'movement_{t}.npz') as data:
                assert (data['past_times']<data['current_time']).all()
                assert data['current'].shape==(25,12,8)
    (output/'collection_checks.json').write_text(json.dumps(dict(status='passed',
        source_dependencies_unchanged=True,causal_movement_history=True,ppo_updates=0,
        actual_traffic_seeds=args.seeds,smoke=smoke),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=HERE/'results/mechanism_v1')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args();collect(args.output,args.smoke)

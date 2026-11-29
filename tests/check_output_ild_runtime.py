"""Real SUMO on/off equivalence, short training and validation/evaluation checks.

All models and detector logs are disposable. User output directories and Ray
sessions are never cleaned or stopped by this test.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import yaml

from support import ROOT, copy_source, map_hashes
from test_aes_integration import equal
import check_att_selection_runtime as smoke

OUT = ROOT/'tests/output_ild_checks'
SAMPLE = r'''
import hashlib,json
from pathlib import Path
import numpy as np,torch
from evaluation import seed_policy
from model_io import weights_snapshot,atomic_save
from parameters import OUTPUT_PARAMS,SUMO_PARAMS
from run_paths import RunPaths
from runner_unicorn import Runner
SUMO_PARAMS.MAX_SUMO_STEP=3600
seed_policy(1307)
run=RunPaths.create('train','Unicorn')
Base=Runner.__ray_metadata__.modified_class.__ray_actor_class__
runner=Base(0,run)
atomic_save(weights_snapshot(runner.local_network,runner.env,'Unicorn',0),run.model/'sampling_weights.pth')
runner.env.random_seed=False;runner.env.seed=73999
observations=[];detectors=[]
reset=runner.env.reset;step=runner.env.step
def reset_capture():
    obs=reset();observations.append(np.array(list(obs.values())))
    detectors.extend(runner.env.simulator.lanearea.getIDList());return obs
def step_capture(*a,**kw):
    result=step(*a,**kw);observations.append(np.array(list(result[0].values())));return result
runner.env.reset=reset_capture;runner.env.step=step_capture
seed_policy(1701)
job=runner.job(1)
def fp(value):
    if isinstance(value,torch.Tensor):value=value.detach().cpu().numpy()
    array=np.asarray(value);h=hashlib.sha256()
    h.update(str(array.dtype).encode());h.update(str(array.shape).encode());h.update(array.tobytes());return h.hexdigest()
signature={'buffers':[fp(v) for v in runner.return_buffers],
    'observations':fp(np.stack(observations)),
    'actions':fp(torch.stack(runner.experience_buffers[1])),
    'rewards':fp(np.asarray(runner.experience_buffers[2])),
    'torch_rng':fp(torch.get_rng_state()),'metrics':list(map(float,job[1])),
    'detector_ids':sorted(detectors),'steps':runner.episode_step}
path=runner.env.simulation_path/'ild.out'
result={'signature':signature,'output_ild':OUTPUT_PARAMS.OUTPUT_ILD,
        'ild_bytes':path.stat().st_size if path.exists() else 0,
        'ild_exists':path.exists()}
Path('sample_result.json').write_text(json.dumps(result,indent=2))
assert runner.episode_step==240 and len(detectors)==150
assert path.exists()==OUTPUT_PARAMS.OUTPUT_ILD
'''


def configure(source, enabled, backend='libsumo', workers=6, rounds=2):
    smoke.configure(source, workers=workers, rounds=rounds)
    config = yaml.safe_load((source/'config.yaml').read_text())
    config['output_ild'] = enabled;config['sumo']['backend'] = backend
    (source/'config.yaml').write_text(yaml.safe_dump(config))


def inspect_run(run, enabled, workers=6):
    reports = []
    for section, expected in [('simulation', workers), ('validation', 2)]:
        files = list((run/section).rglob('ild.out'))
        assert len(files) == (expected if enabled else 0), (section, files)
        assert all(p.stat().st_size > 1000 for p in files)
    for p in sorted((run/'validation').glob('update_*/data/metrics.json')):
        report = json.loads(p.read_text())
        assert all(row['completed_vehicles'] > 0 for row in report['episodes'])
        reports.append(report)
    assert yaml.safe_load((run/'config.yaml').read_text())['output_ild'] is enabled
    assert (run/'convergence/learning_data.json').is_file()
    return reports


def main():
    started = time.monotonic();OUT.mkdir(exist_ok=True);smoke.OUT = OUT
    checks = {}
    with tempfile.TemporaryDirectory(prefix='unicorn-ild-check-') as folder:
        folder = Path(folder)
        source = copy_source(folder/'source');before = map_hashes(source)
        (source/'sample_probe.py').write_text(SAMPLE)
        # One complete fixed-weight 3600s rollout per switch/backend combination.
        for backend in ['libsumo', 'traci']:
            collected = []
            for enabled in [True, False]:
                config = yaml.safe_load((source/'config.yaml').read_text())
                config.update(output_ild=enabled, advanced_vae=False, aes=False,
                              ppo_variant='unicorn', clipping='fixed_clipping')
                config['sumo']['backend'] = backend
                (source/'config.yaml').write_text(yaml.safe_dump(config))
                smoke.invoke(source, ['sample_probe.py'], f'sample_{backend}_{enabled}')
                collected.append(json.loads((source/'sample_result.json').read_text()))
            assert collected[0]['signature'] == collected[1]['signature']
            assert collected[0]['ild_bytes'] > 100*1024**2 and collected[1]['ild_bytes'] == 0
            checks[f'{backend}_full_rollout_all_buffers_observations_actions_rewards_rng_exact'] = True
            checks[f'{backend}_ild_enabled_bytes'] = collected[0]['ild_bytes']
        # Both switch settings through the real six-Worker trainer, isolated Ray
        # head, independent validation subprocess and frozen-model evaluator.
        checkpoints = [];validations = [];evaluations = []
        for enabled in [True, False]:
            target = copy_source(folder/str(enabled));configure(target, enabled)
            smoke.invoke(target, ['probe_att.py'], f'train_{enabled}')
            run = smoke.latest(target)
            validations.append(inspect_run(run, enabled))
            checkpoints.append(smoke.checkpoint(run, 2))
            config = yaml.safe_load((target/'config.yaml').read_text())
            config['evaluation']['checkpoint'] = str(run/'models/best_model.pkl')
            (target/'config.yaml').write_text(yaml.safe_dump(config))
            smoke.invoke(target, ['evaluator_rl.py'], f'evaluate_{enabled}')
            evaluation = next((target/'evaluate_outputs/Unicorn').iterdir())
            files = list((evaluation/'simulation').rglob('ild.out'))
            assert len(files) == int(enabled)
            assert yaml.safe_load((evaluation/'config.yaml').read_text())['output_ild'] is enabled
            evaluations.append(json.loads((evaluation/'data/metrics.json').read_text()))
        equal(checkpoints[0]['model_state_dict'], checkpoints[1]['model_state_dict'])
        for key in ['optimizers', 'rng', 'workers', 'summary_window', 'contract', 'selection']:
            equal(checkpoints[0]['training_state'][key], checkpoints[1]['training_state'][key])
        assert validations[0] == validations[1]
        assert evaluations[0] == evaluations[1]
        checks['six_worker_train_checkpoints_and_optimizer_rng_states_exact'] = True
        checks['validation_and_final_evaluation_all_metrics_exact'] = True

        hetero = copy_source(folder/'hetero');configure(hetero, False, workers=1, rounds=1)
        smoke.invoke(hetero, ['probe_att.py', '--algorithm', 'HeteroLight'], 'heterolight_off')
        assert not list(smoke.latest(hetero, 'HeteroLight').rglob('ild.out'))
        checks['heterolight_training_and_validation_off'] = True
        joint = copy_source(folder/'joint');smoke.configure(joint, rounds=1, joint=True, combo=True)
        config = yaml.safe_load((joint/'config.yaml').read_text());config['output_ild'] = False
        (joint/'config.yaml').write_text(yaml.safe_dump(config))
        smoke.invoke(joint, ['probe_att.py'], 'joint_all_modules_off')
        assert not list(smoke.latest(joint).rglob('ild.out'))
        checks['joint_training_all_modules_off'] = True
        # Rule-based evaluators and other ild.out maps share the same routing.
        for network in ['grid_network_4_4', 'monaco_network_30']:
            reports = []
            for enabled in [True, False]:
                config = yaml.safe_load((source/'config.yaml').read_text())
                config['output_ild'] = enabled
                config['sumo']['backend'] = 'libsumo'
                config['evaluation'].update(algorithm='MaxPressure', checkpoint=None,
                    network=network, seeds=[1000], max_steps=60)
                (source/'config.yaml').write_text(yaml.safe_dump(config))
                smoke.invoke(source, ['evaluator_non_rl.py'], f'rules_{network}_{enabled}')
                run = smoke.latest(source, 'MaxPressure') if (source/'train_outputs/MaxPressure').exists() else \
                    sorted((source/'evaluate_outputs/MaxPressure').iterdir())[-1]
                assert len(list(run.rglob('ild.out'))) == int(enabled)
                reports.append(json.loads((run/'data/metrics.json').read_text()))
            assert reports[0] == reports[1]
        checks['rule_evaluation_other_ild_maps_on_off_exact'] = True
        checks['source_maps_unchanged'] = before == map_hashes(source)
        assert checks['source_maps_unchanged']
        checks['formal_source_has_no_tests_dependency'] = not (source/'tests').exists()
    checks.update(wall_seconds=time.monotonic()-started, new_dependencies=[],
                  models_and_detector_logs_retained=False,
                  scope='File-output correctness/equivalence, not model performance comparison.')
    checks['source_hashes'] = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                              for name in ['run_paths.py', 'parameters.py', 'config.yaml']}
    (OUT/'runtime.json').write_text(json.dumps(checks, indent=2)+'\n')
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == '__main__': main()

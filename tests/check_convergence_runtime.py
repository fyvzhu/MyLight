"""Few-round real SUMO verification in disposable production copies, no full training."""
import json
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import yaml

from support import ROOT, copy_source, map_hashes
import check_att_selection_runtime as checks
from test_aes_integration import equal

OUT = ROOT/'tests/convergence_checks'


def verify(run, network_count=1):
    directory = run/'convergence'
    data = json.loads((directory/'learning_data.json').read_text())
    summary = json.loads((directory/'summary.json').read_text())
    selected = json.loads((run/'validation/selection.json').read_text())
    saved = checks.checkpoint(run, data['metadata']['completed_updates'])
    assert data['metadata']['algorithm'] == run.parent.name
    assert [r['completed_updates'] for r in data['validation']] == [r['completed_updates'] for r in selected['history']]
    assert [r['metrics']['ATT'] for r in data['validation']] == [r['score'] for r in selected['history']]
    assert [r['completed_updates'] for r in data['training_rewards']] == list(range(1, saved['completed_updates']+1))
    assert len(summary['networks']) == network_count
    assert summary['overall']['estimated_convergence_update'] is None  # short smoke test is not a convergence experiment
    images = list(directory.glob('*.png'))
    assert len(images) == (1 if network_count == 1 else network_count+1)
    for image in images:
        assert image.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n' and image.stat().st_size > 10000
    from convergence import analyze_data
    assert analyze_data(data) == summary
    return data, summary, saved


def main():
    started = time.monotonic();OUT.mkdir(exist_ok=True)
    checks.OUT = OUT
    report = {}
    with tempfile.TemporaryDirectory(prefix='unicorn-convergence-check-') as temporary:
        temporary = Path(temporary)
        source = copy_source(temporary/'new')
        checks.configure(source, workers=6, rounds=2)
        before = map_hashes(source)
        checks.invoke(source, ['probe_att.py'], 'six_worker_continuous')
        full = checks.latest(source)
        expected_data, expected_summary, expected = verify(full)
        assert expected_summary['overall']['status'] == 'insufficient_data'
        report['six_worker_unicorn_exports_real_measurements_and_valid_png'] = True

        # Compare the same sampled trajectory and gradients to the committed
        # pre-change lifecycle, with identical settings and random seeds.
        previous = copy_source(temporary/'previous')
        checks.configure(previous, workers=6, rounds=2)
        old = subprocess.check_output(['git', 'show', 'HEAD:training.py'], cwd=ROOT)
        (previous/'training.py').write_bytes(old)
        checks.invoke(previous, ['probe_att.py'], 'previous_lifecycle')
        old_saved = checks.checkpoint(checks.latest(previous), 2)
        equal(expected['model_state_dict'], old_saved['model_state_dict'])
        for key in ['optimizers', 'rng', 'workers', 'summary_window']:
            equal(expected['training_state'][key], old_saved['training_state'][key])
        report['sampling_weights_optimizers_and_rng_identical_to_previous_lifecycle'] = True

        checks.invoke(source, ['probe_att.py', '--stop-after', '1'], 'committed_pause')
        resumed = checks.latest(source)
        journal = resumed/'convergence/training_rewards.jsonl'
        with journal.open('a') as stream:
            stream.write(json.dumps({'completed_updates': 2, 'reward': -999, 'networks': {}})+'\n{partial')
        checks.invoke(source, ['probe_att.py', '--resume-run', str(resumed)], 'resume_after_stale_append')
        actual_data, actual_summary, actual = verify(resumed)
        equal(expected['model_state_dict'], actual['model_state_dict'])
        for key in ['optimizers', 'rng', 'workers', 'summary_window', 'selection']:
            equal(expected['training_state'][key], actual['training_state'][key])
        assert expected_data['training_rewards'] == actual_data['training_rewards']
        assert expected_data['validation'] == actual_data['validation']
        assert expected_summary['overall'] == actual_summary['overall']
        report['resume_rolls_back_journal_and_reproduces_uninterrupted_learning_data'] = True

        for p in (resumed/'convergence').glob('*.png'): p.unlink()
        (resumed/'convergence/summary.json').unlink()
        checks.invoke(source, ['probe_att.py', '--resume-run', str(resumed)], 'finished_run_recreates_exports')
        verify(resumed)
        report['finished_resume_recreates_analysis_without_new_training'] = True

        cfg = yaml.safe_load((source/'config.yaml').read_text())
        cfg['early_stopping'].update(enabled=True, min_updates=0, patience=1, min_relative_improvement=.999999)
        cfg['max_episodes'] = 3
        (source/'config.yaml').write_text(yaml.safe_dump(cfg))
        checks.invoke(source, ['probe_att.py', '--algorithm', 'HeteroLight'], 'heterolight_early_stop')
        data, summary, _ = verify(checks.latest(source, 'HeteroLight'))
        assert data['metadata']['training_status'] == 'early_stopped'
        report['heterolight_early_stopping_exports_correct_end_update'] = True
        checks.invoke(source, ['probe_att.py', '--controlled', 'invalid'], 'zero_completed_trip_fault')
        data, summary, _ = verify(checks.latest(source))
        assert summary['overall']['status'] == 'invalid_measurements'
        report['empty_trip_fault_does_not_claim_convergence'] = True

        joint = copy_source(temporary/'joint')
        checks.configure(joint, rounds=1, joint=True, combo=True)
        checks.invoke(joint, ['probe_att.py'], 'joint_all_modules')
        data, summary, _ = verify(checks.latest(joint), network_count=2)
        assert data['metadata']['advanced_vae'] and data['metadata']['aes']
        assert data['metadata']['ppo_variant'] == 'disppo' and data['metadata']['clipping'] == 'kl2clip'
        report['joint_per_network_exports_with_disppo_kl2clip_aes_advanced_vae'] = True
        assert before == map_hashes(source)
        report['source_maps_unchanged_and_no_tests_in_production_copies'] = not (source/'tests').exists()

        # Retain only small real output examples, no model/simulation artifacts.
        samples = OUT/'sample_outputs';samples.mkdir(exist_ok=True)
        for run, name in [(full, 'unicorn'), (checks.latest(source, 'HeteroLight'), 'heterolight'),
                          (checks.latest(joint), 'joint')]:
            dest = samples/name
            if dest.exists(): shutil.rmtree(dest)
            shutil.copytree(run/'convergence', dest)

    report.update(wall_seconds=time.monotonic()-started, new_dependencies=[], models_retained=False,
                  scope='Few-update correctness checks; no claim of trained performance or empirical convergence.')
    report['source_hashes'] = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                               for name in ['convergence.py', 'training.py', 'parameters.py', 'run_paths.py', 'config.yaml']}
    (OUT/'runtime.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__': main()

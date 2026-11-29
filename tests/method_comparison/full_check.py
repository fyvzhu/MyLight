"""One full 3600-second rollout/update per arm plus an eligible queue endpoint."""
import json
from pathlib import Path
import shutil
import tempfile
import time

from common import METHODS, best_record, inventory, read, write
from run import HERE, ROOT, invoke, pairing, prepare, verify


def main():
    started = time.monotonic()
    before = inventory(ROOT)
    output = HERE / 'checks'
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='full_', dir=output) as temp:
        study = Path(temp)
        protocol = prepare(study, [73], updates=1, seconds=3600, interval=1, smoke=True)
        first = study / 'cases/baseline_seed_73'
        invoke(study, first, 'reference', timeout=420)
        actual_reference = read(study / 'reference/data/metrics.json')
        # An explicitly controlled reference exercises successful queue selection
        # on untrained policies. These scores cannot support performance claims.
        reference = read(study / 'reference/data/metrics.json')
        for row in reference['episodes']:
            row['Trip Completion Rate'] = 0.
        reference['comparison']['fault_injection'] = 'zero reference flow, selection-path test only'
        write(study / 'reference/data/metrics.json', reference)
        for method in METHODS:
            case = study / 'cases' / f'{method}_seed_73'
            print('[Full horizon]', method, flush=True)
            invoke(study, case, 'train', timeout=420)
            row = read(case / 'selection.json')
            assert set(row['endpoints']) == {'final', 'best_att', 'best_queue'}
            assert best_record(row['history'], 'queue')['update'] == 1
            rollout = read(case / 'first_rollout.json')
            assert rollout['shape'][:2] == [239, 150]
            shutil.copyfile(case / 'train.log', output / f'full_{method}.log')
        paired = pairing(study, [73])
        # Check the normal evaluation entry for the secondary queue model too.
        invoke(study, first, 'evaluate', 'best_queue', timeout=420)
        report = read(first / 'evaluation/best_queue/data/metrics.json')
        assert len(report['episodes']) == 2
        verify(study)
        result = {'five_methods_six_workers_3600_seconds_one_update': True,
                  'effective_samples_per_method': 35850, 'paired': paired,
                  'eligible_queue_weights_and_evaluation': True,
                  'reference_flow_fault_injection_used_only_for_selector_path': True,
                  'actual_maxpressure_reference': actual_reference['aggregate'],
                  'production_inputs_unchanged': inventory(ROOT) == before,
                  'performance_evidence': False, 'wall_seconds': time.monotonic() - started}
        assert result['production_inputs_unchanged']
        write(output / 'full_verification.json', result)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

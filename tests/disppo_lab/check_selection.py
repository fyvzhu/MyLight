"""Check user-selected groups and independent continuation, without CUDA."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import run
from lab_common import HERE, inventory, ROOT, read, sha, write


def parser_checks(output):
    for count in range(1, 5):
        names = ['UNICORN', 'disppo', 'C1', 'c5'][:count]
        assert run.validate_methods(names, output) == [n.lower() for n in names]
        with patch.object(sys, 'argv', ['run.py', '--methods', *names, '--until', '600']), \
                patch.object(run, 'execute') as execute:
            run.main()
            assert execute.call_args.args[1] == [n.lower() for n in names]
            assert execute.call_args.args[2] == 600
    for args in [
        ['--methods'], ['--methods', 'unicorn', 'disppo', 'c1', 'c2', 'c3'],
        ['--methods', 'c1', 'C1'], ['--methods', 'unknown_method'],
        ['--methods', '../c1'], ['--methods', 'c1', '--batch', '2'], ['--batch', 'all'],
    ]:
        with patch.object(sys, 'argv', ['run.py', '--study', str(output), *args]), \
                patch.object(run, 'execute') as execute, contextlib.redirect_stderr(io.StringIO()):
            try: run.main()
            except SystemExit as error: assert error.code == 2
            else: raise AssertionError('Invalid selection accepted: '+str(args))
            execute.assert_not_called()
    for names in ([], ['c1', 'c1'], ['unicorn', 'disppo', 'c1', 'c2', 'c3']):
        try: run.execute(output, names, 1, device='cpu', budget=6, smoke=True, local=True)
        except ValueError: pass
        else: raise AssertionError('Invalid API selection accepted')
    assert not output.exists(), 'Rejected selections must not create experiment directories'
    with patch.object(sys, 'argv', ['run.py', '--batch', '2']), patch.object(run, 'execute') as execute:
        run.main(); assert execute.call_args.args[1] == ['c3', 'c4', 'c5', 'c6']


def completed(study, method, n):
    case = study/'cases'/method
    marker = read(case/'stages'/str(n)/'complete.json')
    assert marker['completed_updates'] == n
    rows = [json.loads(line) for line in (case/'training.jsonl').read_text().splitlines()]
    assert [r['completed_updates'] for r in rows] == list(range(1, n+1))


def check(output):
    output = Path(output).resolve()
    if output.exists(): raise ValueError('Use a fresh --output')
    before = inventory(ROOT)
    parser_checks(output)
    run.execute(output, ['unicorn', 'disppo', 'c1', 'c5'], 1, 'cpu', 6, 0, True, 4, True)
    untouched = {str(f.relative_to(output)): sha(f) for m in ('unicorn', 'disppo')
                 for f in (output/'cases'/m).rglob('*') if f.is_file()}
    run.execute(output, ['c5'], 2, 'cpu', 6, 0, True, 4, True)
    completed(output, 'c1', 1); completed(output, 'c5', 2)
    # Different starting points: C1 adds two updates, C5 adds one.
    run.execute(output, ['C1', 'c5'], 3, 'cpu', 6, 0, True, 4, True)
    completed(output, 'c1', 3); completed(output, 'c5', 3)
    for name, checksum in untouched.items(): assert sha(output/name) == checksum, name+' unexpectedly changed'
    assert inventory(ROOT) == before
    import torch
    assert not torch.cuda.is_initialized()
    write(output/'selection_checks.json', dict(status='passed', one_to_four_unique_methods=True,
        invalid_selection_rejected_before_writes=True, methods_and_batch_mutually_exclusive=True,
        single_method_real_SUMO_PPO_resume=True, two_methods_different_start_updates_resume=True,
        unselected_cases_all_files_unchanged=True, production_unchanged=True, CUDA_initialized=False))
    print(output/'selection_checks.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'results/selection_checks')
    args = parser.parse_args(); check(args.output)

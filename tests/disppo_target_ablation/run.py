"""Train only the scalar TD(lambda) control; reuse archived A/C results read-only."""
import argparse
import ast
import copy
import fcntl
from contextlib import contextmanager
import shutil
from pathlib import Path

from common import (DEFAULT_OUTPUT, DEFAULT_REFERENCE, ENDPOINTS, HERE, LEGACY, ROOT,
                    check_reference, inventory, invoke, read, script_hashes, sha, write)


@contextmanager
def lock(study):
    study.mkdir(parents=True, exist_ok=True)
    with (study/'coordinator.lock').open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare(study, reference=DEFAULT_REFERENCE, seed=0, device=None):
    study, reference = Path(study).resolve(), Path(reference).resolve()
    if (study/'protocol.json').exists():
        raise FileExistsError('Study already exists; verify and resume it')
    parent = check_reference(reference)
    if seed not in parent['training_seeds']:
        raise ValueError('The selected seed needs matching reference A/C runs')
    a, c = [reference/'cases'/f'{m}_seed_{seed}' for m in ('baseline','disppo')]
    config = read(a/'config.json')
    comparison = read(c/'config.json'); comparison['ppo_variant'] = 'unicorn'
    if comparison != config or config['ppo_variant'] != 'unicorn':
        raise ValueError('Reference A/C settings differ beyond Critic architecture')
    if config['disppo']['gae_lambda'] != .95:
        raise ValueError('This control preserves the original Actor lambda=.95')
    if config['aes'] or config['advanced_vae'] or config['clipping']!='fixed_clipping':
        raise ValueError('This ablation requires the existing fixed-clipping, AES-off, joint-off protocol')
    pairing_reference = {}
    for name, key in [('initialization.json', 'common_weights_sha256'),
                      ('first_rollout.json', 'common_buffers_sha256')]:
        expected = read(a/name)[key]
        if read(c/name)[key] != expected:
            raise ValueError(f'Reference A/C were not paired: {name}')
        pairing_reference[name] = {key: expected}
    backend = LEGACY/'run.py'
    if sha(backend) != parent['coordinator_hashes']['run.py']:
        raise ValueError('Reference coordinator changed; review its frozen version')
    source = study/'source'
    shutil.copytree(reference/'source', source)
    shutil.copy2(backend, study/'backend_coordinator.py')
    shutil.copy2(HERE/'target_variant.py', source/'target_variant.py')
    runner = source/'runner_unicorn.py'
    runner.write_text(runner.read_text() + '\nif _experiment_os.environ.get("UNICORN_EXPERIMENT_CASE"):\n    from target_variant import install_runner as _install_target_runner\n    _install_target_runner(Runner, _experiment_json.loads(_experiment_os.environ["UNICORN_EXPERIMENT_CASE"]))\n')
    entry = source/'experiment_entry.py'
    text = entry.read_text()
    guards = {
        '        return buffers, metrics\n':
            "        from target_variant import verify_pairing_record\n"
            "        verify_pairing_record(case, 'first_rollout.json', 'common_buffers_sha256')\n",
        "        print(f'[PPO] update={updates_seen[0]+1} Actor+Critic":
            "        from target_variant import verify_pairing_record\n"
            "        verify_pairing_record(case, 'initialization.json', 'common_weights_sha256')\n",
    }
    for anchor, insertion in guards.items():
        if text.count(anchor) != 1:
            raise RuntimeError('Review early pairing guards against the frozen training entry')
        text = text.replace(anchor, insertion+anchor)
    entry.write_text(text)
    # Freeze just the previously verified pure Critic-loss helpers, not its launcher.
    helper = LEGACY/'harness.py'
    tree = ast.parse(helper.read_text())
    lines = helper.read_text().splitlines(keepends=True)
    pieces = [ ''.join(lines[n.lineno-1:n.end_lineno]) for n in tree.body
               if isinstance(n,ast.FunctionDef) and n.name in ('forward','losses') ]
    if len(pieces)!=2:
        raise RuntimeError('Review diagnostic loss helper extraction')
    (source/'_diagnostic_losses.py').write_text('\n\n'.join(pieces))
    case = study/'cases'/f'scalar_td_lambda_seed_{seed}'
    case.mkdir(parents=True)
    write(case/'config.json', config)
    write(case/'experiment.json', {'version':'scalar_td_lambda_mse_control_v1',
          'method':'scalar_td_lambda','eta':0.0,'critic_lambda':.95})
    write(case/'pairing_reference.json', pairing_reference)
    ref_report = reference/'reference/data/metrics.json'
    if read(reference/'reference.lock.json')['sha256'] != sha(ref_report):
        raise ValueError('Reference MaxPressure measurements changed')
    destination = study/'reference/data/metrics.json'
    destination.parent.mkdir(parents=True)
    shutil.copy2(ref_report,destination)
    protocol = {'version':1,'reference':str(reference),'reference_protocol_sha256':sha(reference/'protocol.json'),
        'updates':config['max_episodes'],'training_seed':seed,'device':device or parent['device'],
        'case':str(case.relative_to(study)),'base_config':config,
        'case_hashes':{name:sha(case/name) for name in
                       ('config.json', 'experiment.json', 'pairing_reference.json')},
        'source_hashes':inventory(source),'scripts':script_hashes(),
        'backend_sha256':sha(study/'backend_coordinator.py'),'reference_report_sha256':sha(destination),
        'diagnostic_helper_sha256':sha(helper),'production_before':inventory(ROOT),
        'reused_methods':['baseline','disppo'],'new_methods':['scalar_td_lambda'],
        'actor_gae_lambda':.95,'critic_lambda':.95,'primary_endpoint':'final',
        'diagnostic_reference':'own-policy finite-horizon realized returns; no critic bootstrap'}
    write(study/'protocol.json',protocol)
    return protocol


def verify(study):
    study=Path(study); p=read(study/'protocol.json')
    if script_hashes()!=p['scripts'] or inventory(study/'source')!=p['source_hashes']:
        raise ValueError('Frozen test scripts or source changed')
    if sha(study/'backend_coordinator.py')!=p['backend_sha256']:
        raise ValueError('Frozen invocation backend changed')
    if sha(study/'reference/data/metrics.json')!=p['reference_report_sha256']:
        raise ValueError('Copied MaxPressure reference changed')
    for name,digest in p['case_hashes'].items():
        if sha(study/p['case']/name)!=digest:
            raise ValueError(f'Control settings changed: {name}')
    reference=Path(p['reference'])
    if sha(reference/'protocol.json')!=p['reference_protocol_sha256']:
        raise ValueError('Reference protocol changed')
    check_reference(reference)
    return p


def paired(study, protocol):
    b=Path(study)/protocol['case']
    if not (b/'first_rollout.json').exists():
        return
    result={}
    for method in ('baseline','disppo'):
        a=Path(protocol['reference'])/'cases'/f'{method}_seed_{protocol["training_seed"]}'
        for name,key in [('initialization.json','common_weights_sha256'),
                         ('first_rollout.json','common_buffers_sha256')]:
            if read(a/name)[key]!=read(b/name)[key]:
                raise ValueError(f'Initial pairing mismatch against {method}: {name}')
        result[method]={'common_initial_weights':True,'first_rollout_common_buffers':True}
    write(Path(study)/'pairing.json',result)


def execute(study, protocol, until):
    study=Path(study); case=study/protocol['case']; target=case/'stages'/str(until)
    if not 1<=until<=protocol['updates'] or until%protocol['base_config']['validation']['interval']:
        raise ValueError('Stage must be a validation boundary inside the frozen budget')
    print(f'[B control] seed={protocol["training_seed"]}, target={until}/{protocol["updates"]}; A/C are read-only',flush=True)
    if not (target/'selection.json').exists():
        invoke(study,case,'train',stop_after=until)
    selection=read(target/'selection.json')
    if selection['completed_updates']!=until:
        raise ValueError('Incomplete B stage')
    if any(not (target/'endpoints'/f'{e}.pkl').exists() for e in selection['endpoints']):
        invoke(study,case,'train',stop_after=until)
        selection=read(target/'selection.json')
    paired(study,protocol)
    for endpoint in ENDPOINTS:
        weights=target/'endpoints'/f'{endpoint}.pkl'
        if not weights.exists():
            if endpoint not in selection['endpoints'] and endpoint!='final':
                print(f'[Skip] no eligible {endpoint}',flush=True); continue
            raise FileNotFoundError(weights)
        report=target/'evaluation/validation'/endpoint/'data/metrics.json'
        if report.exists() and read(report)['comparison']['checkpoint_sha256']==sha(weights):
            print(f'[Skip] B {endpoint}: verified evaluation exists',flush=True); continue
        invoke(study,case,'evaluate',endpoint=endpoint,stage=until)
    write(target/'completed.json',{'updates':until,'endpoints':selection['endpoints']})
    from analyze import analyze
    analyze(study,until)
    verify(study)
    write(study/'integrity.json',{'source_verified':True,'reference_read_only':True,
          'production_matches_start':inventory(ROOT)==protocol['production_before']})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--reference',type=Path,default=DEFAULT_REFERENCE)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',choices=['cpu','cuda'])
    parser.add_argument('--until',type=int,default=200)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args(); study=args.output.resolve()
    if not study.is_relative_to(ROOT/'tests'):
        parser.error('Output must be under this project tests/')
    with lock(study):
        if (study/'protocol.json').exists():
            protocol=verify(study)
            print('[Resume] verified existing control study',flush=True)
        elif args.resume:
            raise FileNotFoundError('No prepared study to resume')
        else:
            protocol=prepare(study,args.reference,args.seed,args.device)
        print('Study:',study,flush=True)
        if not args.prepare_only:
            execute(study,protocol,args.until)


if __name__=='__main__':
    main()

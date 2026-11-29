"""One command, three paired arms: baseline / complete DisPPO / cost auxiliary."""
import argparse
import copy
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(SUITE))
from suite_common import inventory, read, sha, write, stream_process, invoke

REFERENCE = SUITE/'results/grid5x5_400'
EVIDENCE = SUITE/'results/disppo_followup_v1'
OUTPUT = SUITE/'results/cost_aux_grid5x5_v1'
METHODS = ('baseline', 'disppo', 'disppo_cost_aux')
VERSION = 'disppo_cost_aux_v1'


def legacy():
    spec = importlib.util.spec_from_file_location('_cost_legacy_suite', SUITE/'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Review copied trainer hook: '+old[:80])
    return text.replace(old, new)


def scripts():
    return {p.name:sha(p) for p in HERE.glob('*.py')}


def prepare(study, device='cuda', smoke=False):
    study = Path(study).resolve()
    if not study.is_relative_to(ROOT/'tests') or study == REFERENCE or study.is_relative_to(REFERENCE):
        raise ValueError('Use an independent output directory under tests/')
    if (study/'protocol.json').exists():
        raise FileExistsError('Already prepared')
    evidence = read(EVIDENCE/'conditional_stage_8.json')
    if (evidence['optimizer_updates'] != 0 or len(evidence['groups']) != 12
            or any(g['continuations']!=8 or not g['same_prefix_verified'] for g in evidence['groups'])):
        raise ValueError('Expected completed conditional diagnostic evidence')
    parent = read(REFERENCE/'protocol.json')
    if inventory(REFERENCE/'source') != parent['source_hashes']:
        raise ValueError('Archived 400-update suite source checksum mismatch')
    study.mkdir(parents=True, exist_ok=True)
    marker = study/'preparing.json'
    if (study/'source').exists():
        if not marker.exists() or list((study/'cases').glob('*/train/models/checkpoints/*.pkl')):
            raise ValueError('Unrecognized incomplete output; choose a different --output')
        for name in ('source','cases','test_code','risk_runtime'):
            shutil.rmtree(study/name, ignore_errors=True)
    write(marker, {'version':VERSION})
    source = study/'source'
    shutil.copytree(REFERENCE/'source', source, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(REFERENCE/'backend_coordinator.py', study/'backend_coordinator.py')
    (study/'test_code').mkdir(exist_ok=True)
    for path in HERE.glob('*.py'):
        shutil.copy2(path, study/'test_code'/path.name)
    shutil.copy2(HERE/'adapter.py', source/'cost_adapter.py')
    risk = SUITE/'risk'
    (study/'risk_runtime').mkdir(exist_ok=True)
    for name in ('worker.py','randomness.py','diagnostics.py','risk_math.py','common.py'):
        shutil.copy2(risk/name, study/'risk_runtime'/name)
    model = source/'models/Unicorn.py'
    model.write_text(replace(model.read_text(), '        self.actor_lr = actor_lr\n',
        '        from cost_adapter import attach_head\n        attach_head(self)\n        self.actor_lr = actor_lr\n'))
    adapter = source/'adapt.py'
    adapter.write_text(replace(adapter.read_text(), '    from target_variant import install_runner as target_install\n',
                               '    from cost_adapter import install_runner as target_install\n'))
    native = source/'_native_entry.py'
    text = replace(native.read_text(),
        '    driver.calculate_gradients_ma_ppo = hybrid_update(driver.calculate_gradients_ma_ppo, experiment, hybrid_log)\n',
        "    from cost_adapter import cost_update\n"
        "    driver.calculate_gradients_ma_ppo = cost_update(driver.calculate_gradients_ma_ppo, experiment, case/'cost_losses.jsonl')\n")
    text = replace(text, '    original_combine = driver.get_global_train_buffer\n',
        '    from cost_adapter import combine_with_cost\n'
        '    driver.get_global_train_buffer = combine_with_cost(driver.get_global_train_buffer)\n'
        '    original_combine = driver.get_global_train_buffer\n')
    native.write_text(text)
    entry = source/'experiment_entry.py'
    # Serialize reference/evaluation too, if a coordinator exits while its child survives.
    entry.write_text('''import json, os, sys, fcntl
from pathlib import Path
from adapt import install_value_scale, install_checkpoint_rotation, recover
install_value_scale(json.loads(os.environ['UNICORN_EXPERIMENT_CASE']))
install_checkpoint_rotation()
case = Path(sys.argv[sys.argv.index('--case')+1])
mode = sys.argv[sys.argv.index('--mode')+1]
with (case/'operation_worker.lock').open('w') as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('[Resume] Previous child still owns the case; waiting without interrupting it', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    if mode == 'train':
        completed = recover(case)
        from cost_adapter import trim_log
        trim_log(case/'cost_losses.jsonl', completed)
    from _native_entry import main
    main()
''')
    seconds = 600 if smoke else 3600
    cap, interval = (2, 1) if smoke else (400, 50)
    horizons = [2, 4] if smoke else [40, 80]
    if smoke:
        params = source/'parameters.py'
        params.write_text(replace(params.read_text(), 'MAX_SUMO_STEP       = 3600', 'MAX_SUMO_STEP       = 600'))
    # Exclude every already inspected development seed as well as the new screening set.
    reserved = sorted(set(parent['additional_traffic_seeds_excluded_from_training']+
                         [1400,32361]+list(range(45001,45006))))
    env = source/'env/matsc.py'
    text = env.read_text()
    anchor = 'reserved = set(VALIDATION_PARAMS.SEEDS) | set(EVALUATION_PARAMS.SEEDS)'
    if text.count(anchor) != 2:
        raise ValueError('Review training traffic-seed exclusion hook')
    env.write_text(text.replace(anchor, anchor+' | '+repr(set(reserved))))
    cfg = copy.deepcopy(parent['base_config'])
    cfg.update(max_episodes=cap, output_ild=False, ppo_variant='unicorn', aes=False,
               advanced_vae=False, clipping='fixed_clipping')
    cfg['training']['networks'][0]['workers'] = 1 if smoke else 6
    cfg['validation'].update(interval=interval, max_steps=seconds, seeds=[22001] if smoke else list(range(22001,22006)))
    cfg['evaluation'].update(max_steps=seconds)
    cfg['checkpoints'] = {'interval':interval, 'keep':1}
    cfg['early_stopping']['enabled'] = False
    cases = {}
    for method in METHODS:
        c = copy.deepcopy(cfg)
        c['ppo_variant'] = 'unicorn' if method=='baseline' else 'disppo'
        exp = {'version':VERSION, 'method':method, 'eta':0., 'value_multiplier':1.,
               'cost_horizons':horizons, 'initial_gradient_ratio':.1,
               'cost_target':'log1p(full-window future mean outstanding vehicles / junctions)',
               'training_only_pooling':'legal phase mean, then node mean/std within each Worker'}
        case = study/'cases'/f'{method}_seed_0'
        write(case/'config.json', c)
        write(case/'experiment.json', exp)
        cases[method] = {name:sha(case/name) for name in ('config.json','experiment.json')}
    helper_hashes = {p.name:sha(p) for p in (study/'risk_runtime').glob('*.py')}
    p = {'version':VERSION, 'updates':cap, 'default_until':100 if not smoke else 2,
         'checkpoint_interval':interval, 'keep_recovery_points':1, 'training_seeds':[0],
         'device':device, 'seconds':seconds, 'smoke':smoke, 'methods':list(METHODS),
         'base_config':cfg, 'cases':cases, 'source_hashes':inventory(source), 'scripts':scripts(),
         'backend_sha256':sha(study/'backend_coordinator.py'), 'risk_helper_hashes':helper_hashes,
         'production_before':inventory(ROOT), 'parent_protocol_sha256':sha(REFERENCE/'protocol.json'),
         'evidence':{name:sha(EVIDENCE/name) for name in ('conditional_stage_8.json','offline.json')},
         'screen_seeds':[45001] if smoke else list(range(45001,45006)),
         'screen_policy_seeds':[21] if smoke else [21,121,221],
         'known_failure_seeds':[1400], 'known_failure_policy_seeds':[21],
         'primary_endpoint':'best_att', 'endpoints':['final','best_att','best_queue'],
         'best_model_rule_unchanged':'trex_inspired_validation_att_v1',
         'final_test_seeds_used':False, 'additional_traffic_seeds_excluded_from_training':reserved,
         'coefficient_rule':'Once at first candidate Critic epoch: clip(0.1*||VL*grad QR||/||grad cost||,1e-8,1), shared Critic parameters only. Persisted in model buffers; never retuned by validation.',
         'inference_note':'Dormant cost head in all test models for exact architecture/RNG pairing; only candidate trains it. No Actor input or reward changes.'}
    write(study/'protocol.json', p)
    marker.unlink()
    return p


def verify(study):
    study = Path(study)
    p = read(study/'protocol.json')
    if p['version'] != VERSION or p['scripts'] != scripts() or inventory(study/'source') != p['source_hashes']:
        raise ValueError('Frozen experiment implementation changed; use a new output')
    if sha(study/'backend_coordinator.py') != p['backend_sha256']:
        raise ValueError('Frozen launcher changed')
    for method, files in p['cases'].items():
        for name, expected in files.items():
            if sha(study/'cases'/f'{method}_seed_0'/name) != expected:
                raise ValueError('Frozen training config changed')
    for name, expected in p['scripts'].items():
        if sha(study/'test_code'/name) != expected:
            raise ValueError('Archived test script changed')
    for name, expected in p['risk_helper_hashes'].items():
        if sha(study/'risk_runtime'/name) != expected:
            raise ValueError('Frozen diagnostic helper changed')
    return p


def isolation(study, p):
    current = inventory(ROOT)
    changed = [name for name in sorted(set(current)|set(p['production_before']))
               if current.get(name) != p['production_before'].get(name)]
    write(Path(study)/'isolation.json', {'production_code_unchanged':all(x=='config.yaml' for x in changed),
        'root_config_changed_externally': 'config.yaml' in changed,
        'root_config_is_not_used_after_preparation':True, 'changed_production_files':changed})
    if any(x != 'config.yaml' for x in changed):
        raise ValueError('Production code changed externally; inspect isolation.json')


def execute(study, p, until, phase='all'):
    if until < 1 or until > p['updates'] or until % p['checkpoint_interval']:
        raise ValueError('Use a 50-update boundary within the frozen 400-update cap')
    if phase in ('all','train'):
        ref = Path(study)/'reference/data/metrics.json'
        if not ref.exists():
            print('[Reference] MaxPressure on unchanged validation seeds', flush=True)
            invoke(study, Path(study)/'cases/baseline_seed_0', 'reference')
        lock = Path(study)/'reference.lock.json'
        if lock.exists() and read(lock)['sha256'] != sha(ref):
            raise ValueError('MaxPressure reference changed')
        write(lock, {'sha256':sha(ref)})
        trainer = legacy()
        for index, method in enumerate(METHODS, 1):
            print(f'[Case {index}/3] {method}; target={until}, cap={p["updates"]}', flush=True)
            trainer.train_arm(Path(study), p, method, until)
    if phase in ('all','diagnose'):
        env = {**os.environ, 'PYTHONDONTWRITEBYTECODE':'1', 'CUDA_VISIBLE_DEVICES':'',
               'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1',
               'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0')}
        env.pop('RAY_ADDRESS', None)
        stream_process([sys.executable,'-B','-u',str(Path(study)/'test_code/probe.py'),
                        '--study',str(study),'--until',str(until)], cwd=study, env=env,
                       log=Path(study)/f'probe_{until}.log')
        from analyze import analyze
        analyze(Path(study), until)
    verify(study)
    isolation(study, p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--until', type=int, default=100)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0], help='This first screening supports paired training seed 0.')
    parser.add_argument('--device', choices=['cpu','cuda'], default=None)
    parser.add_argument('--phase', choices=['all','train','diagnose'], default='all')
    parser.add_argument('--resume', action='store_true', help='Optional: an existing study resumes automatically')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    study = args.output.resolve()
    if not study.is_relative_to(ROOT/'tests') or args.seeds != [0]:
        parser.error('Use an output under tests/ and paired --seeds 0')
    study.mkdir(parents=True, exist_ok=True)
    with (study/'coordinator.lock').open('w') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This output already has an active coordinator')
        if (study/'protocol.json').exists():
            p = verify(study)
            if args.device is not None and args.device != p['device']:
                parser.error('Resume must use the frozen original device')
            print('[Resume] frozen configs, source and scripts verified', flush=True)
        else:
            if args.resume or args.phase == 'diagnose':
                parser.error('No prepared study exists')
            p = prepare(study, args.device or 'cuda')
        print(f'Study: {study}\nThree arms, {args.until} updates EACH; rotating recovery every {p["checkpoint_interval"]}; keep=1', flush=True)
        if not args.prepare_only:
            execute(study, p, args.until, args.phase)


if __name__ == '__main__':
    main()

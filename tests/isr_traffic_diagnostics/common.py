"""Filesystem and process isolation for the ISR experiment (no production imports)."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = ('baseline', 'free_nats', 'traffic_td', 'combined')
MILESTONES = (300, 600, 1000, 1500, 2500)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False, ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def inventory(base):
    base = Path(base)
    files = list(base.glob('*.py')) + [base / 'config.yaml']
    for folder in ('env', 'models', 'maps'):
        files += [p for p in (base / folder).rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix in ('.py', '.json', '.xml')
                  and not p.name.startswith(('trip_', 'statistic_', 'routes_output_'))]
    return {str(p.relative_to(base)): digest(p) for p in sorted(files)}


def code_inventory():
    files = {p.name: digest(p) for p in sorted(HERE.glob('*.py'))}
    for name in ('common.py', 'mechanism.py'):
        files['previous/'+name] = digest(ROOT/'tests/isr_prediction'/name)
    return files


def freeze(study, seeds, smoke=False):
    """Freeze code/config once. Root config edits after launch cannot change this study."""
    import yaml
    study = Path(study).resolve()
    marker = study / 'protocol.json'
    if marker.exists():
        protocol = read_json(marker)
        if protocol['training_seeds'] != seeds or protocol['smoke'] != smoke:
            raise ValueError('Existing study has different training seeds/smoke mode; choose another --study')
        verify(study)
        return protocol
    study.mkdir(parents=True, exist_ok=True)
    before = inventory(ROOT)
    source = study / 'source'
    source.mkdir(exist_ok=False)
    for name in before:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    config = yaml.safe_load((ROOT / 'config.yaml').read_text())
    config.update(max_episodes=2500, output_ild=False, ppo_variant='unicorn',
                  clipping='fixed_clipping', advanced_vae=False, aes=False)
    config['training'] = {'mode': 'single', 'seed': seeds[0],
                          'networks': [{'name': 'grid_network_5_5', 'workers': 6}]}
    config['early_stopping']['enabled'] = False
    config['checkpoints'] = {'interval': 50, 'keep': 1}
    dev = [64001, 64002, 64003, 64004, 64005]
    representation = [64021, 64022]
    final = list(range(74001, 74011))
    policies = [21, 121, 221]
    # Native samplers exclude validation + evaluation seeds. Reserve ALL of these
    # without changing native sampler code or exposing the final holdout to ranking.
    original_test = list(config['evaluation']['seeds'])
    reserved = sorted(set(original_test + dev + representation + final))
    if set(config['validation']['seeds']) & set(reserved):
        raise ValueError('Validation and reserved development/test traffic seeds overlap')
    config['evaluation']['seeds'] = reserved
    config['evaluation']['network'] = 'grid_network_5_5'
    config['validation']['interval'] = 50
    if smoke:
        config['training']['networks'][0]['workers'] = 1
        config['checkpoints']['interval'] = 1
        config['validation'].update(interval=1, num_seeds=1, seeds=[62001], max_steps=600)
        dev, representation, policies = [64001], [64021, 64022], [21]
        # Short simulation is CORRECTNESS ONLY, never used for performance ranking.
        path = source / 'parameters.py'
        text = path.read_text()
        import re
        text, count = re.subn(r'(MAX_SUMO_STEP\s*=\s*)3600', r'\g<1>120', text)
        if count != 1:
            raise ValueError('Review smoke simulation constant before continuing')
        text, count = re.subn(r'(USE_GPU\s*=\s*)True', r'\g<1>False', text)
        if count != 1:
            raise ValueError('Review smoke GPU constant before continuing')
        path.write_text(text)
    from mechanism import DEFAULTS
    protocol = dict(version='traffic_grounded_td_v1', smoke=smoke, training_seeds=seeds,
                    methods=list(METHODS), max_updates=2500, config=config,
                    development_seeds=dev, representation_seeds=representation,
                    development_policy_seeds=policies, final_holdout_seeds=final,
                    original_evaluation_seeds=original_test,
                    auxiliary=dict(DEFAULTS),
                    baseline_inputs=before, source_hashes=inventory(source),
                    test_code_hashes=code_inventory(),
                    kl_rule='Actor selected arms: per-vector Free Nats 0.1, keep SUM; Critic always native',
                    target_rule='normalized discounted future V1 traffic channels 1..6, movement order; '
                                'next behavior action only for target bootstrap, never inference input',
                    gradient_rule='fixed initial coefficient ceiling and per-epoch 5% cap against PPO ISR gradient',
                    selection_rule='native validation ATT, unchanged')
    if inventory(ROOT) != before:
        raise RuntimeError('Production inputs changed while freezing; retry with a new study directory')
    write_json(marker, protocol)
    return protocol


def verify(study):
    protocol = read_json(Path(study) / 'protocol.json')
    if inventory(Path(study) / 'source') != protocol['source_hashes']:
        raise ValueError('Frozen source changed; refusing to mix experimental protocols')
    if code_inventory() != protocol['test_code_hashes']:
        raise ValueError('Test implementation changed since this study was frozen; use a new --study')
    return protocol


def child_env(source, config, cpu=False):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
               UNICORN_SETTINGS_JSON=json.dumps(config),
               PYTHONPATH=os.pathsep.join((str(source), str(HERE))),
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if cpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    # Do not attach to another terminal's Ray cluster.
    env.pop('RAY_ADDRESS', None)
    return env


def command(args, *, cwd, env, log, label):
    """Stream all child output, with a heartbeat during quiet SUMO work."""
    import selectors
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with Path(log).open('a') as stream:
        process = subprocess.Popen([sys.executable, '-B', '-u', *map(str, args)],
                                   cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, bufsize=0)
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        pending, last = b'', time.monotonic()
        try:
            while selector.get_map():
                events = selector.select(timeout=1)
                for key, _ in events:
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    pending += chunk
                    while b'\n' in pending:
                        line, pending = pending.split(b'\n', 1)
                        line = line.decode(errors='replace')
                        stream.write(line + '\n'); stream.flush()
                        print(f'[{label}] {line}', flush=True)
                        last = time.monotonic()
                if time.monotonic() - last >= 30:
                    print(f'[{label}] still running; detailed log: {log}', flush=True)
                    last = time.monotonic()
            if pending:
                line = pending.decode(errors='replace')
                stream.write(line + '\n')
                print(f'[{label}] {line}', flush=True)
            code = process.wait()
            if code:
                raise RuntimeError(f'{label} failed with exit {code}; see {log}')
        except BaseException:
            # Only this explicitly created subprocess; never another training job.
            if process.poll() is None:
                process.send_signal(2)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.terminate(); process.wait(timeout=30)
            raise
        finally:
            selector.close()


def case_dir(study, method, seed):
    if method not in METHODS:
        raise ValueError(method)
    return Path(study) / 'cases' / f'{method}_seed_{seed}'

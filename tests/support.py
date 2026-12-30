"""Temporary source copies used by integration tests; never imported by production."""
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import yaml
import ast

ROOT = Path(__file__).resolve().parents[1]
BASELINE = 'b7aebdc'


def unicorn_baseline_ast(text):
    """Select the original branch for existing baseline-only AST regressions."""
    class Baseline(ast.NodeTransformer):
        def visit_If(self, node):
            if isinstance(node.test, ast.Name) and node.test.id == 'distributional':
                return [self.visit(child) for child in node.orelse]
            test = node.test
            if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                    and test.left.id == 'advanced_vae' and len(test.ops) == 1
                    and isinstance(test.ops[0], (ast.Is, ast.IsNot))
                    and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None):
                branch = node.body if isinstance(test.ops[0], ast.Is) else node.orelse
                return [self.visit(child) for child in branch]
            return self.generic_visit(node)
    return Baseline().visit(ast.parse(text))


def copy_source(target, baseline=False):
    target.mkdir(parents=True)
    if baseline:
        archive = subprocess.check_output(['git', 'archive', BASELINE], cwd=ROOT)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(target)
    else:
        names = set(subprocess.check_output(['git','ls-files','-z'], cwd=ROOT).decode().split('\0'))
        names |= {'config.yaml','env/sumo.py','run_paths.py','evaluation.py','evaluation_metrics.py',
                  'summarize_evaluation.py', 'training.py', 'model_io.py', 'validation_runner.py', 'early_stopping.py',
                  'ppo_clipping.py','disppo.py','aes.py','training_scenarios.py','advanced_vae.py','convergence.py'}
        for name in names:
            if not name or name.startswith(('tests/', 'train_outputs/', 'evaluate_outputs/')) or not (ROOT / name).is_file():
                continue
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, dest)
    return target


def command(source, args, gpu=False, timeout=180, extra_env=None):
    env = {**os.environ, 'PYTHONPATH':str(source), 'PYTHONDONTWRITEBYTECODE':'1',
           'SUMO_HOME':os.environ.get('SUMO_HOME') or str(ROOT.parent/'software/sumo-1.16.0'),
           'OMP_NUM_THREADS':'14','MKL_NUM_THREADS':'14'}
    if gpu: env.pop('CUDA_VISIBLE_DEVICES',None)
    else: env['CUDA_VISIBLE_DEVICES']=''
    if extra_env:env.update(extra_env)
    result = subprocess.run([sys.executable,'-B','-u',*args], cwd=source, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if result.returncode:
        raise AssertionError(result.stdout[-12000:])
    return result.stdout


def set_evaluation(source, algorithm, checkpoint=None, network='grid_network_5_5', backend='libsumo'):
    path = source / 'config.yaml'
    config = yaml.safe_load(path.read_text())
    config['sumo']['backend'] = backend
    config['evaluation'] = {'algorithm':algorithm,'checkpoint':str(checkpoint) if checkpoint else None,
                            'network':network,'seeds':[1000,1100],'policy_seed':21,'max_steps':60}
    path.write_text(yaml.safe_dump(config))


def map_hashes(source):
    import hashlib
    return {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (source/'maps').rglob('*') if p.is_file() and '__pycache__' not in p.parts}

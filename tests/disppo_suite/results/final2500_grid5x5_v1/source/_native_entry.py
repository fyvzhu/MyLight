"""Run the real frozen trainer and attach two passive selection records."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from _comparison_common import ENDPOINTS, fingerprint_initial, queue_score, read, sha, tensor_hash, write


def evaluate(case, output, checkpoint=None, reference=False, split='validation'):
    from evaluation import seed_policy
    from model_io import checkpoint_schema, evaluation_model
    from run_paths import RunPaths
    from utils import set_env

    config = read(case / 'config.json')
    validation = reference or split == 'validation'
    seeds = config['validation']['seeds'] if validation else config['evaluation']['seeds']
    seconds = config['validation']['max_steps'] if validation else config['evaluation']['max_steps']
    seed_policy(config['evaluation']['policy_seed'])
    if validation:
        seed_policy(config['validation']['policy_seed'])
    algorithm = 'MaxPressure' if reference else 'Unicorn'
    output.mkdir(parents=True, exist_ok=True)
    run = RunPaths(output, 'evaluate', algorithm)
    run.data.mkdir(exist_ok=True)
    run.simulation.mkdir(exist_ok=True)
    env = set_env(0, run, test=True, network=config['evaluation']['network'],
                  schema=None if reference else checkpoint_schema(checkpoint, algorithm))
    env.max_test_step = seconds
    try:
        if reference:
            from evaluator_non_rl import Evaluator
            evaluator = Evaluator(env, run)
        else:
            from evaluator_rl import Evaluator
            model = evaluation_model(env, algorithm, checkpoint)
            evaluator = Evaluator(env, model, run)
            evaluator.load_model(checkpoint, validation=validation)
        for index, seed in enumerate(seeds):
            print(f'[Evaluation progress] {index+1}/{len(seeds)} seed={seed}',flush=True)
            evaluator.evaluate(index, seed)
        evaluator.output_eval_data()
        report = read(run.data / 'metrics.json')
        report['comparison'] = {'checkpoint_sha256': sha(checkpoint) if checkpoint else None,
                                'seeds': seeds, 'seconds': seconds, 'split': split}
        write(run.data / 'metrics.json', report)
        run.save_config(checkpoint=checkpoint)
    finally:
        if env.simulator.isLoaded():
            env.simulator.close()
    shutil.rmtree(run.simulation)


def train(case, reference, stop_after):
    import torch
    import ray
    import training
    import driver_unicorn as driver
    from model_io import atomic_save, capture_rng, restore_rng
    from run_paths import RunPaths
    import parameters as settings
    from variants import hybrid_update
    experiment = read(case / 'experiment.json')
    if os.environ.get('UNICORN_EXPERIMENT_DEVICE') == 'cpu':
        os.nice(10)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        settings.TRAIN_PARAMS.USE_GPU = False
        settings.TRAIN_PARAMS.NUM_GPU = 0
        settings.SAMPLING_RUNTIME_ENV.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    contract = training.training_contract
    training.training_contract = lambda algorithm: {**contract(algorithm), 'test_experiment': experiment}
    snapshot = training.weights_snapshot
    def weights(*args, **kwargs):
        payload = snapshot(*args, **kwargs)
        payload['test_experiment'] = experiment
        return payload
    training.weights_snapshot = weights
    def hybrid_log(row):
        with (case / 'hybrid_losses.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
    from long_adapter import update_function
    driver.calculate_gradients_ma_ppo = update_function(driver.calculate_gradients_ma_ppo, experiment, case/'mechanism.jsonl')

    root = case / 'train'
    checkpoints = sorted((root / 'models/checkpoints').glob('checkpoint_*.pkl'))
    state = {'history': [], 'best_queue': None}
    if checkpoints:
        saved = torch.load(checkpoints[-1], map_location='cpu')
        state = saved['training_state']['comparison']
    original_create = RunPaths.create

    def create(cls, stage, algorithm):
        if stage != 'train':
            return original_create(stage, algorithm)
        root.mkdir(exist_ok=True)
        run = cls(root, stage, algorithm)
        for folder in (run.model, run.tensorboard, run.simulation):
            folder.mkdir(exist_ok=True)
        return run

    RunPaths.create = classmethod(create)
    original_commit = training.commit

    class Pause(Exception):
        pass

    def commit(run, payload, allow_pause=True):
        selection = payload['training_state']['selection']
        for row in selection['history'][len(state['history']):]:
            score, reason = queue_score(row['report'], reference)
            update = row['completed_updates']
            if score is not None and (state['best_queue'] is None
                                      or score < state['best_queue']['selection']['score']):
                candidate = {k: v for k, v in payload.items() if k != 'training_state'}
                candidate['selection'] = {'metric': 'Queue Length', 'score': score,
                                          'min_completion_ratio': 1.0}
                state['best_queue'] = candidate
            state['history'].append({'update': update, 'att': row['score'],
                                      'queue': score, 'queue_reason': reason})
        payload['training_state']['comparison'] = state
        original_commit(run, payload)
        endpoints = case / 'endpoints'
        endpoints.mkdir(exist_ok=True)
        for name, weights in (('best_att', selection['best_weights']),
                              ('best_queue', state['best_queue'])):
            if weights is not None:
                atomic_save(weights, endpoints / f'{name}.pkl')
            else:
                (endpoints / f'{name}.pkl').unlink(missing_ok=True)
        if payload['completed_updates'] in (stop_after, payload['training_state']['contract']['max_episodes']):
            atomic_save({k: v for k, v in payload.items() if k != 'training_state'},
                        endpoints / 'final.pkl')
        write(case / 'selection.json', {'completed_updates': payload['completed_updates'],
              'history': state['history'], 'endpoints': {
                  name: {'update': torch.load(endpoints / f'{name}.pkl', map_location='cpu')['completed_updates'],
                         'sha256': sha(endpoints / f'{name}.pkl')}
                  for name in ENDPOINTS if (endpoints / f'{name}.pkl').exists()}})
        if payload['completed_updates'] == stop_after:
            stage = case / 'stages' / str(stop_after)
            (stage / 'endpoints').mkdir(parents=True, exist_ok=True)
            for name in ENDPOINTS:
                path = endpoints / f'{name}.pkl'
                if path.exists():
                    temporary = stage / 'endpoints' / f'{name}.pkl.tmp'
                    shutil.copyfile(path, temporary)
                    os.replace(temporary, stage / 'endpoints' / path.name)
            write(stage / 'selection.json', read(case / 'selection.json'))
        if run.simulation.exists():
            shutil.rmtree(run.simulation)
            run.simulation.mkdir()
        if (allow_pause and payload['completed_updates'] == stop_after
                and stop_after < payload['training_state']['contract']['max_episodes']):
            raise Pause()

    training.commit = commit
    if checkpoints:
        # Roll back uncommitted auxiliary logs together with optimizer/RNG state.
        if (case/'hybrid_losses.jsonl').exists():
            lines = (case/'hybrid_losses.jsonl').read_text().splitlines()
            (case/'hybrid_losses.jsonl').write_text(''.join(line+'\n' for line in lines[:saved['completed_updates']]))
        # Rebuild endpoint exports if interruption followed a successful commit.
        if stop_after is not None and saved['completed_updates'] > stop_after:
            raise ValueError('Requested stage precedes current checkpoint; use its archived report')
        commit(RunPaths(root, 'train', 'Unicorn'), saved, allow_pause=False)
        if saved['completed_updates'] == stop_after:
            return
    original_validate = training.run_validation

    def validate(*args, **kwargs):
        report = original_validate(*args, **kwargs)
        output = args[0].root / 'validation' / args[1] / 'simulation'
        if output.exists():
            shutil.rmtree(output)
        return report

    training.run_validation = validate
    from long_adapter import combine as long_combine
    driver.get_global_train_buffer = long_combine(driver.get_global_train_buffer)
    original_combine = driver.get_global_train_buffer

    def combine(jobs):
        buffers, metrics = original_combine(jobs)
        if not (case / 'first_rollout.json').exists():
            # Values, advantages and quantile targets intentionally differ by method.
            write(case / 'first_rollout.json', {'common_buffers_sha256': tensor_hash(
                (str(i), tensor) for i, tensor in enumerate(buffers[:8])),
                'worker_ids': sorted(job[2]['id'] for job in jobs),
                'training_reward': float(metrics[0]), 'shape': list(buffers[0].shape)})
        from adapt import pairing
        pairing(case, 'first_rollout.json', 'common_buffers_sha256')
        return buffers, metrics

    original_update = driver.calculate_gradients_ma_ppo
    updates_seen = [saved['completed_updates'] if checkpoints else 0]

    def update(network, device, experience_buffers, **kwargs):
        if not (case / 'initialization.json').exists():
            write(case / 'initialization.json', {'common_weights_sha256': fingerprint_initial(network)})
            # Preserve every RNG. This diagnostic never participates in optimization.
            rng = capture_rng()
            try:
                b = [v.to(device) for v in experience_buffers[:8]]
                with torch.no_grad():
                    probabilities = network(b[0], b[4], b[5], b[3], None, settings.TRAIN_PARAMS.NUM_META_AGENTS)[0]
                    logp = torch.distributions.Categorical(probabilities).log_prob(b[1])
                    ratio = (logp - b[2]).exp()
                write(case / 'frozen_policy_ratio.json', {
                    'mean_abs_ratio_minus_one': (ratio - 1).abs().mean().item(),
                    'outside_fixed_clip_fraction': ((ratio < .8) | (ratio > 1.2)).float().mean().item(),
                    'interpretation': 'Same weights, fresh latent noise and batched GRU replay; diagnostic only.'})
            finally:
                restore_rng(rng)
        from adapt import pairing
        pairing(case, 'initialization.json', 'common_weights_sha256')
        if os.environ.get('DISPPO_PAIRING_ONLY') == '1':
            write(case/'preflight.json', {'optimizer_updates': 0, 'captured_update': updates_seen[0]})
            print('[Pairing preflight] first rollout verified; ZERO PPO updates',flush=True)
            raise Pause()
        print(f'[PPO] update={updates_seen[0]+1} Actor+Critic epochs={settings.NETWORK_PARAMS.K_EPOCH} started', flush=True)
        started = time.monotonic()
        counts = {'Actor': 0, 'Critic': 0}
        def progress(phase):
            def before(module, inputs):
                counts[phase] += 1
                print(f'[PPO] update={updates_seen[0]+1} {phase} epoch={counts[phase]}/{settings.NETWORK_PARAMS.K_EPOCH}', flush=True)
            return before
        hooks = [network.actor_network.register_forward_pre_hook(progress('Actor')),
                 network.critic_network.register_forward_pre_hook(progress('Critic'))]
        try:
            result = original_update(network, device, experience_buffers, **kwargs)
        finally:
            for hook in hooks:
                hook.remove()
        updates_seen[0] += 1
        print(f'[PPO] update={updates_seen[0]} finished in {time.monotonic()-started:.1f}s', flush=True)
        return result

    init = ray.init
    with tempfile.TemporaryDirectory(prefix='cmp-ray-') as runtime:
        ray.init = lambda **kw: init(**{**kw, 'address': 'local', 'include_dashboard': False,
            'object_store_memory': 512 * 1024**2, '_temp_dir': runtime})
        try:
            training.train('Unicorn', driver.Unicorn, driver.Runner, combine, update,
                           driver.write_to_Tensorboard, str(root) if checkpoints else None)
        except Pause:
            print('[Comparison] paused at committed boundary', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--mode', choices=['train', 'evaluate', 'reference'], required=True)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--endpoint', choices=ENDPOINTS)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--stage', type=int)
    parser.add_argument('--split', choices=['validation','test'], default='validation')
    args = parser.parse_args()
    case = args.case.resolve()
    if args.mode == 'reference':
        evaluate(case, args.reference, reference=True)
    elif args.mode == 'train':
        train(case, read(args.reference / 'data/metrics.json'), args.stop_after)
    else:
        target = case / 'stages' / str(args.stage) if args.stage is not None else case
        evaluate(case, target / 'evaluation' / args.split / args.endpoint,
                 target / 'endpoints' / f'{args.endpoint}.pkl', split=args.split)


if __name__ == '__main__':
    main()

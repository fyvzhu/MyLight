"""Development traffic and common-data frozen-encoder probes (never final holdout)."""
import argparse
import copy
from pathlib import Path
import sys

from common import case_dir, digest, read_json, verify, write_json


def ridge(train_x, train_y, test_x, test_y):
    import numpy as np
    mean, std = train_x.mean(0), train_x.std(0)
    std = np.maximum(std, 1e-5)
    x = (train_x-mean)/std
    test = (test_x-mean)/std
    x = np.column_stack((x, np.ones(len(x))))
    test = np.column_stack((test, np.ones(len(test))))
    penalty = np.eye(x.shape[1])*1.0
    penalty[-1, -1] = 0
    weights = np.linalg.solve(x.T@x+penalty, x.T@train_y)
    residual = test@weights-test_y
    mse = np.mean(residual**2, 0)
    variance = np.var(test_y, 0)
    return dict(rmse=np.sqrt(mse).tolist(),
                r_squared=(1-mse/np.maximum(variance, 1e-12)).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--method', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--until', type=int, required=True)
    parser.add_argument('--kind', choices=('traffic', 'representation'), required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    protocol = verify(study)
    sys.path.insert(0, str(study/'source'))
    import numpy as np
    import torch
    from evaluation import seed_policy
    from evaluator_rl import Evaluator
    from model_io import checkpoint_schema, evaluation_model
    from run_paths import RunPaths
    from utils import set_env
    from mechanism import selected_mu

    torch.set_num_threads(1)
    case = case_dir(study, args.method, args.seed)
    stage = case/'stages'/str(args.until)
    checkpoint = stage/'best_att.pkl'
    if not checkpoint.exists():
        raise FileNotFoundError('No valid best-ATT model at this budget')
    output = stage / f'{args.kind}.json'
    identity = dict(checkpoint_sha256=digest(checkpoint), stage=args.until, training_seed=args.seed)
    if output.exists():
        if read_json(output)['identity'] != identity:
            raise ValueError('Probe cache belongs to another checkpoint')
        print(f'[Cached] {output}', flush=True)
        return

    def episode(weights, folder, traffic_seed, policy_seed, collect=False):
        folder.mkdir(parents=True, exist_ok=True)
        run = RunPaths(folder, 'evaluate', 'Unicorn')
        run.data.mkdir(exist_ok=True)
        run.simulation.mkdir(exist_ok=True)
        env = set_env(0, run, test=True, network='grid_network_5_5',
                      schema=checkpoint_schema(weights, 'Unicorn'))
        env.max_test_step = 600 if protocol['smoke'] else 3600
        model = evaluation_model(env, 'Unicorn', weights)
        evaluator = Evaluator(env, model, run)
        evaluator.load_model(str(weights))
        captured, rows = {}, []
        hook = None
        if collect:
            def before(module, inputs):
                obs, phase, attrs, mask = inputs[:4]
                captured.update(obs=obs.detach().cpu().numpy(), phase=phase.detach().cpu().numpy(),
                                attrs=attrs.detach().cpu().numpy(), mask=mask.detach().cpu().numpy())
            hook = model.actor_network.register_forward_pre_hook(before)
            original = env.step
            def step(action):
                actions = np.array([action[tls] for tls in env.rl_tls_list], dtype=np.int64)
                result = original(action)
                next_obs = np.array([result[0][tls] for tls in env.rl_tls_list], dtype=np.float32)
                rows.append({**captured, 'actions': actions, 'next_obs': next_obs})
                return result
            env.step = step
        # Reset BOTH stochastic Actor streams before EACH episode, after model
        # construction. Same pairing for every method; different from legacy
        # continuous-policy-seed evaluation, so never mix their aggregates.
        seed_policy(policy_seed)
        print(f'[Development] traffic={traffic_seed} policy={policy_seed} collection={collect}', flush=True)
        try:
            evaluator.evaluate(0, traffic_seed)
            evaluator.output_eval_data()
        finally:
            if hook is not None:
                hook.remove()
        row = dict(evaluator.metrics.episodes[-1], policy_seed=policy_seed)
        return row, {key: np.stack([r[key] for r in rows]) for key in rows[0]} if rows else None

    if args.kind == 'traffic':
        results = []
        for traffic in protocol['development_seeds']:
            for policy in protocol['development_policy_seeds']:
                trial = stage/'development'/f'traffic_{traffic}_policy_{policy}'
                marker = trial/'result.json'
                if marker.exists():
                    result = read_json(marker)
                    if result['identity'] != identity:
                        raise ValueError('Stale development evaluation')
                    row = result['episode']
                else:
                    row, _ = episode(checkpoint, trial, traffic, policy)
                    write_json(marker, dict(identity=identity, episode=row))
                results.append(row)
        metrics = ('ATT', 'AWT', 'AQL', 'Queue Length', 'Trip Completion Rate', 'completed_vehicles')
        aggregate = {}
        for name in metrics:
            valid = [r[name] for r in results if r[name] is not None and r['completed_vehicles'] > 0]
            aggregate[name] = dict(mean=float(np.mean(valid)) if valid else None,
                                   std=float(np.std(valid)) if valid else None,
                                   valid_episodes=len(valid))
        write_json(output, dict(identity=identity, episodes=results, aggregate=aggregate,
                               protocol='reset policy RNG per episode; development, not final test'))
    else:
        baseline = case_dir(study, 'baseline', args.seed)/'stages'/str(args.until)/'best_att.pkl'
        if not baseline.exists():
            raise ValueError('Common representation data requires same-budget baseline')
        common = study/'common_data'/f'seed_{args.seed}_stage_{args.until}'
        common.mkdir(parents=True, exist_ok=True)
        baseline_hash = digest(baseline)
        data = []
        for index, traffic in enumerate(protocol['representation_seeds']):
            target = common/f'episode_{traffic}.npz'
            metadata = common/f'episode_{traffic}.json'
            if not target.exists() or not metadata.exists():
                _, values = episode(baseline, common/f'collection_{traffic}', traffic, 20261+index, True)
                if len(values['obs']) < 5:
                    raise ValueError('Representation episode too short')
                temp = target.with_suffix('.tmp')
                with temp.open('wb') as stream:
                    np.savez_compressed(stream, **values)
                temp.replace(target)
                write_json(metadata, dict(baseline_sha256=baseline_hash, dataset_sha256=digest(target)))
            meta = read_json(metadata)
            if meta['baseline_sha256'] != baseline_hash or meta['dataset_sha256'] != digest(target):
                raise ValueError('Common-data identity mismatch')
            with np.load(target) as stored:
                data.append({k: stored[k] for k in stored.files})
        # Train/test split is by complete traffic episode, NEVER random time rows.
        # All encoders see exactly the same baseline-collected observations/actions.
        saved = torch.load(checkpoint, map_location='cpu')
        from models.Unicorn import Unicorn
        schema = saved['schema']
        model = Unicorn(schema['input_dim'], data[0]['obs'].shape[1], schema['int_vec_dim'],
                        2e-4, 2e-4, ppo_variant='unicorn')
        model.load_state_dict(saved['model_state_dict'])
        actor = model.actor_network.eval()
        from diagnostics import traffic_probes, sensitivity
        from support import validate_episode
        for values in data:
            validate_episode(values)
        write_json(output, dict(identity=identity, baseline_data_sha256=baseline_hash,
            split='whole episode: first train, second test; common baseline-policy data',
            probes=traffic_probes(actor,data), sensitivity=sensitivity(actor,data),
            label_contract='per-movement normalized detector proxies; not unique counts or confirmed spillback'))
    print(f'[Probe complete] {output}', flush=True)


if __name__ == '__main__':
    main()

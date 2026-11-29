"""Resumable CPU on-policy evaluation; extend for returns, score the 3600s prefix."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time


def execute_arm(study, until, method):
    p = json.loads((study/'protocol.json').read_text())
    source = study/'source'
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(study/'risk_runtime'))
    case = study/'cases'/f'{method}_seed_0'
    config = json.loads((case/'config.json').read_text())
    experiment = json.loads((case/'experiment.json').read_text())
    os.environ['UNICORN_SETTINGS_JSON'] = json.dumps(config)
    os.environ['UNICORN_EXPERIMENT_CASE'] = json.dumps(experiment)
    os.nice(10)
    import numpy as np
    import torch
    import ray
    from common import digest, read, sha, write
    from evaluator_rl import Evaluator
    from model_io import checkpoint_schema, evaluation_model
    from run_paths import RunPaths
    from utils import set_env
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not ray.is_initialized() and not torch.cuda.is_initialized()
    spec = importlib.util.spec_from_file_location('_cost_risk_worker', study/'risk_runtime/worker.py')
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    checkpoint = case/'stages'/str(until)/'endpoints/best_att.pkl'
    if not checkpoint.exists():
        raise ValueError(f'{method} has no selected ATT model at stage {until}')
    identity = digest({'protocol':sha(study/'protocol.json'), 'method':method,
                       'until':until, 'checkpoint':sha(checkpoint), 'rng':'legacy_joint_per_episode'})
    out = study/'stages'/str(until)/'probes'/method
    out.mkdir(parents=True, exist_ok=True)
    run = RunPaths((out/'workspace').resolve(), 'evaluate', 'Unicorn')
    run.data.mkdir(parents=True, exist_ok=True)
    run.simulation.mkdir(exist_ok=True)
    env = set_env(0, run, test=True, network='grid_network_5_5', schema=checkpoint_schema(checkpoint,'Unicorn'))
    evaluator = Evaluator(env, evaluation_model(env,'Unicorn',checkpoint), run)
    evaluator.load_model(checkpoint, validation=True)
    weights = {k:v.clone() for k,v in evaluator.local_network.state_dict().items()}
    pairs = [('screening', t, a) for t in p['screen_seeds'] for a in p['screen_policy_seeds']]
    pairs += [('known_failure', t, a) for t in p['known_failure_seeds'] for a in p['known_failure_policy_seeds']]
    try:
        for i, (split, traffic, policy) in enumerate(pairs, 1):
            path = out/f'{split}_{traffic}_{policy}.json'
            archive = path.with_suffix('.npz')
            if path.exists():
                value = read(path)
                if value['identity'] != identity or value['arrays_sha256'] != sha(archive) or value['status'] != 'passed':
                    raise ValueError('Invalid cached trajectory')
                print(f'[Cached probe] {method} {i}/{len(pairs)} traffic={traffic} policy={policy}', flush=True)
                continue
            print(f'[Probe] {method} {i}/{len(pairs)} split={split} traffic={traffic} policy={policy}', flush=True)
            start = time.monotonic()
            job = {'observation_seconds':p['seconds'], 'horizons':experiment['cost_horizons'],
                   'critic_seed':590001, 'action_seed':policy, 'latent_seed':policy,
                   'rng_mode':'legacy_joint', 'traffic_seed':traffic,
                   'label':f'{method}_{traffic}_{policy}'}
            # Passive forward hooks only: no extra Critic forward or random draw.
            from cost_adapter import pooled_features, future_targets
            phases, cost_predictions = [], []
            critic = evaluator.local_network.critic_network
            def phase_hook(module, inputs, output):
                phases.append(output)
            def critic_hook(module, inputs, output):
                shape = output[0].shape[:2]
                mask = inputs[3].reshape(*shape, -1)
                with torch.no_grad():
                    pooled = pooled_features(phases.pop(), mask, 1)
                    cost_predictions.append(module.cost_head(pooled)[0,0].cpu().numpy().copy())
            hooks = [critic.value_layer[1].register_forward_hook(phase_hook),
                     critic.register_forward_hook(critic_hook)]
            try:
                value, arrays = worker.collect(evaluator, job)
            finally:
                for hook in hooks:
                    hook.remove()
            predicted = np.asarray(cost_predictions, dtype=float)
            target, valid = future_targets(arrays['demand_cost'], env.sumo_steps_green_phase,
                                          env.tls_all_agent_space, experiment['cost_horizons'])
            target, valid = target[:len(predicted),0], valid[:len(predicted),0]
            if predicted.shape!=target.shape or not valid.all() or not np.isfinite(predicted).all():
                raise ValueError('Incomplete or invalid cost prediction diagnostic')
            predicted_vehicles = np.expm1(np.clip(predicted,0,20))*env.tls_all_agent_space
            target_vehicles = np.expm1(target.astype(float))*env.tls_all_agent_space
            value['cost_prediction'] = {
                'head_trained':bool(critic.cost_calibrated),
                'coefficient':float(critic.cost_coefficient),
                'predictions_clipped_for_inverse_transform':int(((predicted<0)|(predicted>20)).sum()),
                'note':'Dormant control heads are architecture controls, not learned cost predictors.',
                'horizons':{str(h):{'rmse_log1p':float(np.mean((predicted[:,j]-target[:,j])**2)**.5),
                    'rmse_vehicles':float(np.mean((predicted_vehicles[:,j]-target_vehicles[:,j])**2)**.5),
                    'mean_prediction_bias_vehicles':float(np.mean(predicted_vehicles[:,j]-target_vehicles[:,j]))}
                    for j,h in enumerate(experiment['cost_horizons'])}}
            arrays.update(cost_predictions_log1p=predicted, cost_targets_log1p=target)
            if not all(torch.equal(v, weights[k]) for k,v in evaluator.local_network.state_dict().items()):
                raise ValueError('Diagnostic changed model weights/buffers')
            temp = archive.with_name(archive.name+'.tmp')
            with temp.open('wb') as stream:
                np.savez_compressed(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, archive)
            value.update(status='passed', identity=identity, method=method, split=split,
                         traffic_seed=traffic, policy_seed=policy, selected_update=int(torch.load(checkpoint,map_location='cpu')['completed_updates']),
                         checkpoint_sha256=sha(checkpoint), arrays_sha256=sha(archive),
                         optimizer_updates=0, wall_seconds=time.monotonic()-start)
            write(path, value)
            print(f'[Saved probe] {method} ATT={value["metrics_at_observation_end"]["ATT"]:.3f} completed={value["metrics_at_observation_end"]["completed_vehicles"]}', flush=True)
    finally:
        if env.simulator.isLoaded():
            env.simulator.close()
        shutil.rmtree(run.simulation, ignore_errors=True)
        for csv in run.data.glob('*.csv'):
            csv.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--until', type=int, required=True)
    parser.add_argument('--method', choices=['baseline','disppo','disppo_cost_aux'])
    args = parser.parse_args()
    study = args.study.resolve()
    if args.method:
        with (study/'stages'/str(args.until)/f'{args.method}_probe.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            execute_arm(study, args.until, args.method)
    else:
        # Separate interpreters prevent cached parameters from leaking across arms.
        sys.path.insert(0, str(study/'source'))
        from suite_common import stream_process
        folder = study/'stages'/str(args.until)
        folder.mkdir(parents=True, exist_ok=True)
        for method in ('baseline','disppo','disppo_cost_aux'):
            stream_process([sys.executable,'-B','-u',str(Path(__file__).resolve()), '--study',str(study),
                            '--until',str(args.until),'--method',method],
                           cwd=study, env=dict(os.environ), log=folder/f'{method}_probe.log')


if __name__ == '__main__':
    main()

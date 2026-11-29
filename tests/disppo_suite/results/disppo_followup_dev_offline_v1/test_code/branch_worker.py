"""Replay a verified legacy prefix, then resample ONLY future policy randomness."""
import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import time

from stage_common import digest, read, sha, write


def clone_inputs(inputs):
    return tuple(x.detach().cpu().clone() if hasattr(x, 'detach') else x for x in inputs)


def array_fingerprint(named):
    import hashlib
    import numpy as np
    h = hashlib.sha256()
    for name, x in named:
        h.update(name.encode())
        if x is None:
            h.update(b'None')
        else:
            a = np.ascontiguousarray(x)
            h.update(str(a.dtype).encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    return h.hexdigest()


def make_observer(legacy, job, captures):
    import torch
    from randomness import LatentStream

    class AnchorObservation(legacy.Observation):
        def install(self):
            super().install()
            self.actor_context = None
            self.anchor_actor = self.anchor_critic = None
            self.switches = 0
            self.actor_series, self.observation_series = [], []
            self.switch_hook = self.network.register_forward_pre_hook(self.switch)
            self.critic_hook = self.network.critic_network.register_forward_pre_hook(self.critic_input)
            self.decoder_hook = self.network.actor_network.decoder.register_forward_hook(self.actor_features)

        def switch(self, module, inputs):
            self.current_mask = inputs[3].detach()
            if job['replicate'] == 0:
                state = inputs[0].detach().reshape(len(self.env.tls_list), -1)
                self.observation_series.append(torch.cat((state.mean(0), state.std(0, unbiased=False))).cpu().numpy())
            if self.env.sumo_step != job['anchor_seconds']:
                return
            if self.switches:
                raise RuntimeError('Anchor reached twice')
            self.switches += 1
            self.anchor_actor = clone_inputs(inputs)
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(job['future_action_seed']).get_state())
            self.actor_context = LatentStream(job['future_latent_seed']).wrap(self.network.actor_network)
            self.actor_context.__enter__()
            print(f'[Branch] identical history reached t={self.env.sumo_step}; '
                  f'future latent={job["future_latent_seed"]} action={job["future_action_seed"]}', flush=True)

        def actor_features(self, module, inputs, output):
            if job['replicate'] != 0:
                return
            agents = len(self.env.tls_list)
            mask = self.current_mask.bool().reshape(agents, -1)
            x = output.detach().reshape(agents, mask.shape[-1], -1)
            pooled = x.masked_fill(mask[..., None], 0).sum(1) / (~mask).sum(1)[:, None]
            self.actor_series.append(torch.cat((pooled.mean(0), pooled.std(0, unbiased=False))).cpu().numpy())

        def critic_input(self, module, inputs):
            if self.env.sumo_step == job['anchor_seconds']:
                self.anchor_critic = clone_inputs(inputs)

        def finish(self):
            self.switch_hook.remove()
            self.critic_hook.remove()
            self.decoder_hook.remove()
            if self.actor_context is not None:
                self.actor_context.__exit__(None, None, None)
            super().finish()
            if self.switches != 1 or self.anchor_actor is None or self.anchor_critic is None:
                raise RuntimeError('Anchor snapshots missing')
            captures['actor'] = self.anchor_actor
            captures['critic'] = self.anchor_critic
            captures['actor_series'] = self.actor_series
            captures['observation_series'] = self.observation_series

    return AnchorObservation


def branch(evaluator, legacy, job):
    import numpy as np
    import torch
    from parameters import NETWORK_PARAMS
    captures = {}
    legacy.Observation = make_observer(legacy, job, captures)
    # collect() remains the tested native evaluator, including GRU and SUMO boundary handling.
    collect_job = {**job, 'observation_seconds': job['anchor_seconds'] + 15,
                   'action_seed': job['prefix_policy_seed'], 'latent_seed': job['prefix_policy_seed'],
                   'rng_mode': 'legacy_joint', 'horizons': job['horizons']}
    _, a = legacy.collect(evaluator, collect_job)
    idx = job['anchor_seconds'] // 15
    original = Path(job['reference']) / 'trials' / f"{job['method']}_{job['traffic_seed']}_{job['prefix_policy_seed']}_{job['prefix_policy_seed']}_legacy.npz"
    with np.load(original) as prior:
        for name in ('actions', 'rewards', 'full_queue', 'downstream_occupancy', 'unfinished_start'):
            np.testing.assert_array_equal(a[name][:idx], prior[name][:idx])
        for name in ('full_queue', 'downstream_occupancy', 'unfinished_start'):
            np.testing.assert_array_equal(a[name][idx], prior[name][idx])
    atoms = []
    critic_feature = None
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        for draw in range(job['critic_draws']):
            torch.manual_seed(590001 + draw)
            result = evaluator.local_network.forward_v(*captures['critic'], return_features=True)
            atoms.append(result[0][0].cpu().numpy().copy())
            current = result[-1].detach().cpu().clone()
            if critic_feature is not None:
                torch.testing.assert_close(current, critic_feature, rtol=0, atol=0)
            critic_feature = current
        torch.manual_seed(590999)
        actor_feature = evaluator.local_network(*captures['actor'], return_features=True)[-1]
    agents = len(evaluator.env.tls_list)
    mask = captures['actor'][3].bool().reshape(agents, -1)
    def pool(x):
        x = x.reshape(agents, mask.shape[-1], -1)
        return (x.masked_fill(mask[..., None], 0).sum(1) / (~mask).sum(1)[:, None]).cpu().numpy()
    prefix_fields = [(f'actor_input_{i}', None if x is None else x.numpy()) for i, x in enumerate(captures['actor'])]
    prefix_fields += [('critic_h', None if captures['critic'][4] is None else captures['critic'][4].numpy()),
                      ('actions', a['actions'][:idx]), ('rewards', a['rewards'][:idx])]
    arrays = {'q_atoms': np.asarray(atoms), 'actor_embedding': pool(actor_feature),
              'critic_embedding': pool(critic_feature), 'actor_observation': captures['actor'][0].numpy(),
              'actor_hidden': captures['actor'][4].numpy(),
              'anchor_full_queue': a['full_queue'][idx],
              'anchor_downstream': a['downstream_occupancy'][idx],
              'anchor_physical': np.array([job['anchor_seconds'], a['unfinished_start'][idx],
                  a['second_counters'][job['anchor_seconds']-1, 3], a['full_queue'][idx].mean(),
                  a['downstream_occupancy'][idx].mean()]),
              'future_rewards': a['rewards'][idx:idx+max(job['horizons'])],
              'future_actions': a['actions'][idx:idx+max(job['horizons'])],
              'future_demand_cost': a['demand_cost'][idx:idx+max(job['horizons'])]}
    references = {}
    for h in job['horizons']:
        returns = sum(NETWORK_PARAMS.GAMMA**k * a['rewards'][idx+k] for k in range(h))
        arrays[f'return_{h}'] = returns
        references[str(h)] = {'mean_network_reward_return': float(returns.mean()),
                               'future_mean_outstanding_vehicles': float(a['demand_cost'][idx:idx+h].sum()/(15*h)),
                               'discounted_omitted_tail_mass': NETWORK_PARAMS.GAMMA**h}
    if job['replicate'] == 0:
        from offline import causal_features
        n = len(a['quantiles'])
        features = causal_features(a)
        arrays.update(actor_feature_series=np.asarray(captures['actor_series'])[:n],
                      observation_feature_series=np.asarray(captures['observation_series'])[:n],
                      quantile_feature_series=features['quantiles'], physical_feature_series=features['physical'])
        for h in job['horizons']:
            arrays[f'cost_target_series_{h}'] = np.array([a['demand_cost'][i:i+h].sum()/(15*h) for i in range(n)])
    result = {'prefix_matches_original_actions_rewards_and_physical_states': True,
              'prefix_fingerprint': array_fingerprint(prefix_fields),
              'actor_embedding_sha256': array_fingerprint([('embedding', arrays['actor_embedding'])]),
              'reference': references,
              'prediction_mean_network_return': float(arrays['q_atoms'].mean()),
              'critic_latent_std_network_mean': float(arrays['q_atoms'].mean((1, 2)).std()),
              'prefix_policy_seed': job['prefix_policy_seed'], 'actual_simulation_end': job['anchor_seconds']+15+max(job['horizons'])*15,
              'tls_order': list(evaluator.env.tls_list),
              'limits': ['Traffic generation and simulator seed remain fixed; variation isolates future policy randomness, not all environment uncertainty.',
                         'Current neighbor actions are sampled per branch; Critic predictions condition on that branch\'s executed neighbors.',
                         'Across models, prefixes lead to different states; this is not a same-state cross-model Critic contest.',
                         'Finite returns are samples, not exact continuing-value targets.']}
    return result, arrays


def execute(job):
    os.nice(10)
    output = Path(job['output'])
    sys.path.insert(0, str(output / 'source'))
    sys.path.insert(0, str(output / 'risk_runtime'))
    import numpy as np
    import torch
    import ray
    from evaluator_rl import Evaluator
    from model_io import checkpoint_schema, evaluation_model
    from run_paths import RunPaths
    from utils import set_env
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available() and not ray.is_initialized()
    spec = importlib.util.spec_from_file_location('_frozen_risk_worker', output / 'risk_runtime/worker.py')
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    original_observer = legacy.Observation
    checkpoint = output / 'inputs' / (job['method'] + '.pkl')
    run = RunPaths((output / 'workspace' / job['method']).resolve(), 'evaluate', 'Unicorn')
    run.data.mkdir(parents=True, exist_ok=True)
    run.simulation.mkdir(exist_ok=True)
    env = set_env(0, run, test=True, network='grid_network_5_5', schema=checkpoint_schema(checkpoint, 'Unicorn'))
    evaluator = Evaluator(env, evaluation_model(env, 'Unicorn', checkpoint), run)
    evaluator.load_model(checkpoint, validation=True)
    initial = {k: v.clone() for k, v in evaluator.local_network.state_dict().items()}
    try:
        for index, case in enumerate(job['cases'], 1):
            name = f"{job['method']}_{case['traffic_seed']}_{case['anchor_seconds']}_{case['replicate']:02d}"
            path = output / 'branches' / (name + '.json')
            archive = path.with_suffix('.npz')
            if path.exists():
                cached = read(path)
                if (cached['identity'] != job['identity'] or cached['case'] != case
                        or cached['arrays_sha256'] != sha(archive) or cached['status'] != 'passed'
                        or cached['optimizer_updates'] != 0 or not cached['weights_unchanged']):
                    raise ValueError('Branch cache changed')
                print(f'[Cached] {index}/{len(job["cases"])} {name}', flush=True)
                continue
            print(f'[Continuation] {index}/{len(job["cases"])} {name}', flush=True)
            began = time.monotonic()
            legacy.Observation = original_observer
            value, arrays = branch(evaluator, legacy, {**job, **case, 'label': name})
            assert all(torch.equal(v, initial[k]) for k, v in evaluator.local_network.state_dict().items())
            assert not ray.is_initialized() and not torch.cuda.is_initialized()
            archive.parent.mkdir(exist_ok=True)
            temporary = archive.with_name(archive.name + '.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, archive)
            value.update(status='passed', identity=job['identity'], case=case, method=job['method'],
                         arrays_sha256=sha(archive), optimizer_updates=0, weights_unchanged=True,
                         ray_started=False, cuda_initialized=False, wall_seconds=time.monotonic()-began)
            write(path, value)
            shutil.rmtree(run.simulation)
            run.simulation.mkdir()
            print(f'[Saved] {name} ({value["wall_seconds"]:.1f}s)', flush=True)
    finally:
        if env.simulator.isLoaded():
            env.simulator.close()
        shutil.rmtree(run.simulation, ignore_errors=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    job = read(parser.parse_args().job)
    with (Path(job['output']) / (job['method'] + '_worker.lock')).open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(job)

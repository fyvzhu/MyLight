"""One low-priority CPU process, no Ray cluster and no optimizer updates."""
import argparse
from contextlib import nullcontext
import fcntl
import os
from pathlib import Path
import shutil
import sys
import time
import xml.etree.ElementTree as ET

from common import digest, read, sha, write
from randomness import LatentStream


class Observation:
    def __init__(self, evaluator, job, measure):
        self.evaluator, self.env, self.network = evaluator, evaluator.env, evaluator.local_network
        self.job, self.measure = job, measure
        self.actions, self.rewards, self.policies, self.quantiles = [], [], [], []
        self.full_queue, self.downstream, self.unfinished, self.demand_cost = [], [], [], []
        self.second_rows, self.departed, self.arrived, self.teleports = [], 0, 0, 0
        self.pending = 0
        self.critic_h = None
        self.inputs = None
        self.critic_rng = LatentStream(job['critic_seed'])
        self.original_step, self.original_second = self.env.step, self.env.step_a_sumo_step

    def capture(self, module, inputs, output):
        self.inputs = inputs[:4]
        self.policies.append(output[0].detach().cpu().numpy().reshape(len(self.env.tls_list), -1).copy())

    def second(self):
        result = self.original_second()
        sim, env = self.env.simulator, self.env
        self.departed += int(sim.simulation.getDepartedNumber())
        self.arrived += int(sim.simulation.getArrivedNumber())
        self.teleports += int(sim.simulation.getStartingTeleportNumber())
        self.pending = len(sim.simulation.getPendingVehicles())
        outstanding = self.departed - self.arrived + self.pending
        self.interval_cost += outstanding
        self.second_rows.append([env.sumo_step, self.departed, self.arrived, self.pending,
                                 outstanding, self.teleports])
        return result

    def step(self, action):
        import numpy as np
        import torch
        env = self.env
        self.actions.append([int(action[t]) for t in env.tls_list])
        if self.measure:
            queues, occupancies = [], []
            for tls in env.tls_list:
                light = env.tls_dict[tls]
                queues.append(sum(env.simulator.lane.getLastStepHaltingNumber(lane)
                                  for lane in sorted(set(light.incoming_lane_list))))
                occupancies.append(float(np.mean([env.simulator.lane.getLastStepOccupancy(lane)
                                                  for lane in sorted(set(light.outgoing_lane_list))])))
            self.full_queue.append(queues)
            self.downstream.append(occupancies)
            # At t=0 no vehicles have departed; thereafter counters cover all preceding seconds.
            self.unfinished.append(self.departed - self.arrived + self.pending)
            if env.sumo_step < self.job['observation_seconds']:
                neighbor = torch.as_tensor(list(env.get_neighbor_actions(action).values()), dtype=torch.float32)
                with torch.no_grad(), self.critic_rng.enter():
                    q, self.critic_h, *_ = self.network.forward_v(*self.inputs, self.critic_h, neighbor, 1)
                self.quantiles.append(q[0].cpu().numpy().copy())
        self.interval_cost = 0
        result = self.original_step(action)
        self.rewards.append([float(result[1][tls]) for tls in env.tls_list])
        if self.measure:
            self.demand_cost.append(self.interval_cost)
        if env.sumo_step % 300 == 0 or result[2]:
            print(f'[Progress] {self.job["label"]} simulation={env.sumo_step}/{env.max_test_step}s '
                  f'decisions={len(self.actions)}', flush=True)
        return result

    def install(self):
        self.hook = self.network.register_forward_hook(self.capture)
        self.env.step = self.step
        if self.measure:
            self.env.step_a_sumo_step = self.second

    def finish(self):
        self.hook.remove()
        self.env.step, self.env.step_a_sumo_step = self.original_step, self.original_second


def collect(evaluator, job, measure=True):
    import numpy as np
    from evaluation import seed_policy
    from evaluation_metrics import summarize_episode
    seed_policy(job['action_seed'])
    env = evaluator.env
    env.trip_data.clear()
    env.traffic_data.clear()
    evaluator.metrics.episodes.clear()
    env.max_test_step = job['observation_seconds'] + max(job['horizons']) * env.sumo_steps_green_phase
    trace = Observation(evaluator, job, measure)
    trace.install()
    try:
        context = (nullcontext() if job.get('rng_mode') == 'legacy_joint'
                   else LatentStream(job['latent_seed']).wrap(evaluator.local_network.actor_network))
        with context:
            evaluator.evaluate(0, job['traffic_seed'])
    finally:
        trace.finish()
    cut = job['observation_seconds']
    # SUMO reports an arrival timestamp t in the simulationStep ending at t+1.
    # Thus the prefix ending at cut includes arrival < cut, not arrival <= cut.
    prefix = summarize_episode([r for r in env.traffic_data if float(r['time_sec']) <= cut],
                               [r for r in env.trip_data if 0 <= float(r['arrival_sec']) < cut], 0, job['traffic_seed'])
    stat = ET.parse(env.statistic_output_file_path).getroot().find('vehicles')
    result = {'metrics_at_observation_end': prefix, 'continuation_metrics': evaluator.metrics.episodes[-1],
              'sumo_statistics_at_continuation_end': dict(stat.attrib) if stat is not None else None,
              'ATT_note': 'Completed trips only. Zero-completion ATT=0 is invalid for performance ranking.',
              'decision_count': len(trace.actions)}
    arrays = {'actions': np.asarray(trace.actions), 'rewards': np.asarray(trace.rewards),
              'policies': np.asarray(trace.policies)}
    if measure:
        arrays.update(quantiles=np.asarray(trace.quantiles), full_queue=np.asarray(trace.full_queue),
                      downstream_occupancy=np.asarray(trace.downstream), unfinished_start=np.asarray(trace.unfinished),
                      demand_cost=np.asarray(trace.demand_cost), second_counters=np.asarray(trace.second_rows))
        counters = arrays['second_counters'][cut - 1]
        result['counters_at_observation_end'] = dict(zip(
            ('second', 'departed', 'arrived', 'pending', 'uncompleted_including_pending', 'teleports'),
            map(int, counters)))
        result['uncompleted_vehicle_seconds'] = float(arrays['second_counters'][:cut, 4].sum())
        result['cost_note'] = ('Per-second (cumulative departures - cumulative arrivals + pending vehicles). '
                               'Includes temporarily teleported inserted vehicles; does not equate lane vehicle IDs with all unfinished demand.')
        from diagnostics import analyse
        from parameters import NETWORK_PARAMS
        result['critic'] = analyse(arrays, cut, job['horizons'], NETWORK_PARAMS.GAMMA, env.sumo_steps_green_phase)
    return result, arrays


def check_prefix(evaluator, job):
    """Real SUMO checks: passive probes, separate RNGs, deterministic replay and continuation."""
    import numpy as np
    a, x = collect(evaluator, job, True)
    b, y = collect(evaluator, job, False)
    c, z = collect(evaluator, job, True)
    for key in ('actions', 'rewards', 'policies'):
        np.testing.assert_array_equal(x[key], y[key])
        np.testing.assert_array_equal(x[key], z[key])
    assert a == c and a['metrics_at_observation_end'] == b['metrics_at_observation_end']
    # Changing only the simulator's final cutoff must not change the observed prefix.
    shorter = {**job, 'observation_seconds': job['observation_seconds'] - 15 * max(job['horizons'])}
    _, short_arrays = collect(evaluator, shorter, False)
    n = job['observation_seconds'] // 15
    for key in ('actions', 'rewards', 'policies'):
        np.testing.assert_array_equal(x[key][:n], short_arrays[key][:n])
    return {'passive_probe_actions_rewards_probabilities_exact': True,
            'repeat_replay_exact': True, 'extended_horizon_prefix_exact': True,
            'observation_seconds': job['observation_seconds'], 'actor_updates': 0, 'critic_updates': 0}


def execute(job):
    os.nice(10)
    output = Path(job['output'])
    source = output / 'source'
    sys.path.insert(0, str(source))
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
    checkpoint = output / 'inputs' / (job['method'] + '.pkl')
    run = RunPaths((output / 'workspace' / job['method']).resolve(), 'evaluate', 'Unicorn')
    run.data.mkdir(parents=True, exist_ok=True)
    run.simulation.mkdir(exist_ok=True)
    env = set_env(0, run, test=True, network='grid_network_5_5', schema=checkpoint_schema(checkpoint, 'Unicorn'))
    evaluator = Evaluator(env, evaluation_model(env, 'Unicorn', checkpoint), run)
    saved = evaluator.load_model(checkpoint, validation=True)
    initial = {k: v.clone() for k, v in evaluator.local_network.state_dict().items()}
    assert saved.get('ppo', {}).get('variant', 'unicorn') == ('disppo' if job['method'] == 'disppo' else 'unicorn')
    identity = job['identity']
    try:
        for index, case in enumerate(job['cases'], 1):
            stem = f"{job['method']}_{case['traffic_seed']}_{case['latent_seed']}_{case['action_seed']}"
            if case.get('rng_mode') == 'legacy_joint':
                stem += '_legacy'
            path, archive = output / 'trials' / (stem + '.json'), output / 'trials' / (stem + '.npz')
            if path.exists():
                value = read(path)
                if value['identity'] != identity or value['case'] != case or sha(archive) != value['arrays_sha256']:
                    raise ValueError('Cached trial identity or array checksum changed')
                print(f'[Cached] {index}/{len(job["cases"])} {stem}', flush=True)
                continue
            print(f'[Trial] {index}/{len(job["cases"])} {stem}', flush=True)
            started = time.monotonic()
            current = {**job, **case, 'label': stem}
            if job.get('selfcheck'):
                value, arrays = {'selfcheck': check_prefix(evaluator, current)}, {}
            else:
                value, arrays = collect(evaluator, current)
                if case.get('rng_mode') == 'legacy_joint':
                    old_path = (Path(job['legacy_reference_root']) / job['method'] /
                                f"trial_{case['traffic_seed']}_{case['action_seed']}.json")
                    value['legacy_replay_matches_existing_metrics'] = None
                    if old_path.exists() and job['observation_seconds'] == 3600:
                        old = read(old_path)
                        if old['identity']['checkpoint_sha256'] != job['checkpoint_sha256']:
                            raise ValueError('Legacy reference checkpoint mismatch')
                        for key in ('ATT', 'AWT', 'AQL', 'Queue Length', 'completed_vehicles'):
                            np.testing.assert_allclose(value['metrics_at_observation_end'][key],
                                                       old['metrics'][key], rtol=0, atol=1e-10)
                        value['legacy_replay_matches_existing_metrics'] = True
            if not all(torch.equal(v, initial[k]) for k, v in evaluator.local_network.state_dict().items()):
                raise RuntimeError('Evaluation changed model tensors')
            assert not torch.cuda.is_initialized() and not ray.is_initialized()
            archive.parent.mkdir(exist_ok=True)
            temp = archive.with_name(archive.name + '.tmp')
            with temp.open('wb') as stream:
                np.savez_compressed(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, archive)
            value.update(status='passed', identity=identity, case=case, method=job['method'],
                         checkpoint_sha256=sha(checkpoint), arrays_sha256=sha(archive),
                         wall_seconds=time.monotonic() - started, model_tensors_unchanged=True,
                         ray_cluster_started=False, cuda_initialized=False, optimizer_updates=0)
            write(path, value)
            print(f'[Saved] {stem} {value["wall_seconds"]:.1f}s', flush=True)
            # Only this worker's regenerable simulator files; compact diagnostics remain.
            shutil.rmtree(run.simulation)
            run.simulation.mkdir()
        if sha(checkpoint) != job['checkpoint_sha256']:
            raise ValueError('Input checkpoint changed')
    finally:
        if env.simulator.isLoaded():
            env.simulator.close()
        shutil.rmtree(run.simulation, ignore_errors=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    job = read(args.job)
    with (Path(job['output']) / (job['method'] + '_worker.lock')).open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(job)

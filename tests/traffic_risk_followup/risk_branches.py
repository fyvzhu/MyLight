"""Frozen-policy conditional short branches; zero PPO and no XML restore.

Linux libsumo process forks preserve native loader/router/RNG state. Six policy
noise repetitions cannot establish a reliable tail or a learned policy gain.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import signal
import time
import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (910001, 910002, 910003, 910004)
HORIZONS = (60, 120)
spec = importlib.util.spec_from_file_location('followup_branch_math', HERE / 'risk_math.py')
MATH = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MATH)


def owned(path):
    path = Path(path).resolve()
    root = (HERE / 'results').resolve()
    if not root.is_relative_to(HERE) or not path.is_relative_to(root) or path == root:
        raise ValueError('Output must be inside this diagnostic results directory')
    return path


def validate(output, seeds, times, repetitions, alpha):
    output = owned(output)
    if (not seeds or any(not isinstance(s, int) for s in seeds)
            or len(set(seeds)) != len(seeds) or not set(seeds).issubset(SEEDS)
            or not times or len(set(times)) != len(times)
            or any(not isinstance(t, int) or t <= 0 or t % 15 or t + 120 > 3600 for t in times)
            or repetitions != 6 or not 0 < alpha <= 1):
        raise ValueError('Use new development seeds, complete 15s windows, six repetitions and alpha in (0,1]')
    return output


def select_focal(features, category):
    if not features or category not in ('normal', 'highqueue', 'receiving'):
        raise ValueError('Nonempty physical features and a declared category required')
    if category == 'normal':
        return sorted(features, key=lambda r: (r['queue'], r['tls']))[len(features) // 2]
    key = 'queue' if category == 'highqueue' else 'receiving'
    return sorted(features, key=lambda r: (-r[key], r['tls']))[0]


def summarize_seconds(rows, horizons=HORIZONS):
    """Rows: cumulative departed, cumulative arrived, pending, unfinished, teleports."""
    a = np.asarray(rows, dtype=float)
    if (a.ndim != 2 or a.shape[1] != 5 or not np.isfinite(a).all()
            or (a < 0).any() or not horizons
            or any(not isinstance(h, int) or h <= 0 or h > len(a) for h in horizons)
            or not np.array_equal(a[:, 3], a[:, 0] - a[:, 1] + a[:, 2])):
        raise ValueError('Complete, consistent poststep demand counts required')
    return {str(h): dict(unfinished_vehicle_seconds=float(a[:h, 3].sum()),
                        pending_vehicle_seconds=float(a[:h, 2].sum()),
                        teleports=int(a[:h, 4].sum())) for h in horizons}


def analyze_costs(candidate_costs, baseline_costs, probabilities, alpha):
    """Train-only common eta and oracle choice; test outcomes never select phase."""
    c, b, p = [np.asarray(v, dtype=float) for v in (candidate_costs, baseline_costs, probabilities)]
    if (c.ndim != 2 or c.shape[1] != 6 or c.shape[0] < 1 or b.shape != (6,)
            or p.shape != (6, c.shape[0]) or not all(np.isfinite(v).all() for v in (c, b, p))
            or (p < 0).any() or not np.allclose(p.sum(1), 1) or not 0 < alpha <= 1):
        raise ValueError('Finite phase-by-six costs, six baselines and normalized old probabilities required')
    eta = MATH.tail_threshold(c[:, :3], alpha, p[:3].T / 3)
    scores = MATH.ru_score(c, eta, alpha)
    chosen = int(scores[:, :3].mean(1).argmin())
    selected, baseline = c[chosen, 3:], b[3:]
    return dict(selected_phase=chosen, train_eta=eta, train_scores=scores[:, :3].mean(1).tolist(),
                train_repetitions=[0, 1, 2], test_repetitions=[3, 4, 5],
                test_selected_mean=float(selected.mean()), test_baseline_mean=float(baseline.mean()),
                test_mean_potential_reduction=float((baseline - selected).mean()),
                test_selected_tail=MATH.upper_tail(selected, alpha),
                test_baseline_tail=MATH.upper_tail(baseline, alpha),
                test_selected_common_eta_score=float(scores[chosen, 3:].mean()),
                test_baseline_common_eta_score=float(MATH.ru_score(baseline, eta, alpha).mean()),
                learned_policy_gain=False,
                interpretation='Train-only oracle ranking tests conditional short-cost intervention '
                'potential, not full-trajectory CVaR or learned policy gain. Three held-out '
                'policy-noise repetitions cannot estimate a reliable tail; native SUMO noise '
                'is identical across forks. Repetitions from one state are not independent traffic states.')


def write(path, value):
    path = owned(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def capture_rng(torch):
    return random.getstate(), np.random.get_state(), torch.get_rng_state().clone()


def restore_rng(state, torch, noise_seed=None):
    random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
    if noise_seed is not None:
        random.seed(noise_seed); np.random.seed(noise_seed)
        torch.random.default_generator.manual_seed(noise_seed)


def final_state(env):
    s = env.simulator
    rows = [(v, s.vehicle.getLaneID(v), s.vehicle.getLanePosition(v), s.vehicle.getSpeed(v))
            for v in sorted(s.vehicle.getIDList())]
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def physical_features(env):
    s = env.simulator
    result = []
    for tls in env.rl_tls_list:
        light = env.tls_dict[tls]
        incoming = set(light.incoming_lane_list)
        queue = sum(s.lane.getLastStepHaltingNumber(l) for l in incoming)
        restrictions = []
        for il, ol in light.traffic_movement_list:
            footprint = sum(s.vehicle.getLength(v) + s.vehicle.getMinGap(v)
                            for v in s.lane.getLastStepVehicleIDs(ol))
            restrictions.append(s.lane.getLastStepHaltingNumber(il)
                                * min(1., footprint / max(s.lane.getLength(ol), 1.)))
        result.append(dict(tls=tls, queue=int(queue), receiving=float(max(restrictions, default=0.))))
    return result


def fork_rollout(session, snapshot, focal, override, path, torch, noise_seed=None):
    """Only this returned child PID is ever waited on or signaled."""
    pid = os.fork()
    if pid == 0:
        try:
            restore_rng(snapshot['rng'], torch, noise_seed)
            env = session.env
            obs, hidden = copy.deepcopy(snapshot['obs']), copy.deepcopy(snapshot['hidden'])
            counts = list(snapshot['counts'])
            seconds, actions = [], []
            native_second = env.step_a_sumo_step
            def second():
                value = native_second()
                seconds.append(measure_second(env, counts))
                return value
            env.step_a_sumo_step = second
            for k in range(8):
                action, hidden, probs, _ = session.policy(obs, hidden)
                if k == 0:
                    first_probs = np.asarray(probs)[list(env.rl_tls_list).index(focal)].tolist()
                    if override is not None:
                        action[focal] = override
                actions.append(list(action.values()))
                obs, _, done, _ = env.step(action)
                if done:
                    raise ValueError('Branch unexpectedly crossed terminal')
            write(path, dict(actions=actions, seconds=seconds, probabilities=first_probs,
                             costs=summarize_seconds(seconds), end_state=final_state(env)))
            os._exit(0)
        except BaseException as exc:
            write(path, dict(error=repr(exc)))
            os._exit(1)
    start = time.monotonic()
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            if os.waitstatus_to_exitcode(status):
                raise RuntimeError('Owned branch failed: ' + str(path))
            return json.loads(path.read_text())
        if time.monotonic() - start > 45:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)
            raise TimeoutError('Owned branch exceeded 45 seconds: ' + str(path))
        time.sleep(.05)


def measure_second(env, counts):
    sim = env.simulator.simulation
    counts[0] += int(sim.getDepartedNumber())
    counts[1] += int(sim.getArrivedNumber())
    pending = len(sim.getPendingVehicles())
    return [*counts, pending, counts[0] - counts[1] + pending, int(sim.getStartingTeleportNumber())]


def execute(args):
    output = validate(args.output, args.seeds, args.times, args.repetitions, args.alpha)
    if output.exists():
        raise ValueError('Choose a new empty output; evidence is immutable')
    # Lazy import is essential: pure analysis/tests never load SUMO or runtime.
    from probe_common import Session, bootstrap
    bootstrap(output)
    import torch
    output.mkdir(parents=True, exist_ok=True)
    protocol = dict(seeds=args.seeds, times=args.times, horizons=HORIZONS, repetitions=6,
                    alpha=args.alpha, ppo_updates=0, fit_steps=0, child_timeout_seconds=45,
                    snapshot='libsumo Linux os.fork, never XML restore',
                    continuation='Frozen baseline, first focal action override only',
                    noise='Common CPU policy noise per repetition; native SUMO state/RNG identical',
                    global_cost='Each second: cumulative departures - arrivals + pending',
                    native_outputs='devnull', train_repetitions=[0, 1, 2], test_repetitions=[3, 4, 5],
                    code_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (Path(__file__), HERE / 'test_risk_branches.py')})
    write(output / 'protocol.json', protocol)
    states, checks = [], []
    for seed_index, seed in enumerate(args.seeds):
        session = Session(output / f'seed_{seed}', seed, index=seed_index)
        env = session.env
        if env.simulator.backend != 'libsumo':
            session.close(); raise ValueError('Fork branches require libsumo')
        env.max_test_step = 3615
        before = {k: v.detach().clone() for k, v in session.model.state_dict().items()}
        native_second = env.step_a_sumo_step
        counts, seconds, actions, snapshots = [0, 0], [], [], []
        endings = {}
        def second():
            value = native_second(); seconds.append(measure_second(env, counts)); return value
        env.step_a_sumo_step = second
        obs, hidden = session.obs, session.hidden
        try:
            for t in range(0, 3600, 15):
                if t in args.times:
                    category = ('normal', 'highqueue', 'receiving')[(seed_index + args.times.index(t)) % 3]
                    focal = select_focal(physical_features(env), category)
                    tls = focal['tls']; legal = len(env.tls_dict[tls].action_space)
                    snap = dict(rng=capture_rng(torch), obs=copy.deepcopy(obs), hidden=copy.deepcopy(hidden),
                                counts=list(counts), time=t)
                    folder = output / f'seed_{seed}' / f'time_{t}_{tls}'
                    reference = fork_rollout(session, snap, tls, None, folder / 'reference.json', torch)
                    repeat = fork_rollout(session, snap, tls, None, folder / 'repeat.json', torch)
                    if reference != repeat:
                        raise AssertionError('Repeated unmodified native fork mismatch')
                    baseline, candidates = [], [[] for _ in range(legal)]
                    for rep in range(6):
                        noise_seed = 41000000 + seed * 17 + t * 43 + rep
                        base = fork_rollout(session, snap, tls, None, folder / f'rep_{rep}_baseline.json', torch, noise_seed)
                        baseline.append(base)
                        for phase in range(legal):
                            branch = fork_rollout(session, snap, tls, phase,
                                                  folder / f'rep_{rep}_phase_{phase}.json', torch, noise_seed)
                            if phase == base['actions'][0][list(env.rl_tls_list).index(tls)] and branch != base:
                                raise AssertionError('No-op first-action intervention changed paired continuation')
                            candidates[phase].append(branch)
                        print(f'[Risk branch] seed={seed} t={t} rep={rep + 1}/6 phases={legal}', flush=True)
                    probabilities = [b['probabilities'][:legal] for b in baseline]
                    analysis = {}
                    for horizon in HORIZONS:
                        values = [[b['costs'][str(horizon)]['unfinished_vehicle_seconds'] for b in row] for row in candidates]
                        bases = [b['costs'][str(horizon)]['unfinished_vehicle_seconds'] for b in baseline]
                        analysis[str(horizon)] = analyze_costs(values, bases, probabilities, args.alpha)
                    state = dict(seed=seed, time=t, category=category, focal=focal, analysis=analysis,
                                 legal_phases=list(range(legal)), folder=str(folder), repeat_exact=True)
                    write(folder / 'analysis.json', state); states.append(state)
                    snapshots.append((t, reference))
                action, hidden, _, _ = session.policy(obs, hidden)
                actions.append(list(action.values()))
                obs, _, done, _ = env.step(action)
                if done:
                    raise ValueError('Parent unexpectedly crossed terminal')
                if t + 15 in [s[0] + 120 for s in snapshots]:
                    endings[t + 15] = final_state(env)
                if t % 300 == 0:
                    print(f'[Risk parent] seed={seed} t={t + 15}/3600', flush=True)
            for t, reference in snapshots:
                exact = (reference['actions'] == actions[t // 15:(t + 120) // 15]
                         and reference['seconds'] == seconds[t:t + 120]
                         and reference['end_state'] == endings[t + 120])
                if not exact:
                    raise AssertionError('Fork reference differs from uninterrupted parent')
                checks.append(dict(seed=seed, time=t, repeat_exact=True, uninterrupted_exact=True))
            if not all(torch.equal(v, session.model.state_dict()[k]) for k, v in before.items()):
                raise AssertionError('Frozen model weights changed')
            write(output / f'seed_{seed}' / 'parent.json', dict(actions=actions, seconds=seconds, checks=checks[-len(snapshots):]))
        finally:
            env.step_a_sumo_step = native_second
            session.close()
    if torch.cuda.is_initialized():
        raise AssertionError('CUDA unexpectedly initialized')
    write(output / 'results.json', dict(protocol=protocol, states=states, restore_checks=checks,
                                      frozen_weights_unchanged=True, CUDA_initialized=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--times', type=int, nargs='+', default=[900, 1800, 2700])
    p.add_argument('--repetitions', type=int, default=6)
    p.add_argument('--alpha', type=float, default=.25)
    execute(p.parse_args(argv))


if __name__ == '__main__':
    main()

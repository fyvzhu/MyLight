"""One CPU-only SUMO process per traffic seed, with short-lived paired forks."""

import gzip
import json
import os
import random
import signal
import tempfile
import time
import traceback
from collections import OrderedDict
from pathlib import Path

from collect import Collector, outcome
from diagnostics import costs, describe, select, verify_reference


def line(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def isolated(folder, run_branch):
    # Preserve Python RNG too (CPython reseeds random after fork). No shared XML writes.
    state = random.getstate()
    with tempfile.TemporaryFile(dir=folder) as result:
        pid = os.fork()
        if pid == 0:
            try:
                random.setstate(state)
                with open(os.devnull, "w") as sink:
                    for fd in Path("/proc/self/fd").iterdir():
                        try:
                            dest = fd.readlink()
                        except FileNotFoundError:
                            continue
                        if dest.is_relative_to(folder / "simulation") and dest.name in {
                            "trip_0.xml",
                            "statistic_0.xml",
                        }:
                            os.dup2(sink.fileno(), int(fd.name))
                result.write(json.dumps(run_branch(), allow_nan=False).encode())
                result.flush()
                os._exit(0)
            except BaseException:
                traceback.print_exc()
                os._exit(1)
        start = time.monotonic()
        while True:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                if status:
                    raise RuntimeError(f"Branch process failed, status={status}")
                break
            if time.monotonic() - start > 120:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                raise TimeoutError("One rollout exceeded 120s")
            time.sleep(0.01)
        result.seek(0)
        return json.load(result)


def execute(folder, config, seed):
    import numpy as np
    import torch
    from evaluation import seed_policy
    from evaluator_rl import Evaluator
    from measurements import Measurements
    from model_io import checkpoint_schema, evaluation_model
    from run_paths import RunPaths
    from utils import set_env

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ckpt = Path(config["checkpoint"])
    run = RunPaths(folder, "evaluate", "Unicorn")
    run.data.mkdir()
    run.simulation.mkdir()
    env = set_env(
        0, run, test=True, network="grid_network_5_5", schema=checkpoint_schema(ckpt, "Unicorn")
    )
    env.max_test_step = config["seconds"]
    env.curr_episode = 0
    model = evaluation_model(env, "Unicorn", ckpt)
    ev = Evaluator(env, model, run)
    ev.load_model(ckpt)
    model.eval().requires_grad_(False)
    seed_policy(config["policy_seed"])
    env.set_world(seed)
    obs = ev.reset()
    measure = Measurements(env)
    track = Collector(env, measure)
    layout = track.layout
    ids = layout["ids"]
    if (
        list(env.rl_tls_list) != ids
        or len(ids) != 25
        or env.sumo_steps_green_phase != 15
        or env.sumo_steps_yellow_phase != 5
    ):
        raise ValueError("Expected Grid5 25 junctions and 15/5 second timing")
    phase, mask = env.get_phase_vec_mask_dict()
    attrs = env.get_int_attr_vec_dict()
    for t in ids:
        if np.flatnonzero(mask[t] == 0).tolist() != list(range(len(layout["signals"][t]))):
            raise ValueError(f"Incorrect legal action mask for {t}")
    layout.update(
        phase={t: x.tolist() for t, x in phase.items()},
        mask={t: x.tolist() for t, x in mask.items()},
        attrs={t: np.asarray(x).tolist() for t, x in attrs.items()},
    )
    (folder / "layout.json").write_text(json.dumps(layout, indent=1))
    print("Loaded", layout["sumo"], "seed", seed, "initial time", env.start_simulation_step, flush=True)

    def tensor(values):
        return torch.as_tensor(np.asarray(list(values.values())), dtype=torch.float32)

    fixed = [tensor(x) for x in (phase, attrs, mask)]

    @torch.no_grad()
    def policy(ob, h):
        probs, h, *_ = model(tensor(ob), *fixed, h)
        draw = torch.distributions.Categorical(probs).sample().reshape(-1).tolist()
        action = OrderedDict(zip(ids, draw, strict=False))
        if len(draw) != len(ids) or any(mask[t][a] for t, a in action.items()):
            raise ValueError("Illegal sampled action")
        return action, h, probs[0].tolist()

    native = env.step_a_sumo_step
    seconds, actions, references = [], [], []

    def advance():
        native()
        seconds.append(measure.second())
        track.observe((len(seconds) - 1) % 15 + 1)

    env.step_a_sumo_step = advance
    horizons = config["horizons"]
    span = max(horizons)

    def experiment(t, lanes, states, action, h, stream):
        chosen, pair = select(layout, lanes, states)
        targets = sorted(set(chosen) | {pair["down"]})

        def rollout(overrides):
            a = action.copy()
            a.update(overrides)
            rows, history, receiving = [], [], []
            link = pair["lane"]
            s = env.simulator
            track.begin(lanes, targets)

            def step():
                env.sumo_step += 1
                env.simulator.simulationStep()
                rows.append(measure.second())
                cars = s.lane.getLastStepVehicleIDs(link)
                entry = min(
                    (s.vehicle.getLanePosition(v) - s.vehicle.getLength(v) for v in cars),
                    default=layout["lengths"][link],
                )
                receiving.append([s.lane.getLastStepHaltingNumber(link), len(cars), max(0, entry)])
                if len(rows) <= 15:
                    track.observe(len(rows))

            env.step_a_sumo_step = step
            hidden, ob = h, obs
            for k in range(span // 15):
                if k:
                    a, hidden, _ = policy(ob, hidden)
                history.append(list(a.values()))
                ob, _, done, _ = env.step(a)
                if done:
                    raise RuntimeError("Branch intersects end of simulation")
            return dict(seconds=rows, receiving=receiving, actions=history, events=track.events)

        cache = {}

        def branch(overrides):
            key = tuple(sorted((k, v) for k, v in overrides.items() if v != action[k]))
            if key not in cache:
                result = isolated(folder, lambda: rollout(overrides))
                result["id"] = len(cache)
                cache[key] = result
                line(stream, dict(t=t, kind="trace", override=dict(key), **result))
            return cache[key]

        reference = branch({})
        references.append((t, reference))

        def score(tls, overrides, mode):
            trial = branch(overrides)
            i = ids.index(tls)
            a = overrides[tls]
            label = outcome(layout, lanes, tls, trial["events"], layout["signals"][tls][a])
            values = {}
            for end in horizons:
                rows = trial["seconds"][:end]
                c = costs(rows, i, measure.regions[i], len(ids), measure.departed, measure.arrived)
                if mode != "single":
                    j = ids.index(pair["down"])
                    c["link_queue"] = sum(r[0] for r in trial["receiving"][:end])
                    c["link_restricted_s"] = sum(r[2] < 7.5 for r in trial["receiving"][:end])
                    c["downstream"] = sum(r[6 + j] for r in rows)
                    c["downstream_passed"] = sum(r[6 + len(ids) + j] for r in rows)
                values[end] = c
            return dict(id=trial["id"], a=a, actual=label, costs=values)

        for tls, tags in chosen.items():
            trials = [score(tls, {tls: a}, "single") for a in range(len(layout["signals"][tls]))]
            line(stream, dict(kind="single", t=t, tls=tls, tags=tags, trials=trials))
        grid = {}
        for down_phase in range(len(layout["signals"][pair["down"]])):
            grid[down_phase] = [
                score(pair["up"], {pair["up"]: a, pair["down"]: down_phase}, "pair")
                for a in range(len(layout["signals"][pair["up"]]))
            ]
        line(stream, dict(kind="pair", t=t, pair=pair, grid=grid))
        print(f"t={t} targets={chosen} pair={pair} unique branches={len(cache)}", flush=True)

    hidden = None
    with (
        gzip.open(folder / "baseline.jsonl.gz", "wt", compresslevel=1) as base,
        gzip.open(folder / "branches.jsonl.gz", "wt", compresslevel=1) as stream,
    ):
        for t in range(0, config["seconds"], 15):
            action, hidden, prob = policy(obs, hidden)
            lanes = track.snapshot()
            states = {
                tls: describe(layout, lanes, tls, env.pre_actions_dict[tls], action[tls]) for tls in ids
            }
            if t in config["times"]:
                experiment(t, lanes, states, action, hidden, stream)
            track.begin(lanes, ids)
            actions.append(list(action.values()))
            next_obs, rewards, done, _ = env.step(action)
            for i, tls in enumerate(ids):
                states[tls].update(
                    prob=prob[i],
                    obs=obs[tls].tolist(),
                    reward=float(rewards[tls]),
                    actual=outcome(
                        layout, lanes, tls, track.events, layout["signals"][tls][action[tls]]
                    ),
                )
            line(base, dict(t=t, states=states, lanes=lanes, events=track.events, seconds=seconds[-15:]))
            obs = next_obs
            if done != (t + 15 == config["seconds"]):
                raise ValueError("Unexpected termination time")
    for t, ref in references:
        verify_reference(
            seconds[t : t + span], ref["seconds"], actions[t // 15 : (t + span) // 15], ref["actions"]
        )
    env.collect_trip_data()
    ev.metrics.add_episode(env.traffic_data, env.trip_data, 0, seed)
    ev.output_eval_data()
    return dict(metrics=ev.metrics.episodes[0], verified=[t for t, _ in references])

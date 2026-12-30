"""Run only inside MyLight's SUMO interpreter, using the existing physical controller."""

import json
import sys
from multiprocessing.connection import Connection
from pathlib import Path

from loguru import logger

from env.matsc import MATSC_Env
from evaluation_metrics import EvaluationReport
from http_service.results import snapshot
from http_service.service_env import ServiceEnvironment, validate_demand
from parameters import OUTPUT_PARAMS, SUMO_PARAMS
from run_paths import RunPaths
from utils import save_evaluation_csv

from .observations import Observations
from .simulator import GRID, NET, SimulationError


class SensorMixin:
    """The learner provides its own reward/observation. Keep the original timing and metrics."""

    def step_a_sumo_step(self):
        super().step_a_sumo_step()
        self.sensors.tick()

    def observe(self):
        return self.sensors.observe(
            [self.pre_actions_dict[i] or 0 for i in self.tls_list]
        )

    def calculate_reward(self):
        # MATSC.step requires a value for its internal average, never sent to a learner.
        return dict.fromkeys(self.tls_list, 0.0)


class Grid(SensorMixin, MATSC_Env):
    pass


class External(SensorMixin, ServiceEnvironment):
    pass


def simulation(pipe, directory, algorithm, seconds, training, ild, job, backend, csv):
    SUMO_PARAMS.BACKEND = backend
    OUTPUT_PARAMS.OUTPUT_ILD = ild
    SUMO_PARAMS.CO_TRAIN = False
    run = RunPaths(Path(directory), "train" if training else "evaluate", algorithm)
    run.simulation.mkdir(parents=True, exist_ok=True)
    if job:
        job = Path(job)
        scene = job / "scenario"
        spec = json.loads((job / "parameters.json").read_text())
        if (scene / "network.net.xml").read_bytes() != NET.read_bytes():
            raise SimulationError(2, "Model requires original Grid5 SUMO network")
        try:
            validate_demand(scene)
        except ValueError as exc:
            raise SimulationError(3, str(exc)) from exc
        env = External(run, scene, spec)
    else:
        env = Grid(0, run, test=not training, network=GRID)
    if backend == "traci":
        # MATSC normally fixes port 6000 + worker id. Independent runs need free ports.
        start = env.simulator.start

        def auto_port(command, port=None):
            return start(command)

        env.simulator.start = auto_port
    if (env.sumo_steps_green_phase, env.sumo_steps_yellow_phase) != (15, 5):
        raise ValueError("MyLight signal timing differs from the Grid5 protocol")
    env.max_test_step = env.max_sumo_step = seconds
    report = EvaluationReport(run, env.net_file_name, 15)
    try:
        while True:
            op, arg = pipe.recv()
            if op == "reset":
                seed = arg
                env.curr_episode = len(report.episodes)
                env.set_world(seed)
                for tl in env.tls_list:
                    env.tls_dict[tl].set_green_phase(0, 15)
                env.reset_vars()
                env.sensors = Observations(env, algorithm)
                result = env.sensors.static, env.observe()
            elif op == "step":
                obs, _, done, _ = env.step(dict(zip(env.tls_list, arg, strict=True)))
                if done and not training:
                    env.collect_trip_data()
                    report.add_episode(
                        env.traffic_data, env.trip_data, env.curr_episode, seed
                    )
                result = (obs, done)
            elif op == "report":
                run.data.mkdir(exist_ok=True)
                if job:
                    snapshot(env, run.root, algorithm)
                if csv:
                    save_evaluation_csv(run.data, env, "" if job else f"{GRID}_")
                result = report.save()
            else:
                raise ValueError(op)
            pipe.send((0, result))
    except env.simulator.TraCIException as exc:
        raise SimulationError(3, str(exc)) from exc
    finally:
        if env.simulator.isLoaded():
            env.simulator.close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as pipe:
        try:
            simulation(pipe, **json.loads(sys.argv[2]))
        except (EOFError, BrokenPipeError):
            pass
        except Exception as exc:  # noqa: BLE001 - report child failures to the parent
            logger.exception("SUMO process failed")
            pipe.send((getattr(exc, "code", 1), str(exc)))

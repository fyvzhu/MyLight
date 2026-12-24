"""Evaluate one registered controller in its own SUMO process and random stream."""
import json
import os
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

from loguru import logger

from .settings import available, registry, setup_logging
from .service_env import ServiceEnvironment, validate_input
from .tls_exporter import write_config
from evaluation import seed_policy
from model_io import checkpoint_schema, evaluation_model
from parameters import EVALUATION_PARAMS
from run_paths import RunPaths


class InvalidDemand(ValueError):
    pass


class AlgorithmUnavailable(ValueError):
    pass


def notify(key, seed, completed, total):
    event = dict(kind="seed_completed", algorithm_id=key, seed=seed,
                 completed=completed, total=total)
    line = json.dumps(event)
    if "MYLIGHT_EVENT_FD" in os.environ:
        os.write(int(os.environ["MYLIGHT_EVENT_FD"]), (line + "\n").encode())
    else:
        print("EVENT " + line, flush=True)
    logger.info("{} 已完成第 {} / {} 轮 seed={}", key, completed, total, seed)


def snapshot(env, output, key):
    destination = output / "seed_1000"
    destination.mkdir()
    spec = env.spec
    root = ET.parse(env.network)
    programs = {logic.get("programID") for logic in root.findall("tlLogic")}
    program = "mylight_replay"
    while program in programs:
        program += "_"
    tls = destination / f"{key}.tls.add.xml"
    env.recorder.export(tls, env.max_test_step, program)
    if spec["begin"]:
        # The protocol carries zero-offset states. The Agent reanchors them at begin.
        logger.info("回放起点 {} 秒，由客户端按 begin 重建配时偏移", spec["begin"])
    extras = ["../../scenario/stops.add.xml"] if (env.scene / "stops.add.xml").exists() else []
    write_config(destination / f"{key}.sumocfg", "../../scenario/network.net.xml",
                 "../../scenario/traffic.rou.xml", [*extras, tls.name],
                 spec["begin"], spec["end"], spec["replay_seed"])


def evaluate(job, key):
    item = registry().get(key)
    if not item or not available(item):
        raise AlgorithmUnavailable(key)
    spec = json.loads((job / "parameters.json").read_text())
    scene = job / "scenario"
    try:
        validate_input(scene / "traffic.rou.xml", "routes")
        if (scene / "stops.add.xml").exists():
            validate_input(scene / "stops.add.xml", "additional")
    except ValueError as exc:
        raise InvalidDemand(str(exc)) from exc

    algorithm = item["evaluator"]
    path = item.get("checkpoint")
    schema = checkpoint_schema(path, algorithm) if item["kind"] == "rl" else None
    output = job / key
    output.mkdir()
    seed_policy(EVALUATION_PARAMS.POLICY_SEED)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        run = RunPaths(Path(scratch), "evaluate", algorithm)
        run.data.mkdir()
        env = ServiceEnvironment(run, scene, spec, schema)
        if schema:
            from evaluator_rl import Evaluator
            evaluator = Evaluator(env, evaluation_model(env, algorithm, path), run)
            evaluator.load_model(path)
        else:
            from evaluator_non_rl import Evaluator
            evaluator = Evaluator(env, run)
        try:
            for index, seed in enumerate(spec["seeds"]):
                try:
                    evaluator.evaluate(index, seed)
                except env.simulator.TraCIException as exc:
                    # The native backends have distinct exception classes. SUMO
                    # may discover bad routes at startup or on a later step.
                    raise InvalidDemand(str(exc)) from exc
                if seed == spec["replay_seed"]:
                    snapshot(env, output, key)
                notify(key, seed, index + 1, len(spec["seeds"]))
            evaluator.output_eval_data()
        finally:
            if env.simulator.isLoaded():
                env.simulator.close()
        (run.data / "metrics.json").replace(output / "metrics.json")
        for kind in ("traffic", "trip"):
            (run.data / f"external_{kind}.csv").replace(output / f"{kind}.csv")
        if not env.trip_data:
            (output / "trip.csv").write_text(
                ",episode,id,depart_sec,arrival_sec,duration_sec,wait_sec,wait_step,time_loss_sec\n")


def main():
    job = Path(sys.argv[1]).resolve()
    key = sys.argv[2]
    setup_logging(f"worker-{os.getpid()}")
    logger.info("开始评测 job={} algorithm={}", job.name, key)
    try:
        evaluate(job, key)
    except AlgorithmUnavailable:
        logger.exception("算法不可用 job={} algorithm={}", job.name, key)
        return 4
    except (InvalidDemand, ET.ParseError):
        logger.exception("输入文件无效 job={} algorithm={}", job.name, key)
        return 3
    except ValueError:
        logger.exception("路网与算法不兼容 job={} algorithm={}", job.name, key)
        return 2
    except Exception:
        logger.exception("仿真失败 job={} algorithm={}", job.name, key)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

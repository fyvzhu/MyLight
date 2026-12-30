"""Shared HTTP event, replay and result conventions for all controllers."""
import json
import os
from xml.etree import ElementTree as ET

from loguru import logger

from .tls_exporter import write_config


def publish_data(source, output, prefix=""):
    (source / "metrics.json").replace(output / "metrics.json")
    for kind in ("traffic", "trip"):
        (source / f"{prefix}{kind}.csv").replace(output / f"{kind}.csv")


def notify(key, seed):
    event = dict(kind="seed_completed", algorithm_id=key, seed=seed,
                 completed=1, total=1)
    line = json.dumps(event)
    if "MYLIGHT_EVENT_FD" in os.environ:
        os.write(int(os.environ["MYLIGHT_EVENT_FD"]), (line + "\n").encode())
    else:
        print("EVENT " + line, flush=True)
    logger.info("{} 已完成单次评测 seed={}", key, seed)


def snapshot(env, output, key):
    spec = env.spec
    destination = output / f"seed_{spec['replay_seed']}"
    destination.mkdir()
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

"""MyLight v1 worker. Model paths come exclusively from server configuration."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from loguru import logger

from baselines.core.config import logging
from baselines.core.storage import manifest, restore
from baselines.evaluation.evaluator import evaluate
from baselines.simulation.simulator import SimulationError
from http_service.results import notify, publish_data


def serve(job, key):
    spec = json.loads((job / "parameters.json").read_bytes())
    (seed,) = spec["seeds"]
    try:
        path = Path(os.environ["MYLIGHT_MODEL_MANIFEST"])
        doc = manifest(path, key, service_seeds=[seed])
        model = restore(path, doc, seed)
    except Exception:  # noqa: BLE001 - map loader errors to the service exit code
        logger.exception("无法加载已注册模型 {}", key)
        return 4
    cfg = {**doc["config"], "output_ild": False, "seconds": spec["end"] - spec["begin"]}
    target = job / key
    target.mkdir()
    with TemporaryDirectory(dir=target) as temp:
        root = Path(temp)
        try:
            evaluate(model, cfg, root, [seed], job=job)
        except SimulationError as exc:
            logger.exception("仿真错误 {}", key)
            return exc.code
        publish_data(root / "data", target)
        folder = f"seed_{seed}"
        (root / folder).replace(target / folder)
    notify(key, seed)
    return 0


if __name__ == "__main__":
    logging("service", sys.argv[2])
    with logger.catch(reraise=True):
        status = serve(Path(sys.argv[1]), sys.argv[2])
    raise SystemExit(status)

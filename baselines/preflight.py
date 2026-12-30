"""Exercise one complete Grid5 decision with each selected model without training."""

import argparse
import sys
import tempfile
from pathlib import Path

# Support both python baselines/<script>.py and python -m baselines.<module>.
if __name__ == "__main__" and not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from loguru import logger

from baselines.core.config import NAMES, agent, logging, settings
from baselines.simulation.simulator import GRID, Simulator


def check(name, device):
    cfg = settings(name, device=device)
    model = agent(cfg, cfg["seed"])
    with (
        tempfile.TemporaryDirectory() as folder,
        Simulator(folder, name, 15, training=True, backend=cfg["backend"]) as sim,
    ):
        model.reset()
        obs = sim.reset(0)
        _, done = sim.step(model.act(obs, training=False))
        if not done:
            raise RuntimeError("Invalid SUMO horizon")
    logger.info(
        "{} 通过 Grid5 观测、模型前向、25 路口动作与 SUMO 决策。预算 {} {}，workers={}",
        name,
        cfg["budget"],
        cfg["unit"],
        cfg["workers"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all", action="store_true")
    choice.add_argument("--algorithm", choices=NAMES)
    parser.add_argument("--network", choices=[GRID])
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    logging("preflight", args.algorithm or "all")
    failed = []
    for name in NAMES if args.all else [args.algorithm]:
        try:
            check(name, args.device)
        except Exception:  # noqa: BLE001 - continue checking independent families
            logger.exception("预检查失败 {}", name)
            failed.append(name)
    if failed:
        raise SystemExit(f"Failures: {failed}")


if __name__ == "__main__":
    main()

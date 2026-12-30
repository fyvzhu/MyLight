import argparse
import fcntl
import shutil
import sys
from pathlib import Path

import yaml

# Support both python baselines/<script>.py and python -m baselines.<module>.
if __name__ == "__main__" and not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from loguru import logger

from baselines.core.config import CONFIG, NAMES, logging, settings
from baselines.core.trainer import train
from baselines.simulation.simulator import GRID
from run_paths import create_run_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--algorithm", choices=NAMES)
    p.add_argument("--network", choices=[GRID])
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--run-dir", type=Path)
    units = p.add_mutually_exclusive_group()
    units.add_argument("--episodes", type=int)
    units.add_argument("--env-steps", type=int)
    p.add_argument("--resume-run", type=Path)
    p.add_argument("--extend-to", type=int)
    args = p.parse_args()
    if args.resume_run:
        if (
            any(
                x is not None
                for x in [
                    args.episodes,
                    args.env_steps,
                    args.device,
                    args.run_dir,
                    args.algorithm,
                    args.network,
                ]
            )
            or args.smoke
            or args.config != CONFIG
        ):
            p.error(
                "Resume uses the saved settings. Only --extend-to may override the budget."
            )
        run = args.resume_run.resolve()
        cfg = yaml.safe_load((run / "resolved_config.yaml").read_text())
    else:
        if args.extend_to is not None:
            p.error("--extend-to requires --resume-run")
        cfg = settings(
            args.algorithm,
            config=args.config,
            device=args.device,
            network=args.network,
            smoke=args.smoke,
            budget=args.episodes if args.episodes is not None else args.env_steps,
        )
        if (args.episodes is not None and cfg["unit"] != "episodes") or (
            args.env_steps is not None and cfg["unit"] != "steps"
        ):
            p.error(f"Expected {cfg['unit']} budget")
        run = create_run_dir("train", NAMES[cfg["algorithm"]], args.run_dir)
        shutil.copyfile(args.config, run / "config.yaml")
        (run / "convergence").mkdir()
    logging("train", cfg["algorithm"])
    with (run / ".train.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(run, cfg, bool(args.resume_run), args.extend_to)


if __name__ == "__main__":
    logging("train", "controller")
    with logger.catch(reraise=True):
        main()

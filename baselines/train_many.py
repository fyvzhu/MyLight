"""Run a bounded number of independent training processes without changing worker counts."""

import argparse
import asyncio
import os
import signal
import sys
from pathlib import Path

# Support both python baselines/<script>.py and python -m baselines.<module>.
if __name__ == "__main__" and not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from loguru import logger

from baselines.core.config import CONFIG, NAMES, ROOT, logging, settings
from baselines.simulation.simulator import GRID


async def launch(args):
    slots = asyncio.Semaphore(args.max_parallel)

    async def run(name):
        async with slots:
            cmd = [
                sys.executable,
                str(ROOT / "train.py"),
                "--algorithm",
                name,
                "--network",
                args.network,
                "--config",
                args.config,
            ]
            if args.smoke:
                cmd.append("--smoke")
            logger.info("[{}] {}", name, " ".join(map(str, cmd)))
            if args.dry_run:
                return 0
            proc = await asyncio.create_subprocess_exec(*cmd, start_new_session=True)
            try:
                return await proc.wait()
            finally:
                if proc.returncode is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    await proc.wait()

    loop = asyncio.get_running_loop()
    group = asyncio.gather(*(run(n) for n in args.algorithms))
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, group.cancel)
    try:
        results = await group
    except asyncio.CancelledError:
        raise SystemExit("Batch stopped") from None
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)
    errors = {n: r for n, r in zip(args.algorithms, results, strict=True) if r}
    if errors:
        raise SystemExit(f"Training failures: {errors}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithms", type=lambda s: s.split(","), required=True)
    parser.add_argument("--network", choices=[GRID], default=GRID)
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if (
        args.max_parallel < 1
        or len(set(args.algorithms)) != len(args.algorithms)
        or not set(args.algorithms) <= NAMES.keys()
    ):
        parser.error("Provide unique known algorithm IDs and a positive parallel limit")
    logging("batch", "launcher")
    for n in args.algorithms:
        settings(n, config=args.config, network=args.network)
    asyncio.run(launch(args))


if __name__ == "__main__":
    main()

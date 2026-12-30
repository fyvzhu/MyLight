"""Validate and test the same exported controller used by the HTTP service."""

from loguru import logger

from baselines.simulation.simulator import Simulator


def evaluate(model, cfg, folder, seeds, *, validation=False, job=None):
    # Near-static policies can leave all Grid5 trips unfinished at 240 seconds.
    seconds = cfg["seconds"] if job else cfg["evaluation_seconds"]
    with Simulator(
        folder,
        cfg["algorithm"],
        seconds,
        job=job,
        backend=cfg["backend"],
        ild=cfg["output_ild"],
        csv=not validation or cfg["validation_csv"],
    ) as sim:
        for i, seed in enumerate(seeds, 1):
            model.reset()
            obs = sim.reset(seed)
            done = False
            while not done:
                obs, done = sim.step(model.act(obs, training=False))
            logger.info(
                "{} {} 种子 {}/{} seed={}",
                cfg["algorithm"],
                "验证" if validation else "评测",
                i,
                len(seeds),
                seed,
            )
        return sim.report()

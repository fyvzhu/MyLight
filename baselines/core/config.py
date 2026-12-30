"""Lightweight dispatch and immutable run configuration."""

import os
import sys
from importlib import import_module
from pathlib import Path

import yaml
from loguru import logger

from run_paths import PROJECT_ROOT

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "baselines_config.yaml"
NAMES = {
    name.lower().replace("-", "_"): name
    for name in (
        "IPPO",
        "IDQN",
        "PressLight",
        "FRAP",
        "MPLight",
        "Advanced-MPLight",
        "AttendLight",
        "AttentionLight",
        "CoLight",
        "Efficient-CoLight",
        "Advanced-CoLight",
        "SocialLight",
        "CoSLight",
        "CoordLight",
    )
}


def family(name):
    if name not in NAMES:
        raise ValueError(f"Unknown algorithm {name!r}")
    if name in ("ippo", "idqn", "frap", "presslight"):
        return "local"
    if name in ("sociallight", "coordlight", "coslight"):
        return "marl"
    return "xlight"


def is_torch(name):
    return family(name) != "xlight" and name != "sociallight"


def module(name):
    return import_module("baselines.algorithms." + family(name))


def configure_process():
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    ):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("MPLBACKEND", "Agg")


configure_process()


def logging(stage, name):
    logger.remove()
    logger.add(sys.stderr, level="INFO", diagnose=False)
    logger.add(
        PROJECT_ROOT
        / "log"
        / "baselines"
        / name
        / f"{stage}-{name}-{{time:YYYYMMDD_HHmmss_SSSSSS}}.log",
        delay=True,
        rotation="10 MB",
        retention="14 days",
        diagnose=False,
    )


def settings(name=None, *, config=CONFIG, smoke=False, **flags):
    raw = yaml.safe_load(Path(config).read_text())
    name = name or raw["algorithm"]
    defaults = module(name).DEFAULTS[name]
    overrides = raw.pop("algorithms")[name]
    unknown = set(overrides) - set(defaults) - {"device", "checkpoint_interval"}
    if unknown or "unit" in overrides:
        raise ValueError(f"invalid {name} overrides: {unknown or 'unit'}")
    cfg = {**raw, **defaults, **overrides, "algorithm": name, "smoke": smoke}
    cfg.update({k: v for k, v in flags.items() if v is not None})
    if smoke:
        cfg.update(
            seconds=240,
            budget=16 if cfg["unit"] == "steps" else 1,
            workers=1,
            validation_interval=1,
            checkpoint_interval=1,
            validation_seeds=[2000],
            evaluation_seeds=[1000],
        )
        from baselines.algorithms import smoke_options

        cfg.update(smoke_options(name))
    cfg["evaluation_seconds"] = 1800 if smoke else cfg["seconds"]
    cfg.setdefault(
        "checkpoint_interval",
        min(cfg["validation_interval"], 10 if cfg["unit"] == "episodes" else 2400),
    )
    if (
        cfg["network"] != "grid_network_5_5"
        or cfg["seconds"] % 15
        or cfg["backend"] not in ("libsumo", "traci")
    ):
        raise ValueError("Expected Grid5, complete 15 s decisions and SUMO backend")
    for k in ("output_ild", "validation_csv", "validation_simulation", "tensorboard"):
        if type(cfg[k]) != bool:
            raise ValueError(k)
    for k in (
        "budget",
        "seconds",
        "workers",
        "validation_interval",
        "checkpoint_interval",
        "keep",
    ):
        if type(cfg[k]) != int or cfg[k] < 1:
            raise ValueError(k)
    if cfg["workers"] > 1 and family(name) != "marl":
        raise ValueError("This trainer updates directly from one rollout stream")
    if (
        cfg["device"] not in ("cpu", "cuda")
        or cfg["device"] == "cuda"
        and not is_torch(name)
    ):
        raise ValueError(
            "Use cpu for this TensorFlow build or a supported torch device"
        )
    seeds = cfg["validation_seeds"] + cfg["evaluation_seeds"]
    if (
        not cfg["validation_seeds"]
        or not cfg["evaluation_seeds"]
        or len(set(seeds)) != len(seeds)
        or any(type(s) != int or not 0 <= s < 100000 for s in seeds)
    ):
        raise ValueError("validation/test seeds must be nonempty, unique and disjoint")
    if cfg["unit"] == "steps" and cfg["budget"] % cfg["workers"]:
        raise ValueError("Step budget must be divisible by workers")
    return cfg


def agent(cfg, seed):
    return module(cfg["algorithm"]).Agent(cfg["algorithm"], dict(cfg), seed)

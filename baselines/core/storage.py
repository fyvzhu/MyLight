"""Only administrator-provided local weights can be loaded. Never use client model files."""

import hashlib
import json
import math
import os
import pickle
import random
from functools import lru_cache
from pathlib import Path
from statistics import fmean

from loguru import logger

from baselines.simulation.simulator import signature

from .config import agent, is_torch


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + f".{os.getpid()}.tmp")
    try:
        with temp.open("wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write(path, obj):
    atomic(
        path,
        lambda f: f.write(
            (
                json.dumps(obj, allow_nan=False, indent=2, ensure_ascii=False) + "\n"
            ).encode()
        ),
    )


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, state, algorithm):
    if is_torch(algorithm):
        import torch

        atomic(path, lambda f: torch.save(state, f))
    else:
        atomic(path, lambda f: pickle.dump(state, f, protocol=5))


def load(path, algorithm):
    if is_torch(algorithm):
        import torch

        return torch.load(path, map_location="cpu")
    with path.open("rb") as f:
        return pickle.load(f)


def score(report, seeds):
    rows = report["episodes"]
    if [r["seed"] for r in rows] != list(seeds) or not all(
        r["completed_vehicles"]
        and r["ATT"]
        and math.isfinite(r["ATT"])
        and r["ATT"] > 0
        for r in rows
    ):
        return None
    return fmean(r["ATT"] for r in rows)


def export(folder, model, cfg, role, progress):
    if model.updates <= 0:
        raise ValueError("Refusing to export an untrained controller")
    name = cfg["algorithm"]
    path = folder / (role + "_model" + (".pt" if is_torch(name) else ".pkl"))
    save(path, model.state_dict(training=False), name)
    doc = {
        "format": 1,
        "algorithm": name,
        "role": role,
        "progress": progress,
        "updates": model.updates,
        "mapping": signature(),
        "config": cfg,
        "weights": path.name,
        "sha256": digest(path),
    }
    write(
        folder / ("model_manifest.json" if role == "best" else role + "_manifest.json"),
        doc,
    )
    return doc


@lru_cache(maxsize=64)
def _cached_digest(path, mtime, ctime, size):
    """Only the HTTP catalog can reuse a hash. Inference rechecks the file."""
    return digest(path)


def manifest(path, name=None, *, service_seeds=None, catalog=False):
    path = Path(path)
    doc = json.loads(path.read_bytes())
    if (
        doc["format"] != 1
        or doc["updates"] <= 0
        or doc["mapping"] != signature()
        or doc["algorithm"] != doc["config"]["algorithm"]
        or name
        and name != doc["algorithm"]
    ):
        raise ValueError("Wrong model schema, algorithm or network")
    if service_seeds is not None and (
        doc["role"] != "best"
        or set(service_seeds).intersection(doc["config"]["validation_seeds"])
    ):
        raise ValueError("HTTP needs a best checkpoint with disjoint validation seeds")
    weights = path.parent / doc["weights"]
    if weights.name != doc["weights"] or weights.is_symlink() or not weights.is_file():
        raise ValueError("Invalid weight path")
    if catalog:
        stat = weights.stat()
        actual = _cached_digest(
            weights, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size
        )
    else:
        actual = digest(weights)
    if actual != doc["sha256"]:
        raise ValueError("Invalid or damaged model file")
    return doc


def restore(path, doc, policy_seed, device="cpu"):
    """Load the manifest already verified by this process."""
    name = doc["algorithm"]
    model = agent({**doc["config"], "device": device}, policy_seed)
    model.load_state_dict(
        load(Path(path).parent / doc["weights"], name), training=False
    )
    return model


def restore_best(run, state):
    folder = run / "models"
    path = folder / "model_manifest.json"
    best = state["best"]
    if best is None:
        path.unlink(missing_ok=True)
        for name in ("best_model.pt", "best_model.pkl"):
            (folder / name).unlink(missing_ok=True)
        return
    doc, data = best
    atomic(folder / doc["weights"], lambda f: f.write(data))
    write(path, doc)


def journal_paths(run):
    return (
        run / "convergence/training_rewards.jsonl",
        run / "models/checkpoints/training_rewards.jsonl.bak",
    )


def restore_journals(run, prefix):
    """Only repair the damaged copy. Normally only an uncommitted tail is removed."""
    for path in journal_paths(run):
        if path.is_file():
            with path.open("r+b") as stream:
                if stream.read(len(prefix)) == prefix:
                    stream.truncate(len(prefix))
                    continue
        logger.warning("根据检查点重建训练记录 {}", path)
        atomic(path, lambda f: f.write(prefix))


def journal_prefix(run, state):
    """Verify the committed prefix before rolling back any uncommitted tail."""
    if "journal" not in state:
        # Legacy checkpoints contain all records, even if their JSONL was lost.
        return b"".join(
            (json.dumps(row, allow_nan=False) + "\n").encode() for row in state["rows"]
        )
    size, expected = state["journal"]
    for path in journal_paths(run):
        try:
            if 0 < size <= path.stat().st_size:
                with path.open("rb") as stream:
                    data = stream.read(size)
                if hashlib.sha256(data).hexdigest() == expected:
                    return data
        except FileNotFoundError:
            continue
    raise ValueError("No training journal matches the checkpoint")


def checkpoint(run, cfg, state):
    # Save the inference pair with the optimizer so interrupted validation can roll back.
    path = run / "models/model_manifest.json"
    state["best"] = None
    if path.exists():
        doc = manifest(path, cfg["algorithm"])
        state["best"] = (doc, (path.parent / doc["weights"]).read_bytes())
    folder = run / "models/checkpoints"
    path = folder / f"checkpoint_{state['progress']:012}.pkl"
    save(path, state, cfg["algorithm"])
    for old in sorted(folder.glob("checkpoint_*.pkl"))[: -cfg["keep"]]:
        old.unlink()
    logger.info("检查点 {}", path)


def latest(run, name):
    for path in sorted(
        (run / "models/checkpoints").glob("checkpoint_*.pkl"), reverse=True
    ):
        try:
            result = load(path, name)
            if (
                result["signature"] != signature()
                or result["config"]["algorithm"] != name
            ):
                raise ValueError("Incompatible checkpoint")
            prefix = journal_prefix(run, result)
            if "journal" in result:
                result["rows"] = [json.loads(line) for line in prefix.splitlines()]
            row = result["rows"][-1]
            if (
                row["progress"] != result["progress"]
                or row["environment_steps"] <= 0
                or not math.isfinite(result["elapsed"])
            ):
                raise ValueError("Invalid training progress")
            random.Random().setstate(result["rng"])
            best = min(
                (item for item in result["history"] if item["score"] is not None),
                default=None,
                key=lambda h: h["score"],
            )
            if (best is None) != (result["best"] is None):
                raise ValueError("Missing validation selection")
            if result["best"] is not None:
                doc, data = result["best"]
                if (
                    hashlib.sha256(data).hexdigest() != doc["sha256"]
                    or doc["progress"] > result["progress"]
                    or doc["progress"] != best["progress"]
                    or doc["mapping"] != result["signature"]
                    or doc["algorithm"] != name
                    or doc["updates"] <= 0
                    or doc["weights"]
                    != ("best_model.pt" if is_torch(name) else "best_model.pkl")
                ):
                    raise ValueError("Inconsistent selection")
            model = agent(result["config"], result["config"]["seed"])
            model.load_state_dict(result["agent"])
            if model.updates != row["optimizer_updates"]:
                raise ValueError("Optimizer progress disagrees with training history")
            result["prefix"] = prefix
            return result, model
        except (
            AttributeError,
            OverflowError,
            OSError,
            ValueError,
            RuntimeError,
            EOFError,
            TypeError,
            IndexError,
            KeyError,
            pickle.UnpicklingError,
        ):
            logger.exception("无法读取检查点 {}", path)
    raise ValueError(f"No complete checkpoint in {run}")

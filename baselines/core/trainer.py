"""Checkpoint boundaries are complete rollout batches, not individual optimizer steps."""

import gc
import hashlib
import json
import math
import os
import platform
import random
import shutil
import time
from collections import defaultdict
from contextlib import ExitStack

import numpy as np
import yaml
from loguru import logger

from baselines.evaluation.evaluator import evaluate
from baselines.simulation.simulator import MYLIGHT, Simulator, signature

from .config import ROOT, agent, family, is_torch
from .storage import (
    checkpoint,
    digest,
    export,
    journal_paths,
    latest,
    manifest,
    restore,
    restore_best,
    restore_journals,
    score,
    write,
)


def due(interval, progress, last, budget):
    return progress == budget or progress // interval > last // interval


def validation(run, model, cfg, progress, history, record):
    name = cfg["algorithm"]
    folder = run / "validation" / f"update_{progress:012}"
    folder.mkdir(parents=True, exist_ok=True)
    # Validation owns a distinct controller and SUMO process. Preserve global RNGs too.
    started = time.monotonic()
    py = random.getstate()
    np_state = np.random.get_state()
    if is_torch(name):
        import torch

        pt_state = torch.get_rng_state()
        if cfg["device"] == "cuda":
            cuda_state = torch.cuda.get_rng_state()
    try:
        export(folder, model, cfg, "candidate", progress)
        path = folder / "candidate_manifest.json"
        candidate = restore(path, manifest(path, name), cfg["validation_policy_seed"])
        report = evaluate(
            candidate, cfg, folder, cfg["validation_seeds"], validation=True
        )
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        if is_torch(name):
            torch.set_rng_state(pt_state)
            if cfg["device"] == "cuda":
                torch.cuda.set_rng_state(cuda_state)
    record["validation_seconds"] = time.monotonic() - started
    record["wall_seconds"] += record["validation_seconds"]
    value = score(report, cfg["validation_seeds"])
    best = min(
        (h["score"] for h in history if h["score"] is not None), default=math.inf
    )
    improved = value is not None and value < best
    history.append(
        {
            "progress": progress,
            "score": value,
            "report": report,
            "new_best": improved,
            "environment_steps": record["environment_steps"],
            "wall_seconds": record["wall_seconds"],
        }
    )
    if improved:
        export(run / "models", model, cfg, "best", progress)
    logger.info("[{}] 验证 ATT={} {}", name, value, "更新最佳模型" if improved else "")
    (folder / "data/metrics.json").replace(folder / "metrics.json")
    if not cfg["validation_csv"]:
        (folder / "data").rmdir()
    if not cfg["validation_simulation"]:
        shutil.rmtree(folder / "simulation")
    (folder / "candidate_manifest.json").unlink()
    for f in folder.glob("candidate_model.*"):
        f.unlink()
    gc.collect()


def rollout(model, envs, seeds, limit):
    model.reset()
    obs = [env.reset(seed) for env, seed in zip(envs, seeds, strict=True)]
    stats = defaultdict(list)
    for step in range(1, limit + 1):
        if len(obs) == 1:
            actions = model.act(obs[0], training=True)[None]
        else:
            actions = model.act_batch(obs, training=True)
        for env, action in zip(envs, actions, strict=True):
            env.send(action)
        nxt, ends = zip(*(env.receive() for env in envs))
        if len(set(ends)) != 1:
            raise RuntimeError("SUMO workers ended at different times")
        done = ends[0] or step == limit
        if len(obs) == 1:
            info = model.learn(obs[0], actions[0], nxt[0], done)
        else:
            info = model.learn_batch(obs, actions, list(nxt), done)
        for key, value in info.items():
            if not math.isfinite(value):
                raise FloatingPointError(f"{key}={value}")
            stats[key].append(float(value))
        obs = list(nxt)
        if done:
            break
    return {k: sum(v) / len(v) for k, v in stats.items()}, step * len(envs)


def save_selection(run, history):
    best = min(
        (v for v in history if v["score"] is not None),
        key=lambda x: x["score"],
        default={},
    )
    write(
        run / "validation/selection.json",
        {
            "metric": "ATT",
            "best_score": best.get("score"),
            "best_update": best.get("progress"),
            "history": history,
        },
    )


def train(run, cfg, resume=False, extend=None):
    from baselines.convergence import finish

    name = cfg["algorithm"]
    start = time.monotonic()
    rows, history = [], []
    journal_hash = hashlib.sha256()
    rng = random.Random(cfg["seed"])
    progress = env_steps = elapsed = 0
    if resume:
        state, model = latest(run, name)
        # A fallback may precede the last --extend-to. Keep the requested budget.
        cfg = {
            **state["config"],
            "budget": max(cfg["budget"], state["config"]["budget"]),
        }
        history, rows = state["history"], state["rows"]
        progress = state["progress"]
        elapsed = state["elapsed"]
        env_steps = rows[-1]["environment_steps"]
        rng.setstate(state["rng"])
        if extend is not None:
            if extend <= cfg["budget"] or (
                cfg["unit"] == "steps" and extend % cfg["workers"]
            ):
                raise ValueError(
                    "Extension must increase budget and match worker granularity"
                )
            cfg = {**cfg, "budget": extend}
        restore_best(run, state)
        if progress < cfg["budget"]:
            for name_to_remove in (
                "final_manifest.json",
                "final_model.pt",
                "final_model.pkl",
            ):
                (run / "models" / name_to_remove).unlink(missing_ok=True)
        save_selection(run, history)
        prefix = state.pop("prefix")
        journal_hash.update(prefix)
        restore_journals(run, prefix)
        logger.info("恢复训练日志，已确认 {} 条记录", len(rows))
        del prefix
    (run / "resolved_config.yaml").write_text(yaml.safe_dump(cfg))
    write(
        run / "environment.json",
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "uv_lock": digest(MYLIGHT / "uv.lock"),
            "mapping": signature(),
            "mylight": str(MYLIGHT),
        },
    )
    write(
        run / "source_info.json",
        {
            "algorithm": name,
            "family": family(name),
            "source": yaml.safe_load((ROOT / "references/sources.yaml").read_text())[
                name
            ],
        },
    )
    if not resume:
        model = agent(cfg, cfg["seed"])
    else:
        del state
        logger.info("[{}] 从 {} 恢复，已更新 {} 次", name, progress, model.updates)
    workers = cfg["workers"]
    budget = cfg["budget"]
    reserved = set(cfg["validation_seeds"] + cfg["evaluation_seeds"])

    def traffic_seed():
        while True:
            seed = rng.randrange(100000)
            if seed not in reserved:
                return seed

    logger.info(
        "算法={} 预算={} {} workers={} 设备={} 模式={} 目录={}",
        name,
        budget,
        cfg["unit"],
        workers,
        cfg["device"],
        "短测" if cfg["smoke"] else "正式",
        run,
    )
    with ExitStack() as stack:
        if cfg["tensorboard"]:
            from tensorboard.compat.proto.event_pb2 import Event
            from tensorboard.compat.proto.summary_pb2 import Summary
            from tensorboard.summary.writer.event_file_writer import EventFileWriter

            writer = EventFileWriter(str(run / "tensorboard"))
            stack.callback(writer.close)
        metrics_path, backup_path = journal_paths(run)
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "ab" if resume else "xb"
        journal = stack.enter_context(metrics_path.open(mode))
        backup = stack.enter_context(backup_path.open(mode))
        envs = [
            stack.enter_context(
                Simulator(
                    run if workers == 1 else run / "simulation" / f"env_{w}",
                    name,
                    cfg["seconds"],
                    training=True,
                    ild=cfg["output_ild"],
                    backend=cfg["backend"],
                )
            )
            for w in range(workers)
            if progress < budget
        ]
        while progress < budget:
            last = progress
            seeds = [traffic_seed() for _ in envs]
            length = cfg["seconds"] // 15
            if cfg["unit"] == "steps":
                length = min(length, (budget - progress) // workers)
            rollout_start = time.monotonic()
            metrics, n = rollout(model, envs, seeds, length)
            env_steps += n
            progress += n if cfg["unit"] == "steps" else 1
            now = elapsed + time.monotonic() - start
            row = dict(
                progress=progress,
                environment_steps=env_steps,
                agent_transitions=env_steps * 25,
                rollout_seconds=time.monotonic() - rollout_start,
                simulation_seconds=env_steps * 15,
                optimizer_updates=model.updates,
                wall_seconds=now,
                episodes=(len(rows) + 1) * workers,
                traffic_seeds=seeds,
                **metrics,
            )
            rows.append(row)
            logger.info(
                "[{}] 训练 {}/{} ({:.1%}) reward={:.3f} loss={} 更新={} 耗时={:.1f}s ETA={:.1f}s",
                name,
                progress,
                budget,
                progress / budget,
                row["reward"],
                row.get("loss"),
                model.updates,
                now,
                now * (budget - progress) / progress,
            )
            validate = model.updates > 0 and due(
                cfg["validation_interval"], progress, last, budget
            )
            if validate:
                validation(run, model, cfg, progress, history, row)
            if cfg["tensorboard"]:
                scalars = {k: v for k, v in metrics.items()}
                if validate and history[-1]["score"] is not None:
                    scalars["validation/ATT"] = history[-1]["score"]
                writer.add_event(
                    Event(
                        step=progress,
                        wall_time=time.time(),
                        summary=Summary(
                            value=[
                                Summary.Value(tag=k, simple_value=float(v))
                                for k, v in scalars.items()
                            ]
                        ),
                    )
                )
                writer.flush()
            line = (json.dumps(row, allow_nan=False) + "\n").encode()
            backup.write(line)
            journal.write(line)
            journal.flush()
            journal_hash.update(line)
            if (
                last == 0
                or validate
                or due(cfg["checkpoint_interval"], progress, last, budget)
            ):
                backup.flush()
                os.fsync(backup.fileno())
                os.fsync(journal.fileno())
                checkpoint(
                    run,
                    cfg,
                    {
                        "agent": model.state_dict(),
                        "config": cfg,
                        "signature": signature(),
                        "journal": (journal.tell(), journal_hash.hexdigest()),
                        "history": history,
                        "progress": progress,
                        "rng": rng.getstate(),
                        "elapsed": elapsed + time.monotonic() - start,
                    },
                )
                if validate or last == 0:
                    save_selection(run, history)
    if not model.updates:
        raise RuntimeError(
            "No optimizer step yet. Increase budget beyond learning warmup."
        )
    export(run / "models", model, cfg, "final", progress)
    summary = finish(run, cfg, history, rows)
    logger.info(
        "[{}] 训练结束 参数更新={} 收敛={} 目录={}",
        name,
        model.updates,
        summary["status"],
        run,
    )
    if not any(h["score"] is not None for h in history):
        raise RuntimeError("No valid validation ATT. See validation directory.")

"""Parallel, resumable USAR training and independent best-ATT evaluation."""

import argparse
import fcntl
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager

from experiment import (
    HERE,
    METHODS,
    digest,
    environment,
    make_case,
    prepare,
    read,
    sha,
    verify,
    write,
)


@contextmanager
def lock(path):
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Already running: {path}") from None
        yield


def execute(case, p, args, stop):
    name = case.name
    study = case.parents[1]
    env = environment(study, case, p)
    env["UNICORN_SCREEN_UNTIL"] = str(args.until)
    stage = case / "stages" / str(args.until)
    train = args.command == "train"
    log = case / ("console.log" if train else "evaluation.log")
    cmd = [sys.executable, "-B", "-u"]
    if train:
        cmd.extend([str(case / "source/entry.py"), "--until", str(args.until)])
    else:
        record = read(stage / "complete.json")
        if record["manifest_id"] != digest(read(case / "manifest.json")):
            raise ValueError("Wrong stage")
        ckpt = stage / (args.endpoint + ".pkl")
        if not ckpt.exists():
            raise ValueError(f"{name} has no {args.endpoint} model at {args.until}")
        key = dict(
            sha256=sha(ckpt),
            protocol=digest(p),
            iteration=record["best_update"] if args.endpoint == "best_att" else args.until,
        )
        if key["sha256"] != record["checkpoint_hashes"][ckpt.name]:
            raise ValueError("Changed checkpoint")
        output = study / "evaluations" / str(args.until) / name / args.endpoint
        if (output / "complete.json").exists():
            if read(output / "complete.json") != key:
                raise ValueError("Evaluation identity mismatch")
            print(f"[{name}] 已评测，复用结果", flush=True)
            return
        if output.exists():
            output.rename(output.with_name(output.name + f".partial_{time.time_ns()}"))
        cmd.extend(
            [str(case / "source/evaluate_entry.py"), "--checkpoint", str(ckpt), "--output", str(output)]
        )
    if stop.is_set():
        return
    launched_ns = time.time_ns()
    with log.open("a", buffering=1) as f:
        child = subprocess.Popen(
            cmd, cwd=case / "source", env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True
        )
        print(f"[{name}] {args.command} PID {child.pid} 日志 {log}", flush=True)
        last_state = None
        notice = 0
        started = time.monotonic()
        try:
            while child.poll() is None:
                if stop.wait(0.5):
                    return
                if not train:
                    count = len(list((output / "traffic").glob("seed_*.json")))
                    if count != last_state:
                        print(
                            f"[{name.upper()}] 评测种子 {count}/{len(p['config']['evaluation']['seeds'])}",
                            flush=True,
                        )
                        last_state = count
                    continue
                path = case / "progress.json"
                state = read(path) if path.exists() and path.stat().st_mtime_ns >= launched_ns else {}
                worker = case / "worker_0_progress.json"
                w = read(worker) if worker.exists() and worker.stat().st_mtime_ns >= launched_ns else {}
                n = state.get("computed_updates", 0)
                phase = state.get("phase", "启动中")
                if phase == "committed" and w.get("update", 0) > n:
                    phase = "sampling"
                phase = {
                    "committed": "检查点",
                    "sampling": "采样",
                    "updating": "更新",
                    "validation_start": "等待或执行验证",
                    "updated": "更新完成",
                    "validation_end": "验证完成",
                }.get(phase, phase)
                msg = f"[{name.upper()}] {phase} {n}/{args.until} ({100 * n / args.until:.1f}%) 已保存 {state.get('committed_updates', 0)}"
                if state.get("phase") == "validation_start":
                    done = len(
                        list(
                            (case / "train/validation" / f"update_{n:08d}" / "traffic").glob(
                                "seed_*.json"
                            )
                        )
                    )
                    msg += f" 验证种子 {done}/{len(p['config']['validation']['seeds'])}"
                if "reward" in state:
                    msg += f" reward={state['reward']:.3f}"
                if state.get("best_att") is not None:
                    msg += f" best ATT={state['best_att']:.2f} @ {state['best_update']}"
                if w.get("update", 0) > n:
                    msg += f" 采样第{w['update']}轮 worker0={w['simulation_seconds']:.0f}s"
                now = time.monotonic()
                if (phase, n) != last_state or now - notice >= 10:
                    print(msg + f" 用时{now - started:.0f}s", flush=True)
                    last_state = (phase, n)
                    notice = now
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
        if child.returncode:
            with log.open("rb") as tail:
                tail.seek(max(0, log.stat().st_size - 2000))
                raise RuntimeError(f"{name} failed, {log}\n" + tail.read().decode(errors="replace"))
    if train:
        record = read(stage / "complete.json")
        if record["completed_updates"] != args.until:
            raise ValueError("Wrong endpoint")
        best = (
            f"最佳验证 ATT={record['best_score']:.2f} @ {record['best_update']}"
            if record["best_score"] is not None
            else "暂无有效验证结果"
        )
        print(f"[{name}] 已完成 {args.until} 轮，{best}", flush=True)
    else:
        result = read(output / "data/metrics.json")
        if [row["seed"] for row in result["episodes"]] != p["config"]["evaluation"]["seeds"]:
            raise ValueError("Evaluation seeds differ")
        write(output / "complete.json", key)
        print(f"[{name}] 评测完成 ATT={result['aggregate']['ATT']['mean']}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["train", "evaluate", "analyze"])
    ap.add_argument("--methods", nargs="+", type=str.lower, choices=METHODS, default=list(METHODS))
    ap.add_argument("--parallel", type=int, choices=range(1, 6), default=5)
    ap.add_argument("--mode", choices=["train", "smoke", "fullcheck"], default="train")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--study")
    ap.add_argument(
        "--resume", action="store_true", help="Only resume an existing experiment, never create a new one"
    )
    ap.add_argument("--until", type=int)
    ap.add_argument("--endpoint", choices=["best_att", "final"], default="best_att")
    args = ap.parse_args()
    name = args.study or ("grid5_v1" if args.mode == "train" else args.mode)
    if not re.fullmatch("[A-Za-z0-9_-]+", name) or len(args.methods) != len(set(args.methods)):
        ap.error("Use a simple study name and unique methods")
    study = HERE / "results" / name
    if (args.resume or args.command != "train") and not (study / "protocol.json").is_file():
        ap.error("No such study")
    study.mkdir(parents=True, exist_ok=True)
    with lock(study / "prepare.lock"):
        if args.resume and any(
            not (study / "cases" / m / "manifest.json").exists() for m in args.methods
        ):
            ap.error("Requested method has no archived experiment. Check --study and --methods.")
        p = prepare(study, args.mode, args.device)
        if args.until is None:
            args.until = p["budget"]
        if not 1 <= args.until <= p["budget"]:
            ap.error("Invalid cumulative update")
        if args.command == "train":
            cases = [make_case(study, m, p) for m in args.methods]
        else:
            cases = [study / "cases" / m for m in args.methods]
    if args.command != "analyze":
        stop = threading.Event()

        def job(case):
            if stop.is_set():
                return
            with lock(case / "case.lock"):
                verify(case / "source", read(case / "manifest.json")["source_hashes"])
                execute(case, p, args, stop)

        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            try:
                for task in as_completed([pool.submit(job, c) for c in cases]):
                    task.result()
            except BaseException:
                stop.set()
                raise
    from analyze import summarize

    summarize(study, p, args)


if __name__ == "__main__":

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        print("已中断，可用相同训练命令从最近完整检查点恢复。")
        sys.exit(130)

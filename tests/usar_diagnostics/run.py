"""Launch independent, reproducible Grid5 diagnostics. See README.md."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "tests/traffic_suite/results/screen_v1/cases/unicorn"
STAGE = BASE / "stages/1500"
CKPT = STAGE / "best_att.pkl"
SHARED = ROOT / "tests/traffic_phase_branches"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def protocol(smoke):
    record = json.loads((STAGE / "complete.json").read_text())
    digest = sha(CKPT)
    if record["best_update"] != 1050 or record["checkpoint_hashes"][CKPT.name] != digest:
        raise ValueError("Expected the original round 1050 checkpoint")
    settings = json.loads((BASE / "settings.json").read_text())
    if settings["sumo"]["backend"] != "libsumo":
        raise ValueError("Only libsumo is supported")
    settings["evaluation"]["checkpoint"] = str(CKPT)
    sources = [
        ROOT / "maps/net_simu_generator.py",
        SHARED / "measurements.py",
        *HERE.glob("*.py"),
        *ROOT.glob("*.py"),
    ]
    for sub in ("env", "models", "maps/grid_network_5_5"):
        sources.extend(
            p
            for p in (ROOT / sub).rglob("*")
            if p.is_file() and p.suffix in {".py", ".xml", ".json", ".sumocfg"}
        )
    return dict(
        settings=settings,
        checkpoint=str(CKPT),
        checkpoint_sha256=digest,
        best_update=1050,
        source_hashes={str(p.relative_to(ROOT)): sha(p) for p in sources},
        policy_seed=21,
        seeds=list(range(65201, 65203 if smoke else 65211)),
        seconds=450 if smoke else 3600,
        times=[300] if smoke else [600, 1200, 1800, 2400, 3000],
        horizons=[15, 30, 60, 120],
        ppo_updates=0,
    )


def worker(folder, config, seed):
    os.chdir(ROOT)
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        UNICORN_SETTINGS_JSON=json.dumps(config["settings"]),
    )
    os.environ.setdefault("SUMO_HOME", str(ROOT.parent / "software/sumo-1.16.0"))
    os.environ["PATH"] = os.environ["SUMO_HOME"] + "/bin:" + os.environ["PATH"]
    sys.path[1:1] = [str(ROOT), str(SHARED)]
    from simulate import execute

    started = time.monotonic()
    result = execute(folder, config, seed)
    save(folder / "complete.json", dict(**result, elapsed_s=time.monotonic() - started))


def launch(folder, config, jobs):
    todo = []
    for seed in config["seeds"]:
        path = folder / str(seed)
        if (path / "complete.json").is_file():
            print(f"{seed} 已完成，跳过")
        else:
            todo.append(seed)
    live = {}
    try:
        while todo or live:
            while todo and len(live) < jobs:
                seed = todo.pop(0)
                path = folder / str(seed)
                if path.exists():
                    path.rename(folder / f"incomplete_{seed}_{time.time_ns()}")
                path.mkdir()
                with (path / "run.log").open("w") as log:
                    live[seed] = subprocess.Popen(
                        [
                            sys.executable,
                            "-B",
                            "-u",
                            str(HERE / "run.py"),
                            "--worker",
                            str(seed),
                            "--name",
                            folder.name,
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                print(f"{seed} 开始，日志见 {path}/run.log", flush=True)
            for seed, process in list(live.items()):
                if process.poll() is None:
                    continue
                del live[seed]
                path = folder / str(seed)
                if process.returncode or not (path / "complete.json").is_file():
                    raise RuntimeError(f"{seed} failed\n" + (path / "run.log").read_text()[-2400:])
                print(f"{seed} 完成，剩余 {len(todo) + len(live)}", flush=True)
            time.sleep(0.25)
    finally:
        for process in live.values():
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            process.wait()


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=4, help="同时运行的交通种子数")
    p.add_argument("--pilot", action="store_true", help="单种子完整 3600 秒测试")
    p.add_argument("--smoke", action="store_true", help="两个种子各运行 450 秒")
    p.add_argument("--name", help="结果子目录，默认 grid5_v1 或 smoke")
    p.add_argument("--summarize-only", action="store_true", help="仅重新汇总已有数据")
    p.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.pilot and args.smoke:
        p.error("Choose either --pilot or --smoke")
    name = args.name or ("smoke" if args.smoke else "pilot" if args.pilot else "grid5_v1")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or not 1 <= args.jobs <= 10:
        p.error("Invalid study name or jobs (1 to 10)")
    folder = HERE / "results" / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "protocol.json"
    if args.worker is not None:
        worker(folder / str(args.worker), json.loads(manifest.read_text()), args.worker)
        return
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.summarize_only:
            config = json.loads(manifest.read_text())
        else:
            config = protocol(args.smoke)
            if args.pilot:
                config["seeds"] = [65200]
            if manifest.exists() and json.loads(manifest.read_text()) != config:
                p.error("代码或参数已变，请指定新的 --name 以保留原始实验")
            save(manifest, config)
            launch(folder, config, args.jobs)
        from report import summarize

        summarize(folder, config)
        print("分析完成", folder / "report.md")


if __name__ == "__main__":
    main()

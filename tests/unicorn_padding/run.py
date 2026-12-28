"""Run/resume the frozen one-worker Unicorn experiment, or evaluate its best weights."""
import argparse
import fcntl
import json
from importlib.metadata import version
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = HERE / "results"


def snapshot(native, rounds, smoke):
    """Publish a complete source/config tree atomically before starting Ray."""
    with tempfile.TemporaryDirectory(dir=native.parent) as tmp:
        tree = Path(tmp) / "native"
        tree.mkdir()
        for path in ROOT.glob("*.py"):
            shutil.copy2(path, tree / path.name)
        for name in ("env", "models", "maps"):
            shutil.copytree(ROOT / name, tree / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "ild.out"))
        (tree / "env/matsc.py").rename(tree / "env/native_matsc.py")
        shutil.copy2(HERE / "padded_env.py", tree / "env/matsc.py")

        config = yaml.safe_load((ROOT / "config.yaml").read_text())
        config.update(ppo_variant="unicorn", clipping="fixed_clipping", aes=False, advanced_vae=False)
        config["training"] = dict(mode="single", seed=config["training"]["seed"],
                                  networks=[dict(name="grid_network_5_5", workers=1)])
        if rounds is not None:
            config["max_episodes"] = rounds
        config["early_stopping"]["enabled"] = False
        if smoke:
            config["validation"].update(interval=1, num_seeds=1, seeds=[21001], max_steps=300)
            config["evaluation"].update(seeds=[51001], max_steps=300)
            config["checkpoints"]["interval"] = 1
        (tree / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

        # Only the copied training loop gains a stage checkpoint/return. The
        # full budget remains frozen in its contract even at an interim stop.
        path = tree / "training.py"
        source = path.read_text()
        marker = "            if validate_now or completed % TRAIN_PARAMS.CHECKPOINT_INTERVAL == 0:"
        if source.count(marker) != 1:
            raise RuntimeError("Training checkpoint hook changed; review the staged runner.")
        hook = """            if completed == int(os.environ["PADDING_UNTIL"]) and completed < INPUT_PARAMS.MAX_EPISODES:
                save_boundary()
                print(f'[Stage] saved at update {completed}', flush=True)
                return run
"""
        path.write_text(source.replace(marker, hook + marker))
        (tree / "study.json").write_text(json.dumps(dict(smoke=smoke)))
        tree.rename(native)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, help="Directory name inside tests/unicorn_padding/results")
    parser.add_argument("--rounds", type=int, help="Full training budget, frozen on first launch")
    parser.add_argument("--until", type=int, help="Stop at this cumulative update within the full budget")
    parser.add_argument("--smoke", action="store_true", help="Short validation and evaluation protocol for checks")
    parser.add_argument("--evaluate", metavar="NETWORK", help="Evaluate this study's best checkpoint")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.study) or (args.rounds is not None and args.rounds < 1):
        parser.error("Use a simple study name and a positive round count")
    study = OUTPUT / args.study
    study.mkdir(parents=True, exist_ok=True)
    lock = (study / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.exit(1, "Study is already in use\n")
    native = study / "native"
    if not native.exists():
        if args.evaluate:
            parser.error("Study not found")
        snapshot(native, args.rounds, args.smoke)
    config = yaml.safe_load((native / "config.yaml").read_text())
    budget = config["max_episodes"]
    if args.rounds not in (None, budget) or args.smoke != json.loads((native / "study.json").read_text())["smoke"]:
        parser.error("Budget and smoke mode must match the frozen study")
    until = budget if args.until is None else args.until
    if not 1 <= until <= budget:
        parser.error("--until must be between 1 and the full budget")
    checkpoints = sorted((native / "train_outputs/Unicorn").glob("*/models/checkpoints/checkpoint_????????.pkl"))
    run = checkpoints[-1].parents[2] if checkpoints else None
    env = dict(os.environ, PYTHONPATH=str(native), PYTHONDONTWRITEBYTECODE="1", PADDING_UNTIL=str(until))
    env.pop("UNICORN_SETTINGS_JSON", None)
    env["RAY_ADDRESS"] = "local"
    if args.evaluate:
        if not run or not (run / "models/best_model.pkl").is_file():
            parser.error("No selected best checkpoint; complete a validation first")
        config["evaluation"].update(algorithm="Unicorn", network=args.evaluate,
                                    checkpoint=str(run / "models/best_model.pkl"))
        env["UNICORN_SETTINGS_JSON"] = json.dumps(config)
        env["CUDA_VISIBLE_DEVICES"] = ""
        command = ["evaluator_rl.py"]
    else:
        completed = int(checkpoints[-1].stem.split("_")[-1]) if run else 0
        print(f"[Study] {study} | Unicorn grid5x5 | workers=1 | movements=36 phases=12 | "
              f"committed={completed} target={until} budget={budget}", flush=True)
        final_report_pending = completed == budget and not (run / "convergence/summary.json").exists()
        if completed >= until and not final_report_pending:
            print("Requested stage already committed.", flush=True)
            return
        command = ["driver_unicorn.py"]
        if run:
            command += ["--resume-run", str(run)]
    if version("ray") == "2.3.1" and version("pydantic").split(".")[0] == "2":
        compat = HERE / ".ray-compat"
        if not (compat / "pydantic").is_dir():
            parser.error("Install the test-only Ray dependency as described in README.md")
        env["PYTHONPATH"] = os.pathsep.join([str(native), str(compat)])
    os.chdir(native)
    os.set_inheritable(lock.fileno(), True)
    os.execve(sys.executable, [sys.executable, "-B", "-u", *command], env)


if __name__ == "__main__":
    main()

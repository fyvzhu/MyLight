"""Run independent Grid5 F1 and V2 studies. Each case owns six SUMO workers."""

import argparse
import re
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from experiment import HERE, METHODS, load, make_case, prepare, read, verify
from report import summarize

runner = load("run")
_output_lock = threading.Lock()


def progress_line(*args, **kwargs):
    # Prevent simultaneous case progress messages from sharing one terminal line.
    with _output_lock:
        print(*args, **kwargs)


runner.print = progress_line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate", "analyze"])
    parser.add_argument("--methods", nargs="+", type=str.lower, choices=METHODS, default=list(METHODS))
    parser.add_argument("--parallel", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--mode", choices=["train", "smoke", "fullcheck"], default="train")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--study")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until", type=int)
    parser.add_argument("--endpoint", choices=["best_att", "final"], default="best_att")
    args = parser.parse_args()
    name = args.study or ("grid5_v2" if args.mode == "train" else args.mode)
    if not re.fullmatch("[a-zA-Z0-9_-]+", name) or len(set(args.methods)) != len(args.methods):
        parser.error("Invalid study name or repeated method")
    study = HERE / "results" / name
    if (args.resume or args.command != "train") and not (study / "protocol.json").exists():
        parser.error("No such V2 study")
    study.mkdir(parents=True, exist_ok=True)
    with runner.lock(study / "prepare.lock"):
        p = prepare(study, args.mode, args.device)
        if args.until is None:
            args.until = p["budget"]
        if not 1 <= args.until <= p["budget"]:
            parser.error("Invalid cumulative updates")
        cases = [study / "cases" / m for m in args.methods]
        if args.resume and any(not (c / "manifest.json").exists() for c in cases):
            parser.error("Missing method. Check --study and --methods.")
        if args.command == "train":
            cases = [make_case(study, m, p) for m in args.methods]
    if args.command != "analyze":
        stop = threading.Event()

        def start(case):
            with runner.lock(case / "case.lock"):
                if not stop.is_set():
                    verify(case / "source", read(case / "manifest.json")["source_hashes"])
                    runner.execute(case, p, args, stop)

        with ThreadPoolExecutor(max_workers=args.parallel) as pool:
            try:
                for task in as_completed([pool.submit(start, case) for case in cases]):
                    task.result()
            except BaseException:
                stop.set()
                raise
    summarize(study, p, args)


if __name__ == "__main__":

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        print("已中断。训练用 --resume，评测重新执行原命令。")
        sys.exit(130)

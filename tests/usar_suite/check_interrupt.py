"""Interrupt an owned smoke run during round 2 and verify rollback and restart."""

import json
import signal
import subprocess
import sys
import time

from experiment import HERE, read, sha


def main():
    name = f"interrupt_{time.time_ns()}"
    base = [
        sys.executable,
        "-B",
        "-u",
        str(HERE / "run.py"),
        "train",
        "--study",
        name,
        "--mode",
        "smoke",
        "--device",
        "cpu",
        "--methods",
        "e3",
    ]
    case = HERE / "results" / name / "cases/e3"
    progress = case / "progress.json"
    first = case / "train/models/checkpoints/checkpoint_00000001.pkl"
    with subprocess.Popen(base) as proc:
        start = time.monotonic()
        while proc.poll() is None:
            if time.monotonic() - start > 240:
                proc.send_signal(signal.SIGINT)
                raise TimeoutError("Smoke training did not reach the second round")
            if progress.exists():
                row = read(progress)
                if row["phase"] == "validation_start" and row["computed_updates"] == 2:
                    assert row["committed_updates"] == 1
                    digest = sha(first)
                    proc.send_signal(signal.SIGINT)
                    break
            time.sleep(0.05)
        assert proc.wait(timeout=40) == 130
    assert first.exists() and sha(first) == digest
    assert not (case / "stages/2/complete.json").exists()
    subprocess.run([*base, "--resume"], check=True)
    assert sha(first) == digest
    history = [json.loads(line) for line in (case / "training.jsonl").read_text().splitlines()]
    assert [r["completed_updates"] for r in history] == [1, 2]
    assert "[Resume] completed updates=1" in (case / "console.log").read_text()
    assert read(case / "stages/2/complete.json")["completed_updates"] == 2
    print("Real SIGINT and restart passed, no duplicates")


if __name__ == "__main__":
    main()

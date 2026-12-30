"""One MyLight SUMO process per environment. No learner frameworks cross the pipe."""

import hashlib
import json
import os
import subprocess
import sys
from multiprocessing import Pipe
from pathlib import Path

import numpy as np

from run_paths import PROJECT_ROOT as MYLIGHT

GRID = "grid_network_5_5"
MAP = MYLIGHT / "maps" / GRID
NET = MAP / f"{GRID}.net.xml"


def signature():
    cfg = (MAP / f"{GRID}_config.json").read_bytes()
    return {
        "network": GRID,
        "tls": list(json.loads(cfg)),
        "decision_seconds": 15,
        "yellow_seconds": 5,
        "sumo": "1.16.0",
        "net_sha256": hashlib.sha256(NET.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(cfg).hexdigest(),
    }


class SimulationError(RuntimeError):
    def __init__(self, code, msg):
        self.code = code
        super().__init__(msg)


class Simulator:
    """Use trusted local Python peers and a private inherited pipe, never a TCP pickle server."""

    def __init__(
        self,
        directory,
        algorithm,
        seconds,
        *,
        training=False,
        ild=False,
        job=None,
        backend="libsumo",
        csv=True,
    ):
        if backend not in ("libsumo", "traci") or seconds < 1:
            raise ValueError("invalid SUMO configuration")
        parent, child = Pipe()
        self.pipe = parent
        env = os.environ.copy()
        env.pop("MYLIGHT_API_KEY", None)
        env.pop("MYLIGHT_EVENT_FD", None)
        env.pop("UNICORN_SETTINGS_JSON", None)
        env.setdefault("SUMO_HOME", str(MYLIGHT.parent / "software/sumo-1.16.0"))
        env["PATH"] = env["SUMO_HOME"] + "/bin:" + env["PATH"]
        env.pop("PYTHONPATH", None)
        env["CUDA_VISIBLE_DEVICES"] = ""
        args = {
            "directory": str(Path(directory).resolve()),
            "algorithm": algorithm,
            "seconds": seconds,
            "training": training,
            "ild": ild,
            "job": str(job) if job else None,
            "backend": backend,
            "csv": csv,
        }
        with child:
            self.proc = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "baselines.simulation.worker",
                    str(child.fileno()),
                    json.dumps(args),
                ],
                cwd=MYLIGHT,
                env=env,
                pass_fds=(child.fileno(),),
                stdout=subprocess.DEVNULL,
            )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pipe.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    def _receive(self):
        try:
            code, result = self.pipe.recv()
        except (EOFError, ConnectionResetError) as exc:
            raise RuntimeError(
                f"SUMO child stopped unexpectedly, exit={self.proc.poll()}"
            ) from exc
        if code:
            raise SimulationError(code, result)
        return result

    def receive(self):
        dynamic, done = self._receive()
        return {**self.static, **dynamic}, done

    def reset(self, seed):
        self.pipe.send(("reset", int(seed)))
        self.static, dynamic = self._receive()
        for array in self.static.values():
            array.setflags(write=False)
        return {**self.static, **dynamic}

    def send(self, actions):
        a = np.asarray(actions)
        if a.shape != (25,) or a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= 5:
            raise ValueError("Grid5 requires 25 integer phase indices in [0, 4]")
        self.pipe.send(("step", a.tolist()))

    def step(self, actions):
        self.send(actions)
        return self.receive()

    def report(self):
        self.pipe.send(("report", None))
        return self._receive()

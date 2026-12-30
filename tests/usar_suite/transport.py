"""Six persistent CPU processes, with the same native Runner and RNG contract as Ray."""

import os
import pickle
import signal
import socket
import subprocess
import sys
import traceback
from multiprocessing.connection import Connection as Pipe
from types import SimpleNamespace


class Connection(Pipe):
    # Plain pickle keeps CPU tensors inline on this private socket, including on restore.
    def send(self, value):
        self.send_bytes(pickle.dumps(value, protocol=5))

    def recv(self):
        return pickle.loads(self.recv_bytes())


def serve(fd):
    pipe = Connection(fd)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from runner_unicorn import Runner

    base = Runner.__ray_metadata__.modified_class.__ray_actor_class__
    try:
        worker = base(*pipe.recv())
        while True:
            name, args = pipe.recv()
            value = getattr(worker, name)(*args)
            pipe.send((True, value))
            del value
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        pipe.send((False, traceback.format_exc()))
        raise


class Worker:
    def __init__(self, index, run):
        a, b = socket.socketpair()
        self.conn = Connection(a.detach())
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        with b:
            self.proc = subprocess.Popen(
                [sys.executable, "-B", "-u", __file__, str(b.fileno())], env=env, pass_fds=(b.fileno(),)
            )
        self.conn.send((index, run))
        self.index = index

    def __getattr__(self, name):
        if name not in ("job", "sampling_state", "restore_sampling_state"):
            raise AttributeError(name)

        def send(*args):
            self.conn.send((name, args))
            return self

        return SimpleNamespace(remote=send)

    def receive(self):
        try:
            ok, value = self.conn.recv()
        except EOFError as exc:
            raise RuntimeError(f"Worker {self.index} exited, check console.log") from exc
        if not ok:
            raise RuntimeError(value)
        return value

    def close(self):
        self.conn.close()
        if self.proc.poll() is None:
            self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def install(driver, training):
    driver.Runner = SimpleNamespace(remote=Worker)
    training.ray = SimpleNamespace(
        init=lambda **kw: None,
        get=lambda jobs: [w.receive() for w in jobs],
        kill=lambda w: w.close(),
        is_initialized=lambda: False,
    )


if __name__ == "__main__":
    serve(int(sys.argv[1]))

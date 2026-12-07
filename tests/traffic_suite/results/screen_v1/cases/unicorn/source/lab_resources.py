"""Crash-safe inter-process resource leases. No random numbers are consumed."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time


@contextmanager
def lease(kind, slots=None):
    study = os.environ.get('UNICORN_LAB_STUDY')
    if not study:
        yield; return
    slots = slots or {'sample': 2, 'gpu': 1, 'validation': 1}[kind]
    root = Path(study)/'resource_locks'; root.mkdir(exist_ok=True)
    handles = [(root/f'{kind}_{i}.lock').open('a+') for i in range(slots)]
    held = None; start = time.monotonic()
    try:
        while held is None:
            for f in handles:
                try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError: continue
                held = f; break
            if held is None: time.sleep(.1)
        if time.monotonic()-start > 1:
            print(f'[Resource] {kind} waited {time.monotonic()-start:.1f}s', flush=True)
        yield
    finally:
        if held is not None: fcntl.flock(held, fcntl.LOCK_UN)
        for f in handles: f.close()

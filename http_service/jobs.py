"""One event loop owns the job database and all worker process groups."""
import asyncio
import fcntl
import json
import os
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager, suppress
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from loguru import logger

from . import settings


MAX_BYTES = 1024 ** 3
MAX_JSON = 4 * 1024 ** 2
FAILURES = {2: "scene_incompatible", 3: "invalid_demand", 4: "algorithm_unavailable"}


class WorkerFailure(Exception):
    pass


async def disk_work(function, *args):
    """Join cancelled writes before a caller can close or delete their inputs."""
    stop = threading.Event()
    task = asyncio.create_task(asyncio.to_thread(function, stop, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        stop.set()
        await asyncio.gather(task, return_exceptions=True)
        raise


def copy_stream(stop, src, dst):
    while chunk := src.read(1024 ** 2):
        if stop.is_set():
            raise InterruptedError("Transfer cancelled")
        dst.write(chunk)


def package(stop, directory, params, elapsed):
    """Build the archive from the protocol allowlist, then discard intermediates."""
    manifest = {field: params[field] for field in ("algorithms", "begin", "end", "replay_seed")}
    manifest.update(job_id=directory.name, sumo_version="1.16.0", elapsed_seconds=elapsed)
    metadata = json.dumps(manifest, allow_nan=False).encode()
    names = ["scenario/network.net.xml", "scenario/traffic.rou.xml"]
    if (directory / "scenario/stops.add.xml").exists():
        names.append("scenario/stops.add.xml")
    replay_dir = f"seed_{params['replay_seed']}"
    for key in params["algorithms"]:
        names.extend(f"{key}/{name}" for name in ("metrics.json", "traffic.csv", "trip.csv"))
        names.extend(f"{key}/{replay_dir}/{key}.{ext}" for ext in ("tls.add.xml", "sumocfg"))
    size = len(metadata)
    if size > MAX_JSON:
        raise ValueError("Manifest exceeds 4 MiB")
    output = directory / "results.tmp"
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("manifest.json", metadata)
        for name in names:
            path = directory / name
            length = path.stat().st_size
            size += length
            if (not path.is_file() or path.resolve() != path or not length or size > MAX_BYTES
                    or (name.endswith(".json") and length > MAX_JSON)):
                raise ValueError(f"Invalid result file or size: {name}")
            with path.open("rb") as src, archive.open(name, "w") as dst:
                copy_stream(stop, src, dst)
    if output.stat().st_size > MAX_BYTES:
        raise ValueError("Result archive exceeds 1 GiB")
    for path in directory.iterdir():
        if path != output:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()


def kill_group(pid):
    with suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


class Jobs:
    def __init__(self):
        self.root = settings.WORK.resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = (self.root / "service.lock").open("a")
        # A second server would have its own semaphore and misidentify live jobs as stale.
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.slots = asyncio.Semaphore(settings.CONFIG["max_parallel_algorithms"])
        self.tasks = {}
        self.stopping = set()
        self.downloads = Counter()
        self.db = sqlite3.connect(self.root / "jobs.sqlite3", isolation_level=None)
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, token TEXT UNIQUE NOT NULL, status TEXT NOT NULL,
                code TEXT, finished REAL
            );
            CREATE TABLE IF NOT EXISTS events (
                job TEXT REFERENCES jobs(id) ON DELETE CASCADE,
                seq INTEGER, data TEXT NOT NULL, PRIMARY KEY (job, seq)
            );
        """)

    async def start(self):
        for path in self.root.glob(".incoming-*"):
            if re.fullmatch(r"\.incoming-[0-9a-f]{32}", path.name):
                await asyncio.to_thread(shutil.rmtree, path)
        interrupted = [row[0] for row in self.db.execute("SELECT id FROM jobs WHERE finished IS NULL")]
        if interrupted:
            # Match the worker's actual invocation rather than trusting a potentially reused PID.
            directories = {os.fsencode(self.root / job) for job in interrupted}
            for proc in Path("/proc").glob("[0-9]*"):
                with suppress(OSError):
                    args = (proc / "cmdline").read_bytes().split(b"\0")
                    if (len(args) > 5 and args[1:3] == [b"-B", b"-m"]
                            and args[3] in (b"http_service.worker", b"baselines.evaluation.service_worker")
                            and args[4] in directories
                            and os.getpgid(int(proc.name)) == int(proc.name)):
                        kill_group(int(proc.name))
            for job in interrupted:
                await self.finish(job, "failed", "interrupted")
        await self.expire()
        self.cleaner = asyncio.create_task(self.cleanup_loop())

    async def close(self):
        self.cleaner.cancel()
        await asyncio.gather(self.cleaner, *(self.cancel(job) for job in list(self.tasks)),
                             return_exceptions=True)
        self.db.close()
        self.lock.close()

    async def expire(self):
        await asyncio.to_thread(settings.expire_worker_logs, settings.SERVICE / "log")
        cutoff = time.time() - 3600 * settings.CONFIG["result_retention_hours"]
        for (job,) in self.db.execute("SELECT id FROM jobs WHERE finished <= ?", (cutoff,)).fetchall():
            if self.downloads[job]:
                continue
            # Remove the directory and the public handle together on this loop.
            # Any interrupted deletion is completed by the next startup.
            trash = self.root / (".incoming-" + uuid4().hex)
            directory = self.root / job
            if directory.exists():
                directory.rename(trash)
            self.db.execute("DELETE FROM jobs WHERE id = ?", (job,))
            if trash.exists():
                await asyncio.to_thread(shutil.rmtree, trash)

    @contextmanager
    def downloading(self, job):
        self.downloads[job] += 1
        try:
            yield
        finally:
            self.downloads[job] -= 1
            if not self.downloads[job]:
                del self.downloads[job]

    async def cleanup_loop(self):
        while True:
            await asyncio.sleep(60)
            try:
                await self.expire()
            except Exception:
                logger.exception("清理过期评测失败")

    def lookup(self, token):
        return self.db.execute("SELECT id, status FROM jobs WHERE token = ?", (token,)).fetchone()

    def submit(self, token, job, params, labels, incoming):
        # Reserve the ID first. A crash before rename leaves a recoverable
        # interrupted job and a staging directory, never an untracked job tree.
        self.db.execute("INSERT INTO jobs(id, token, status) VALUES(?, ?, 'queued')", (job, token))
        try:
            incoming.rename(self.root / job)
        except OSError:
            self.db.execute("DELETE FROM jobs WHERE id=?", (job,))
            raise
        task = asyncio.create_task(self.run(job, params, labels))
        self.tasks[job] = task
        task.add_done_callback(lambda _: self.tasks.pop(job, None))
        logger.info("已提交评测 job={} algorithms={}", job, params["algorithms"])

    def status(self, job):
        row = self.db.execute("SELECT status, code FROM jobs WHERE id = ?", (job,)).fetchone()
        if row:
            return {"status": row[0], **({"code": row[1]} if row[1] else {})}

    def events(self, job, after):
        rows = self.db.execute("SELECT seq, data FROM events WHERE job = ? AND seq > ? ORDER BY seq",
                               (job, after))
        items = [dict(seq=seq, **json.loads(data)) for seq, data in rows]
        return {"events": items, "next_seq": items[-1]["seq"] if items else after}

    async def finish(self, job, status, code=None):
        if status != "succeeded":
            try:
                await asyncio.to_thread(shutil.rmtree, self.root / job)
            except FileNotFoundError:
                pass
            except OSError:
                logger.exception("清理任务工作目录失败 job={}", job)
        self.db.execute("UPDATE jobs SET status=?, code=?, finished=? WHERE id=? AND finished IS NULL",
                        (status, code, time.time(), job))
        logger.info("评测结束 job={} status={} code={}", job, status, code)

    async def cancel(self, job):
        task = self.tasks.get(job)
        if task:
            if job not in self.stopping:
                self.stopping.add(job)
                task.cancel()
            await asyncio.gather(asyncio.shield(task), return_exceptions=True)
            self.stopping.discard(job)
            # Cancellation can also happen before the coroutine runs its first line.
            if self.status(job)["status"] in ("queued", "running"):
                await self.finish(job, "cancelled")

    async def run(self, job, params, labels):
        try:
            await asyncio.wait_for(self.evaluate(job, params, labels), settings.CONFIG["job_timeout_seconds"])
            (self.root / job / "results.tmp").replace(self.root / job / "results.zip")
            await self.finish(job, "succeeded")
        except asyncio.CancelledError:
            await self.finish(job, "cancelled")
        except asyncio.TimeoutError:
            await self.finish(job, "failed", "timeout")
        except WorkerFailure as exc:
            await self.finish(job, "failed", str(exc))
        except Exception:
            logger.exception("评测异常 job={}", job)
            await self.finish(job, "failed", "internal_error")

    async def evaluate(self, job, params, labels):
        # Fail early on incompatible model inputs even if the client put
        # every rule first. Keep the original order in the public manifest.
        rl = {item["id"] for item in settings.CONFIG.get("algorithms", []) if item["kind"] == "rl"}
        rl.update(settings.CONFIG.get("baselines", {}).get("algorithms", {}))
        workers = {key: asyncio.create_task(self.worker(job, key, labels[key], params["seeds"]))
                   for key in sorted(params["algorithms"], key=lambda key: key not in rl)}
        try:
            # Only cancel in finally. A second cancel while a worker is reaping
            # its group would interrupt wait() and leave a zombie.
            times = await asyncio.gather(*(asyncio.shield(task) for task in workers.values()))
        finally:
            # A worker failure must stop the rest, including algorithms waiting for a slot.
            for task in workers.values():
                task.cancel()
            await asyncio.gather(*workers.values(), return_exceptions=True)
        await disk_work(package, self.root / job, params, dict(zip(workers, times)))

    def publish(self, job, **data):
        self.db.execute("""INSERT INTO events(job, seq, data)
                           SELECT ?, COALESCE(MAX(seq), 0) + 1, ? FROM events WHERE job = ?""",
                        (job, json.dumps(data, ensure_ascii=False), job))

    async def worker(self, job, key, label, seeds):
        async with self.slots:
            self.db.execute("UPDATE jobs SET status='running' WHERE id=?", (job,))
            start = time.monotonic()
            model = settings.baseline_manifest(key)
            module = "baselines.evaluation.service_worker" if model else "http_service.worker"
            command = [sys.executable, "-B", "-m", module, str(self.root / job), key]
            # SUMO output can contain user-controlled strings. Only the private
            # channel is parsed, and its messages are rebuilt from validated fields.
            reader, writer = socket.socketpair()
            with reader, writer:
                reader.setblocking(False)
                fd = writer.fileno()
                env = {**os.environ, "MYLIGHT_EVENT_FD": str(fd)}
                env.setdefault("OMP_NUM_THREADS", "1")
                env.pop("MYLIGHT_API_KEY", None)
                if model:
                    env.pop("PYTHONPATH", None)
                    env.update(MYLIGHT_MODEL_MANIFEST=str(model),
                               CUDA_VISIBLE_DEVICES="")
                process = subprocess.Popen(command, cwd=settings.ROOT, start_new_session=True,
                                           pass_fds=(fd,), env=env)
                writer.close()
                try:
                    self.publish(job, kind="algorithm_started", algorithm_id=key, completed=0,
                                 total=len(seeds), message=f"{label} 开始单次评测，随机种子 {seeds[0]}。")
                    await self.progress(reader, job, key, label, seeds)
                    code = await asyncio.to_thread(process.wait)
                    if code:
                        logger.error("评测进程退出 job={} algorithm={} code={}", job, key, code)
                        raise WorkerFailure(FAILURES.get(code, "internal_error"))
                    return time.monotonic() - start
                finally:
                    if process.poll() is None or process.returncode:
                        kill_group(process.pid)
                        await asyncio.to_thread(process.wait)

    async def progress(self, sock, job, key, label, seeds):
        stream, transport = await asyncio.open_connection(sock=sock)
        completed = 0
        try:
            async for line in stream:
                event = json.loads(line)
                if (completed >= len(seeds) or event.get("kind") != "seed_completed"
                        or event.get("algorithm_id") != key or event.get("total") != len(seeds)
                        or event.get("completed") != completed + 1 or event.get("seed") != seeds[completed]):
                    continue
                completed += 1
                self.publish(job, kind="seed_completed", algorithm_id=key, seed=seeds[completed - 1],
                             completed=completed, total=len(seeds), message=f"{label} 已完成评测。")
        finally:
            transport.close()
            await transport.wait_closed()

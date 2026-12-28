"""Exercise the HTTP protocol, persistent state and real child process lifecycle."""
import asyncio
import io
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import uvicorn

from http_service import jobs, main, settings


PARAMETERS = dict(scene_mode="external", algorithms=["a", "b"], seeds=[42],
                  begin=0, end=3600, replay_seed=42, export_tls=True)

# Replace only the expensive simulator. Exercise the same interpreter, cwd,
# process group, progress channel and artifact boundaries as the real worker.
WORKER = """
import json, os, subprocess, sys, time
from pathlib import Path
job = Path(sys.argv[1])
key = sys.argv[2]
base = job / key
base.mkdir()
data = (job / 'scenario/traffic.rou.xml').read_bytes()
if data == b'bad':
    sys.exit(3)
if data == b'wait':
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    (base / 'pids').write_text(f'{os.getpid()} {child.pid}')
    time.sleep(60)
events = os.fdopen(int(os.environ['MYLIGHT_EVENT_FD']), 'w')
for n, seed in enumerate(json.loads((job / 'parameters.json').read_bytes())['seeds'], 1):
    event = dict(kind='seed_completed', algorithm_id=key, completed=n, seed=seed, total=1,
                 message='secret /path', extra='secret')
    for _ in range(2):
        print(json.dumps(event), file=events, flush=True)
for item in ['metrics.json', 'traffic.csv', 'trip.csv', 'private.log',
             f'seed_42/{key}.tls.add.xml', f'seed_42/{key}.sumocfg']:
    target = base / item
    target.parent.mkdir(exist_ok=True)
    target.write_text('{}')
"""


def until(check):
    deadline = time.monotonic() + 5
    while not (value := check()):
        if time.monotonic() > deadline:
            raise AssertionError("Timed out waiting for job transition")
        time.sleep(0.02)
    return value


class ServiceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.work = root / "jobs"
        self.root = root
        package = root / "http_service"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "worker.py").write_text(WORKER)
        self.config = dict(max_parallel_algorithms=1, job_timeout_seconds=20, result_retention_hours=1)
        catalog = [dict(id=k, name=k, kind="rule", enabled=k != "disabled") for k in ("a", "b", "disabled")]
        for context in (patch.dict(os.environ, MYLIGHT_API_KEY="test-only"),
                        patch.multiple(settings, WORK=self.work, ROOT=root, SERVICE=package, CONFIG=self.config,
                                       catalog=lambda: catalog, setup_logging=lambda name: None)):
            context.start()
            self.addCleanup(context.stop)
        self.start()
        self.addCleanup(self.stop)

    def start(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(main.app, log_config=None, access_log=False))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]}, daemon=True)
        self.thread.start()
        until(lambda: self.server.started)

    def stop(self):
        self.server.should_exit = True
        self.thread.join(timeout=5)
        self.assertFalse(self.thread.is_alive())

    def request(self, path, method="GET", body=None, token="test-only", **headers):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, "/v1/" + path, body, {"Authorization": "Bearer " + token, **headers})
            response = conn.getresponse()
            content = response.read()
            if response.getheader("Content-Type") == "application/zip":
                return response.status, content
            return response.status, json.loads(content)
        finally:
            conn.close()

    def post(self, key="one", routes=b"<routes/>\r\n", stops=None, **params):
        fields = dict(parameters=json.dumps({**PARAMETERS, **params}).encode(), network=b"<net/>", routes=routes)
        if stops is not None:
            fields["stops"] = stops
        parts = []
        for name, data in fields.items():
            file = '' if name == 'parameters' else '; filename="../untrusted.xml"'
            parts.append(f'--part\r\nContent-Disposition: form-data; name="{name}"{file}\r\n\r\n'.encode()
                         + data + b'\r\n')
        return self.request("evaluations", "POST", b"".join(parts) + b"--part--\r\n",
                            **{"Content-Type": "multipart/form-data; boundary=part", "Idempotency-Key": key})

    def submit(self, **params):
        status, result = self.post(**params)
        self.assertEqual(status, 202, result)
        return "evaluations/" + result["job_id"]

    def finished(self, path):
        def poll():
            code, data = self.request(path)
            self.assertEqual(code, 200)
            return data if data["status"] not in ("queued", "running") else None
        return until(poll)

    def test_fixed_key_survives_restart_and_environment_can_override_it(self):
        self.stop()
        (settings.SERVICE / ".env").write_text('MYLIGHT_API_KEY="from-file"\n', encoding="utf-8")
        del os.environ["MYLIGHT_API_KEY"]
        for _ in range(2):
            self.start()
            self.assertEqual(self.request("algorithms", token="from-file")[0], 200)
            self.assertEqual(self.request("algorithms", token="wrong")[0], 401)
            self.assertNotIn("MYLIGHT_API_KEY", os.environ)
            self.stop()
        os.environ["MYLIGHT_API_KEY"] = "override"
        self.start()
        self.assertEqual(self.request("algorithms", token="override")[0], 200)
        self.assertEqual(self.request("algorithms", token="from-file")[0], 401)

    def test_empty_key_file_does_not_silently_disable_auth(self):
        del os.environ["MYLIGHT_API_KEY"]
        (settings.SERVICE / ".env").write_text("MYLIGHT_API_KEY=\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "MYLIGHT_API_KEY"):
            settings.read_api_key()

    def test_contract_retry_cursor_and_restart(self):
        self.assertEqual(self.request("algorithms", token="wrong")[0], 401)
        self.assertEqual(self.request("algorithms")[1]["algorithms"][0]["id"], "a")
        path = self.submit(stops=b"<additional/>")
        self.assertEqual(path, self.submit())
        self.assertEqual(self.finished(path), {"status": "succeeded"})
        self.stop()
        self.start()
        self.assertEqual(path, self.submit())
        first = self.request(path + "/events")[1]["events"][0]
        self.assertEqual((first["kind"], first["algorithm_id"]), ("algorithm_started", "a"))
        self.assertEqual((first["completed"], first["total"]), (0, 1))
        batch = self.request(path + "/events?after=1")[1]
        self.assertEqual([e["seq"] for e in batch["events"]], [2, 3, 4])
        self.assertEqual([(e["algorithm_id"], e.get("seed"), e["completed"], e["total"])
                          for e in batch["events"]], [("a", 42, 1, 1), ("b", None, 0, 1), ("b", 42, 1, 1)])
        self.assertNotIn("secret", str(batch))
        self.assertEqual(batch["next_seq"], 4)
        self.assertEqual(self.request(path + "/events?after=25")[1], {"events": [], "next_seq": 25})
        status, payload = self.request(path + "/results")
        self.assertEqual(status, 200)
        with ZipFile(io.BytesIO(payload)) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(manifest["job_id"], path.split("/")[1])
            self.assertEqual(manifest["sumo_version"], "1.16.0")
            self.assertEqual(manifest["replay_seed"], 42)
            self.assertIn("a/seed_42/a.tls.add.xml", archive.namelist())
            self.assertIn("b/seed_42/b.sumocfg", archive.namelist())
            self.assertEqual(set(manifest["elapsed_seconds"]), {"a", "b"})
            self.assertEqual(archive.read("scenario/traffic.rou.xml"), b"<routes/>\r\n")
            self.assertEqual(archive.read("scenario/stops.add.xml"), b"<additional/>")
            self.assertEqual(len(archive.namelist()), 14)
            self.assertNotIn("a/private.log", archive.namelist())
        self.assertEqual(self.request(path, "DELETE")[0], 200)
        self.assertEqual(self.finished(path)["status"], "succeeded")
        directory = self.work / manifest["job_id"]
        self.assertEqual(list(directory.iterdir()), [directory / "results.zip"])

    def test_model_is_checked_early_without_reordering_the_manifest(self):
        self.config["algorithms"] = [{"id": "b", "kind": "rl"}]
        path = self.submit()
        self.assertEqual(self.finished(path), {"status": "succeeded"})
        self.assertEqual(self.request(path + "/events")[1]["events"][0]["algorithm_id"], "b")
        with ZipFile(io.BytesIO(self.request(path + "/results")[1])) as archive:
            self.assertEqual(json.loads(archive.read("manifest.json"))["algorithms"], ["a", "b"])

    def test_rejects_wrong_seed_extra_runs_and_mismatched_replay(self):
        for seeds, replay in [([], 42), ([42], 1000), ([1000], 1000), ([42, 42], 42),
                              (list(range(1000, 2000, 100)), 1000)]:
            with self.subTest(seeds=seeds, replay=replay):
                self.assertEqual(self.post(seeds=seeds, replay_seed=replay)[0], 422)

    def test_rejects_invalid_requests_and_reports_worker_failure(self):
        for params in [dict(begin=True), dict(end=0), dict(algorithms=["../a"]), dict(seeds=[1000]),
                       dict(algorithms=["disabled"]), dict(algorithms=["a", "a"]), dict(routes=b"")]:
            self.assertTrue(400 <= self.post(**params)[0] < 500, params)
        path = self.submit(routes=b"bad")
        self.assertEqual(self.finished(path), {"status": "failed", "code": "invalid_demand"})
        self.assertEqual(self.request(path + "/results")[0], 409)
        self.assertFalse((self.work / path.split("/")[-1]).exists())

    def test_global_limit_and_cancellation_kill_entire_group(self):
        path = self.submit(routes=b"wait")
        pids = self.work / path.split("/")[-1] / "a/pids"
        until(lambda: pids.exists() and pids.stat().st_size)
        worker, child = pids.read_text().split()
        other = self.submit(key="two")
        self.assertEqual(self.request(other)[1]["status"], "queued")
        with warnings.catch_warnings(record=True) as issues:
            warnings.simplefilter("always", ResourceWarning)
            for _ in range(2):
                self.assertEqual(self.request(path, "DELETE")[0], 200)
        self.assertFalse([str(w.message) for w in issues if w.category is ResourceWarning])
        self.assertEqual(self.finished(path), {"status": "cancelled"})
        self.assertFalse(pids.parent.parent.exists())
        self.assertFalse(Path(f"/proc/{worker}").exists(), "worker was not reaped before DELETE returned")
        stat = Path(f"/proc/{child}/stat")
        until(lambda: not stat.exists() or stat.read_text().split()[2] == "Z")
        self.assertEqual(self.finished(other), {"status": "succeeded"})

    def test_timeout_and_expiry(self):
        self.config["job_timeout_seconds"] = 0.3
        path = self.submit(routes=b"wait")
        self.assertEqual(self.finished(path), {"status": "failed", "code": "timeout"})
        self.stop()
        self.config["result_retention_hours"] = 0
        self.start()
        self.assertEqual(self.request(path)[0], 404)
        self.assertFalse((self.work / path.split("/")[-1]).exists())

    def test_concurrent_retries_and_large_duplicate(self):
        routes = b"a" * (3 * 1024 ** 2)
        with ThreadPoolExecutor(max_workers=3) as pool:
            paths = list(pool.map(lambda _: self.submit(routes=routes), range(3)))
        self.assertEqual(len(set(paths)), 1)
        self.assertEqual(self.submit(routes=routes), paths[0])
        self.assertEqual(self.finished(paths[0]), {"status": "succeeded"})
        self.assertEqual(len(list(self.work.glob("eval_*"))), 1)

    def test_cancel_during_packaging_joins_writer_before_removal(self):
        writing = threading.Event()
        stopped = threading.Event()
        copy = jobs.copy_stream

        def slow_copy(stop, src, dst):
            writing.set()
            if stop.wait(timeout=3):
                stopped.set()
            copy(stop, src, dst)

        with patch.object(jobs, "copy_stream", slow_copy):
            path = self.submit()
            self.assertTrue(writing.wait(timeout=3))
            self.assertEqual(self.request(path, "DELETE")[1], {"status": "cancelled"})
            self.assertTrue(stopped.is_set())
            self.assertFalse((self.work / path.split("/")[-1]).exists())
            self.assertEqual(self.request(path + "/results")[0], 409)

    def test_size_limits_and_loopback_mode(self):
        self.stop()
        with patch.dict(os.environ, MYLIGHT_API_KEY=""):
            self.start()
            self.assertEqual(self.request("algorithms", token="")[0], 200)
        with patch.object(main, "MAX_BYTES", 100):
            self.assertEqual(self.post()[0], 413)
        with patch("http_service.jobs.MAX_JSON", 1), patch.object(jobs, "logger"):
            path = self.submit()
            self.assertEqual(self.finished(path)["status"], "failed")
            self.assertEqual(self.request(path + "/results")[0], 409)

    def test_active_download_survives_expiry_and_abandoned_upload_is_removed(self):
        path = self.submit()
        self.assertEqual(self.finished(path), {"status": "succeeded"})
        job = path.split("/")[-1]
        self.stop()
        partial = self.work / (".incoming-" + "0" * 32)
        partial.mkdir()

        async def check():
            service = jobs.Jobs()
            await service.start()
            try:
                self.assertFalse(partial.exists())
                self.config["result_retention_hours"] = 0
                with service.downloading(job):
                    await service.expire()
                    self.assertTrue((self.work / job / "results.zip").is_file())
                await service.expire()
                self.assertFalse((self.work / job).exists())
                self.assertIsNone(service.status(job))
            finally:
                await service.close()
        asyncio.run(check())
        self.start()

    def test_restart_terminates_abandoned_workers_without_rerunning(self):
        self.stop()
        job = "eval_lost"
        directory = self.work / job
        (directory / "scenario").mkdir(parents=True)
        (directory / "scenario/traffic.rou.xml").write_bytes(b"wait")
        with closing(sqlite3.connect(self.work / "jobs.sqlite3")) as connection, connection:
            connection.execute("INSERT INTO jobs(id, token, status) VALUES(?, ?, 'running')", (job, "lost"))
        process = subprocess.Popen([sys.executable, "-B", "-m", "http_service.worker", str(directory), "a"],
                                   cwd=self.root, start_new_session=True)
        try:
            until((directory / "a/pids").exists)
            self.start()
            self.assertEqual(process.wait(timeout=2), -9)
            path = "evaluations/" + job
            self.assertEqual(self.finished(path), {"status": "failed", "code": "interrupted"})
        finally:
            if process.poll() is None:
                os.killpg(process.pid, 9)
                process.wait()

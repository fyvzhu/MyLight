"""MyLight v1 HTTP endpoints. Start with python -m http_service.main."""
import asyncio
import hashlib
import hmac
import ipaddress
import json
import shutil
from contextlib import asynccontextmanager
from uuid import uuid4

import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from loguru import logger
from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from . import settings
from .jobs import Jobs, MAX_BYTES, copy_stream, disk_work


FILES = {"network": "network.net.xml", "routes": "traffic.rou.xml", "stops": "stops.add.xml"}


@asynccontextmanager
async def lifespan(app):
    settings.setup_logging("service")
    app.state.api_key = settings.read_api_key()
    jobs = app.state.jobs = Jobs()
    await jobs.start()
    logger.info("MyLight 服务就绪，最多并行运行 {} 个算法", settings.CONFIG["max_parallel_algorithms"])
    try:
        yield
    finally:
        await jobs.close()


async def authorize(request: Request):
    key = request.app.state.api_key
    if key:
        header = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(header, f"Bearer {key}".encode()):
            raise HTTPException(401, "认证失败", headers={"WWW-Authenticate": "Bearer"})
    else:
        try:
            if request.client and ipaddress.ip_address(request.client.host).is_loopback:
                return
        except ValueError:
            pass
        raise HTTPException(403, "未配置密钥时仅允许本机访问")


app = FastAPI(lifespan=lifespan, dependencies=[Depends(authorize)], openapi_url=None)


class Parameters(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    scene_mode: str
    algorithms: list[str]
    seeds: list[int]
    begin: int
    end: int
    replay_seed: int
    export_tls: bool


def parameters(text, labels):
    try:
        data = Parameters.model_validate_json(text)
    except ValidationError:
        raise HTTPException(422, "评测参数格式错误") from None
    if data.seeds != settings.SEEDS or data.replay_seed != settings.SEEDS[0]:
        raise HTTPException(422, f"每种算法只评测一次，仿真和回放种子均须为 {settings.SEEDS[0]}")
    if (data.scene_mode != "external" or not data.export_tls or not 0 <= data.begin < data.end
            or not data.algorithms or len(set(data.algorithms)) != len(data.algorithms)):
        raise HTTPException(422, "评测场景、时段或算法无效")
    if not set(data.algorithms) <= labels.keys():
        raise HTTPException(422, "algorithm_unavailable")
    return data.model_dump()


async def multipart(request):
    if request.headers.get("content-type", "").split(";")[0].lower() != "multipart/form-data":
        raise HTTPException(415, "请使用 multipart/form-data")

    async def limited_stream():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_BYTES:
                raise HTTPException(413, "上传超出大小限制")
            yield chunk

    try:
        parser = MultiPartParser(request.headers, limited_stream(), max_files=3, max_fields=1,
                                 max_part_size=64 * 1024)
        return await parser.parse()
    except (MultiPartException, ValueError, LookupError):
        raise HTTPException(400, "上传表单格式错误") from None


def save_upload(stop, directory, form, params):
    scenario = directory / "scenario"
    scenario.mkdir()
    for role, name in FILES.items():
        if role in form:
            with (scenario / name).open("xb") as output:
                copy_stream(stop, form[role].file, output)
    (directory / "parameters.json").write_text(json.dumps(params), encoding="utf-8")


@app.get("/v1/algorithms")
async def algorithms():
    return {"algorithms": await asyncio.to_thread(settings.catalog)}


@app.post("/v1/evaluations", status_code=202)
async def submit(request: Request):
    key = request.headers.get("idempotency-key", "").strip()
    if not key or len(key) > 256:
        raise HTTPException(400, "请提供有效的 Idempotency-Key")
    # Scope retries to the configured caller without storing either header in SQLite.
    token = hashlib.sha256((request.app.state.api_key + "\0" + key).encode()).hexdigest()
    jobs = request.app.state.jobs
    existing = jobs.lookup(token)
    if existing:
        return {"job_id": existing[0], "status": existing[1]}
    form = await multipart(request)
    try:
        if (len(form) != len(form.multi_items()) or not {"parameters", "network", "routes"} <= form.keys()
                or set(form) - FILES.keys() != {"parameters"} or not isinstance(form["parameters"], str)
                or any(not isinstance(form[k], UploadFile) or not form[k].size for k in FILES if k in form)):
            raise HTTPException(422, "请提交评测参数、路网、车流和可选站点文件")
        catalog = await asyncio.to_thread(settings.catalog)
        labels = {item["id"]: item["name"] for item in catalog if item["enabled"]}
        params = parameters(form["parameters"], labels)
        suffix = uuid4().hex
        job = "eval_" + suffix
        directory = jobs.root / (".incoming-" + suffix)
        directory.mkdir(mode=0o700)
        submitted = False
        try:
            await disk_work(save_upload, directory, form, params)
            baseline_ids = settings.CONFIG.get("baselines", {}).get("algorithms", {})
            if any(key in baseline_ids for key in params["algorithms"]):
                if not await asyncio.to_thread(settings.compatible_network, directory / "scenario/network.net.xml"):
                    raise HTTPException(422, "scene_incompatible")
            # Other requests can finish while an upload is in flight. Keep this
            # second check and the unique INSERT together on the owning loop.
            existing = jobs.lookup(token)
            if existing:
                return {"job_id": existing[0], "status": existing[1]}
            jobs.submit(token, job, params, labels, directory)
            submitted = True
            return {"job_id": job, "status": "queued"}
        finally:
            if not submitted:
                await asyncio.to_thread(shutil.rmtree, directory)
    finally:
        await form.close()


def lookup(request, job_id):
    status = request.app.state.jobs.status(job_id)
    if status is None:
        raise HTTPException(404, "评测不存在或已过期")
    return status


@app.get("/v1/evaluations/{job_id}")
async def status(request: Request, job_id: str):
    return lookup(request, job_id)


@app.get("/v1/evaluations/{job_id}/events")
async def events(request: Request, job_id: str, after: int = Query(default=0, ge=0, le=2**63 - 1)):
    lookup(request, job_id)
    return request.app.state.jobs.events(job_id, after)


@app.delete("/v1/evaluations/{job_id}")
async def cancel(request: Request, job_id: str):
    lookup(request, job_id)
    await request.app.state.jobs.cancel(job_id)
    return lookup(request, job_id)


class Download(FileResponse):
    def __init__(self, jobs, job):
        super().__init__(jobs.root / job / "results.zip", media_type="application/zip", filename="results.zip")
        self.jobs, self.job = jobs, job

    async def __call__(self, scope, receive, send):
        with self.jobs.downloading(self.job):
            await super().__call__(scope, receive, send)


@app.get("/v1/evaluations/{job_id}/results")
async def results(request: Request, job_id: str):
    if lookup(request, job_id)["status"] != "succeeded":
        raise HTTPException(409, "评测结果尚不可用")
    return Download(request.app.state.jobs, job_id)


if __name__ == "__main__":
    uvicorn.run(app, host=settings.CONFIG["host"], port=settings.CONFIG["port"], proxy_headers=False)

import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import yaml
from loguru import logger
from starlette.config import Config

SERVICE = Path(__file__).resolve().parent
ROOT = SERVICE.parent
WORK = Path(os.getenv("MYLIGHT_WORK_DIR", SERVICE / "work")).resolve()
CONFIG = yaml.safe_load((SERVICE / "service_config.yaml").read_text(encoding="utf-8"))
SEEDS = list(range(1000, 2000, 100))


def read_api_key():
    """Resolve credentials once in the HTTP process, never in SUMO workers."""
    override = os.getenv("MYLIGHT_API_KEY", "").strip()
    path = SERVICE / ".env"
    if override or not path.exists():
        return override
    key = Config(path, environ={}, encoding="utf-8-sig")("MYLIGHT_API_KEY", default="").strip()
    if not key:
        raise ValueError("请在 http_service/.env 中设置非空的 MYLIGHT_API_KEY")
    return key


def expire_worker_logs(directory):
    # Loguru rotates each sink independently. Workers use a fresh PID, so
    # their closed files also need age-based cleanup by the parent.
    cutoff = time.time() - 7 * 86400
    for path in directory.glob("worker-*.log"):
        if re.fullmatch(r"worker-\d+(?:\.[\d_.-]+)?\.log", path.name):
            if not path.is_symlink() and path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)


def setup_logging(name):
    logger.remove()
    options = dict(diagnose=False, backtrace=False,
                   format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {process} | {name}:{line} | {message}")
    logger.add(sys.stderr, **options)
    logger.add(SERVICE / "log" / f"{name}.log", rotation="10 MB", retention="7 days",
               encoding="utf-8", **options)


def registry():
    from run_paths import LEARNING_ALGORITHMS, RULE_ALGORITHMS

    result = {}
    for entry in CONFIG["algorithms"]:
        key = entry["id"]
        kind = entry["kind"]
        allowed = {"rl": LEARNING_ALGORITHMS, "rule": RULE_ALGORITHMS}
        if (not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", key)
                or key in {"all", "recommend", "scenario"} or key in result
                or not re.fullmatch(r"[\w ._()+（）-]{1,60}", entry["name"])
                or type(entry["enabled"]) is not bool
                or entry["evaluator"] not in allowed.get(kind, ())):
            raise ValueError(f"Invalid service algorithm entry: {key}")
        item = dict(entry)
        if item.get("checkpoint"):
            item["checkpoint"] = (ROOT / item["checkpoint"]).resolve()
        result[key] = item
    return result


@lru_cache(maxsize=32)
def _loadable(path, algorithm, modified_ns, size):
    from model_io import checkpoint_schema, evaluation_model, load_weights
    from training_scenarios import apply_schema

    try:
        schema = checkpoint_schema(path, algorithm)
        apply_schema(1, 1, schema)
        env = SimpleNamespace(tls_obs_space=schema["input_dim"], tls_int_attr_space=55,
                              tls_agent_space=1, tls_max_phase_dim=schema["max_phases"])
        model = evaluation_model(env, algorithm, path)
        saved = load_weights(path, model, env, algorithm, "cpu")
        if set(saved["validation_seeds"]).intersection(SEEDS):
            raise ValueError("model selection and evaluation seeds overlap")
        logger.info("{} checkpoint ready, update={} schema={}", algorithm,
                    saved["completed_updates"], schema)
        return True
    except Exception:
        logger.exception("{} checkpoint unavailable", algorithm)
        return False


def available(item):
    if not item["enabled"]:
        return False
    if item["kind"] == "rule":
        return True
    path = item.get("checkpoint")
    if not path or not path.is_file():
        return False
    stat = path.stat()
    return _loadable(path, item["evaluator"], stat.st_mtime_ns, stat.st_size)


def catalog():
    return [dict(id=item["id"], name=item["name"], kind=item["kind"], enabled=available(item))
            for item in registry().values()]

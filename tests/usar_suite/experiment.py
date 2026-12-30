"""Freeze the existing baseline's native code and validation contract inside this suite."""

import copy
import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / "traffic_suite/results/screen_v1"
HISTORY = HERE.parent / "traffic_suite/reports/unicorn_abc_1500/raw/unicorn"
METHODS = ("e3", "s123", "e6", "m14", "m1")
spec = importlib.util.spec_from_file_location("screen", HERE.parent / "traffic_suite/common.py")
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)
suite.METHODS = METHODS
read, write, sha, digest, verify = (
    suite.read,
    suite.write,
    suite.sha,
    suite.digest,
    suite.shared.verify_files,
)


def replace(path, old, new):
    src = path.read_text()
    if src.count(old) != 1:
        raise ValueError(f"Unexpected framework revision: {old}")
    path.write_text(src.replace(old, new))


def framework(folder):
    for name in ("lab_common", "lab_runtime", "entry", "evaluate_entry", "lab_resources"):
        shutil.copy2(BASE / "framework" / f"{name}.py", folder)
    for name in ("features", "methods", "transport"):
        shutil.copy2(HERE / f"{name}.py", folder)
    for name in ("collect", "diagnostics"):
        shutil.copy2(HERE.parent / "usar_diagnostics" / f"{name}.py", folder)
    entry = folder / "entry.py"
    body = entry.read_text()
    start = body.index("    if local: local_transport(driver, training)")
    end = body.index("    original_snapshot", start)
    entry.write_text(
        body[:start] + "    from transport import install\n    install(driver, training)\n" + body[end:]
    )
    replace(folder / "lab_resources.py", "'sample': 2", "'sample': 5")
    # During validation the six samplers are idle. Each case uses one isolated CPU validator.
    replace(folder / "lab_resources.py", "'validation': 1", "'validation': 5")
    rt = folder / "lab_runtime.py"
    replace(
        rt,
        "progress('sampling',computed_updates=start,committed_updates=start)",
        "selection=read(CASE/'train/validation/selection.json') if start else {}\n        progress('sampling',computed_updates=start,committed_updates=start,best_att=selection.get('best_score'),best_update=selection.get('best_update'))",
    )
    replace(
        rt,
        "def validation_start():progress('validation_start')",
        "def validation_start():progress('validation_start',computed_updates=METHOD.number)",
    )
    replace(
        rt,
        "teacher_margins=tr.teacher_margins,old_policy=tr.policies",
        "targets=tr.supervision(),actions=tr.actions,old_policy=tr.policies",
    )
    replace(rt, "native_metrics=dict(zip(", "reward=float(self.metrics[0]), native_metrics=dict(zip(")
    replace(
        rt,
        "self.extra=None;METHOD.extra={};return values",
        'self.extra=None;METHOD.extra={};del extra\n        if device.type=="cuda":torch.cuda.empty_cache()\n        return values',
    )
    # Keep supervision diagnostics without duplicating a full backward pass.
    start = rt.read_text().index("        gradients=torch.autograd.grad")
    end = rt.read_text().index("        return loss+extra", start)
    body = rt.read_text()
    rt.write_text(body[:start] + body[end:])
    replace(
        rt,
        "tr=Traffic(self.env,METHOD.name,True);observations=[]",
        'tr=Traffic(self.env,METHOD.name,"validation" not in self.run.root.parts);tr.seed=seed;observations=[]',
    )
    replace(
        rt,
        "            np.savez_compressed(folder/f'seed_{seed}.npz',",
        "            if tr.detail:np.savez_compressed(folder/f'seed_{seed}.npz',",
    )


def prepare(study, mode, device):
    meta = study / "protocol.json"
    if meta.exists():
        p = read(meta)
        if (mode, device) != (p["mode"], p["device"]):
            raise ValueError("Use the same mode and device when resuming")
        verify(study / "native", p["native_hashes"])
        verify(study / "framework", p["core_hashes"])
        return p
    if any(f.name != "prepare.lock" for f in study.iterdir()):
        raise ValueError("Unknown partial study")
    orig = read(BASE / "protocol.json")
    verify(BASE / "native", orig["native_hashes"])
    verify(BASE / "framework", orig["core_hashes"])
    cfg = copy.deepcopy(orig["config"])
    if (
        cfg["training"]["networks"] != [dict(name="grid_network_5_5", workers=6)]
        or cfg["early_stopping"]["enabled"]
    ):
        raise ValueError("Expected six Grid5 workers, no early stopping")
    smoke = mode == "smoke"
    budget = {"smoke": 2, "fullcheck": 1, "train": 1500}[mode]
    cfg["max_episodes"] = budget
    cfg["checkpoints"].update(interval=10 if mode == "train" else 1, keep=2)
    if mode != "train":
        seconds = 450 if smoke else 3600
        cfg["validation"].update(interval=1, num_seeds=1, seeds=[2000], max_steps=seconds)
        cfg["evaluation"].update(seeds=[1000], max_steps=seconds)
    for f in orig["native_hashes"]:
        path = study / "native" / f
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / "native" / f, path)
    folder = study / "framework"
    folder.mkdir()
    framework(folder)
    stage = read(HISTORY / "stage_1500.json")
    p = dict(
        version="usar_v1",
        mode=mode,
        budget=budget,
        config=cfg,
        device=device,
        smoke=smoke,
        native_hashes=orig["native_hashes"],
        core_hashes={f.name: sha(f) for f in folder.glob("*.py")},
        baseline=dict(stage=stage, metrics_sha256=sha(HISTORY / "evaluation_metrics.json")),
        method_configs={m: dict(method=m, teacher={}, detail_every=100, context_dim=0) for m in METHODS},
    )
    write(meta, p)
    return p


def make_case(study, name, p):
    return suite.prepare_case(study, name, p)


def environment(study, case, p):
    env = suite.environment(study, case, p)
    env.update(
        OMP_WAIT_POLICY="PASSIVE",
        NUMEXPR_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        PATH=env["SUMO_HOME"] + "/bin:" + env["PATH"],
    )
    return env

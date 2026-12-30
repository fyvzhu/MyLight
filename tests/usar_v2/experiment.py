"""Assemble a new, isolated study using V1's tested checkpoint & worker lifecycle."""

import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "usar_suite"
METHODS = ("f1", "m1", "m14", "s123", "e3", "e6")


def load(name):
    spec = importlib.util.spec_from_file_location("usar_base_" + name, V1 / (name + ".py"))
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


base = load("experiment")
read, write, sha, digest, verify = base.read, base.write, base.sha, base.digest, base.verify
HISTORY = base.HISTORY
make_case = base.make_case
environment = base.environment
original = base.framework


def snapshot(folder):
    original(folder)
    for module, alias in [("features", "base_features"), ("methods", "base_method")]:
        (folder / (module + ".py")).rename(folder / (alias + ".py"))
    for module in ("methods", "features", "labels", "networks"):
        shutil.copy2(HERE / (module + ".py"), folder)
    base.replace(folder / "lab_resources.py", "'sample': 5", "'sample': 6")
    base.replace(folder / "lab_resources.py", "'validation': 5", "'validation': 6")
    rt = folder / "lab_runtime.py"
    for a, b in [
        (
            "        def after(module,args,result):\n            tr.policies",
            "        def after(module,args,result):\n            METHOD.record(self.local_network,tr)\n            tr.policies",
        ),
        (
            "        def after(module,args,result):tr.policies",
            "        def after(module,args,result):\n            METHOD.record(self.local_network,tr)\n            tr.policies",
        ),
        (
            "tr.after_action(actions,value)",
            "tr.after_action(actions,value);METHOD.executed(self.local_network,tr)",
        ),
        ("tr.after_action(a,value)", "tr.after_action(a,value);METHOD.executed(self.local_network,tr)"),
        (
            "values=self.native_update(network,device,experience_buffers,**kwargs)",
            """if METHOD.name=='s123':
                    experience_buffers=list(experience_buffers)
                    experience_buffers[8]=METHOD.advantage(network,experience_buffers[8].to(device))
                values=self.native_update(network,device,experience_buffers,**kwargs)""",
        ),
    ]:
        base.replace(rt, a, b)
    # V1 only names the original study in metadata. Everything below is confined to our new copy.
    for file in folder.glob("*.py"):
        compile(file.read_text(), str(file), "exec")


base.framework = snapshot
base.METHODS = METHODS
base.suite.METHODS = METHODS


def prepare(study, mode, device):
    meta = study / "protocol.json"
    fresh = not meta.exists()
    p = base.prepare(study, mode, device)
    if fresh:
        p["version"] = "usar_v2"
        p["resources"] = dict(sample=6, gpu=1, validation=6)
        write(meta, p)
    if p.get("version") != "usar_v2" or set(p["method_configs"]) != set(METHODS):
        raise ValueError("Use a V2 study")
    return p

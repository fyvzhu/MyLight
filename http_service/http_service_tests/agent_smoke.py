"""Run with the SUMO Agent Python environment (3.11+) against a live MyLight."""
import asyncio
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT.parent / "项目联动/SUMO-Agent"))

from backend.infrastructure.sumo.signals.controllers import SEEDS, resolve
from backend.infrastructure.sumo.signals.metrics import compare
from backend.infrastructure.sumo.signals.remote import catalog, evaluate
from backend.infrastructure.sumo.signals.results import import_results


async def main():
    available = await catalog()
    assert list(SEEDS) == [42], "请在 PYTHONPATH 中指定支持 seed=42 的 SUMO Agent 源码"
    options = resolve(["固定配时", "最大压力", "贪心", "Unicorn"], available)
    assert resolve(["贪婪"], available) == ["greedy"]
    params = SimpleNamespace(begin=10, end=172, seeds=list(SEEDS), strategies=options)
    counts = dict.fromkeys(options, 0)
    messages = []

    async def notify(message):
        messages.append(message)

    with TemporaryDirectory() as folder:
        work = Path(folder)
        files = {"standard": work / "standard.gui.xml"}
        files["standard"].write_text("<viewsettings/>")
        for key, ext in (("network", "net"), ("routes", "rou")):
            files[key] = work / f"renamed.{ext}.xml"
            shutil.copyfile(ROOT / f"maps/grid_network_5_5/grid_network_5_5.{ext}.xml", files[key])
        archive = work / "results.zip"
        job, timing = await evaluate(params, files, archive, counts, notify)
        rows, manifest, scene = import_results(archive, job, params, files,
                                               lambda stem, ext: work / (stem + ext))
        summary, best = compare(rows, "fixed_time", "att", scene["multi_green"])
        assert len(summary) == len(rows) == 4 and set(counts.values()) == {1}
        assert scene["lights"] == 25 and manifest.replay_seed == 42
        assert all(row["seed"] == 42 for row in rows)
        assert best["att"] and summary[0]["strategy"] in best["att"]
        assert all(files[f"cfg_{key}"].is_file() for key in options)
        print(job, manifest.sumo_version, counts, timing, "messages", len(messages))
        print("Best by ATT:", best["att"])
        for row in summary:
            print(row["strategy"], "ATT", row["att"], "AWT", row["awt"], "AQL", row["aql"])


if __name__ == "__main__":
    asyncio.run(main())

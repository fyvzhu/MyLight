"""Recompute all five diagnostics without torch, SUMO or another simulation."""

import csv
import gzip
import json
from collections import Counter
from statistics import fmean, pstdev

from diagnostics import interaction, minima


def records(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def ratio(num, den):
    return num / den if den else None


def rates(n):
    return dict(
        hidden_share=ratio(n["hidden"], n["q"]),
        hidden_rate=ratio(n["hidden_lanes"], n["lanes"]),
        e2_busy_rate=ratio(n["busy"], n["lanes"]),
        E3_flip=ratio(n["E3"], n["queued"]),
        lost_green_rate=ratio(n["miss"], n["approaching"]),
        idle_switch_rate=ratio(n["idle"], n["switches"]),
        mixed_rate=ratio(n["mixed"], n["queued_lanes"]),
        M1_flip=ratio(n["M1"], n["known"]),
        unknown_share=ratio(n["unknown"], n["q"]),
        turn_error_share=ratio(n["error"], n["q"] - n["unknown"]),
        hol_rate=ratio(n["hol"], n["partial"]),
        chosen_hol_rate=ratio(n["chosen_hol"], n["chosen_partial"]),
        mean_prefix=ratio(n["prefix"], n["eligible_lanes"]),
        blocked_rate=ratio(n["blocked"], n["internal"]),
        mean_passed_prefix=ratio(n["passed_prefix"], n["eligible_lanes"]),
    )


def observe(sample, layout, n):
    lanes = sample["lanes"]
    for tls, s in sample["states"].items():
        n["decisions"] += 1
        n["q"] += s["q"]
        n["hidden"] += s["hidden"]
        n["mixed"] += s["mixed"]
        n["unknown"] += s["unknown"]
        n["error"] += s["turn_error"]
        top = s["top"]
        if s["q"]:
            n["queued"] += 1
            n["E3"] += set(top["near"]).isdisjoint(top["full"])
            if not s["unknown"]:
                n["known"] += 1
                n["M1"] += set(top["full"]).isdisjoint(top["exact"])
        n["approaching"] += s["soon"] > 0
        n["miss"] += s["missed"] > 0
        passed = sum(row["passed"] for row in s["actual"].values())
        if s["switched"]:
            n["switches"] += 1
            n["idle"] += not passed
        moves = layout["moves"][tls]
        for l in layout["incoming"][tls]:
            lane = lanes[l]
            js = [j for j, (il, ol) in enumerate(moves) if il == l]
            n["lanes"] += 1
            n["busy"] += s["obs"][js[0]][1] * 10 >= 6
            n["hidden_lanes"] += lane["hidden"] > 0
            n["queued_lanes"] += lane["q"] > 0
            if lane["q"] and None not in lane["order"]:
                for a, score in enumerate(s["scores"]):
                    x = score["lanes"][l]
                    green = sum(layout["signals"][tls][a][j] in "Gg" for j in js)
                    if 0 < green < len(js):
                        n["partial"] += 1
                        n["hol"] += x["hol"]
                        if a == s["action"]:
                            n["chosen_partial"] += 1
                            n["chosen_hol"] += x["hol"]
                    if a == s["action"] and x["eligible"]:
                        n["eligible_lanes"] += 1
                        n["prefix"] += x["prefix"]
                        n["passed_prefix"] += s["actual"][l]["served_prefix"]
    internal = {ol for moves in layout["moves"].values() for _, ol in moves if ol in layout["owner"]}
    n["internal"] += len(internal)
    n["blocked"] += sum(lanes[l]["blocked"] for l in internal)
    n["teleports"] += sum(row[5] for row in sample["seconds"])


def compare(state, trials, horizon):
    if [x["a"] for x in trials] != list(range(len(state["scores"]))):
        raise ValueError("Incomplete phase enumeration")
    metrics = [x["costs"][str(horizon)] for x in trials]
    q = [c["regional"] for c in metrics]
    a, hold = state["action"], state["previous"]
    best = minima(q)
    proxies = {k: fmean(q[i] for i in actions) for k, actions in state["top"].items()}
    group = [sum(b["actual"][l]["group_passed"] for l in state["at_risk"]) for b in trials]
    served = [sum(row["served"] for row in b["actual"].values()) for b in trials]
    return dict(
        best="|".join(map(str, best)),
        regret=q[a] - min(q),
        cost=q[a],
        network_gain=metrics[a]["network"] - fmean(metrics[i]["network"] for i in best),
        hold_gain=q[a] - q[hold],
        switch_gain=q[hold] - min(c for i, c in enumerate(q) if i != hold),
        hold_group_gain=group[hold] - group[a],
        passed_gap=max(c["passed"] for c in metrics) - metrics[a]["passed"],
        served_gap=max(served) - served[a],
        chosen_hol=state["scores"][a]["hol"],
        E3_gain=proxies["near"] - proxies["full"],
        M1_gain=proxies["full"] - proxies["exact"],
        M14_gain=proxies["exact"] - proxies["prefix"],
    )


def lane_results(seed, t, tls, state, lanes, trials):
    """Actual service of the same pre-action vehicle cohorts under every legal action."""
    for lane in trials[0]["actual"]:
        x = lanes[lane]
        best = max(trial["actual"][lane]["served"] for trial in trials)
        for trial in trials:
            a = trial["a"]
            y = trial["actual"][lane]
            yield dict(
                seed=seed,
                t=t,
                tls=tls,
                lane=lane,
                phase=a,
                chosen=a == state["action"],
                hold=a == state["previous"],
                q=x["q"],
                hidden=x["hidden"],
                mixed=x["mixed"],
                unknown=x["order"].count(None),
                at_risk=lane in state["at_risk"],
                eta=x["eta"],
                platoon=len(x["platoon"]),
                lane_served_gap=best - y["served"],
                **state["scores"][a]["lanes"][lane],
                **y,
            )


def analyze_seed(path, seed, config, comparisons, pairs, candidates, lane_rows):
    result = json.loads((path / "complete.json").read_text())
    layout = json.loads((path / "layout.json").read_text())
    if result["verified"] != config["times"] or result["metrics"]["seed"] != seed:
        raise ValueError(f"Missing reference checks for {seed}")
    counts = Counter()
    samples = {}
    steps = 0
    for sample in records(path / "baseline.jsonl.gz"):
        if sample["t"] != steps or len(sample["states"]) != 25 or len(sample["seconds"]) != 15:
            raise ValueError(f"Missing baseline rows for {seed}")
        steps += 15
        observe(sample, layout, counts)
        if sample["t"] in config["times"]:
            samples[sample["t"]] = sample
    if steps != config["seconds"]:
        raise ValueError("Truncated baseline")
    seen = {t: [] for t in config["times"]}
    traces = {}
    for item in records(path / "branches.jsonl.gz"):
        t = item["t"]
        sample = samples[t]
        if item["kind"] == "trace":
            trace_id = t, item["id"]
            if (
                trace_id in traces
                or len(item["seconds"]) != max(config["horizons"])
                or len(item["actions"]) * 15 != len(item["seconds"])
            ):
                raise ValueError(f"Invalid trace {trace_id}")
            traces[trace_id] = dict(zip(layout["ids"], item["actions"][0], strict=True))
            continue
        single = item["kind"] == "single"
        if single:
            tls = item["tls"]
            seen[t].extend(item["tags"])
            blocks = {"single": item["trials"]}
        else:
            pair = item["pair"]
            tls = pair["up"]
            blocks = item["grid"]
            if set(blocks) != set(map(str, range(len(layout["signals"][pair["down"]])))):
                raise ValueError("Incomplete downstream grid")
            seen[t].append("pair")
        state = sample["states"][tls]
        if single:
            lane_rows.extend(lane_results(seed, t, tls, state, sample["lanes"], item["trials"]))
        for h in config["horizons"]:
            key = dict(
                seed=seed, t=t, tls=tls, horizon=h, action=state["action"], previous=state["previous"]
            )
            for mode, block in blocks.items():
                if [r["a"] for r in block] != list(range(len(layout["signals"][tls]))):
                    raise ValueError("Missing or duplicated phase")
                for trial in block:
                    if (t, trial["id"]) not in traces:
                        raise ValueError("Missing rollout")
                    a = trial["a"]
                    joint = traces[t, trial["id"]]
                    for light, base in sample["states"].items():
                        expected = a if light == tls else base["action"]
                        if not single and light == pair["down"]:
                            expected = int(mode)
                        if joint[light] != expected:
                            raise ValueError("Branch intervention mismatch")
                    scores = state["scores"][a]
                    candidates.append(
                        dict(
                            **key,
                            mode="single" if single else "pair",
                            phase=a,
                            trace=trial["id"],
                            downstream_tls=None if single else pair["down"],
                            down_phase=None if single else int(mode),
                            **{k: v for k, v in scores.items() if k != "lanes"},
                            **trial["costs"][str(h)],
                            **{
                                k: sum(x[k] for x in trial["actual"].values())
                                for k in (
                                    "served",
                                    "served_prefix",
                                    "green_served",
                                    "group_near",
                                    "group_passed",
                                )
                            },
                        )
                    )
            if single:
                if item["trials"][state["action"]]["actual"] != state["actual"]:
                    raise ValueError("Reference discharge labels diverged")
                comparisons.append(
                    dict(
                        **key,
                        tags="|".join(item["tags"]),
                        **{
                            k: state[k]
                            for k in (
                                "q",
                                "hidden",
                                "mixed",
                                "unknown",
                                "turn_error",
                                "max_hol",
                                "soon",
                                "missed",
                                "switched",
                            )
                        },
                        **compare(state, item["trials"], h),
                    )
                )
            else:

                def values(mode, h=h, blocks=blocks):
                    return [b["costs"][str(h)]["regional"] for b in blocks[mode]]

                link = sample["lanes"][pair["lane"]]
                pairs.append(
                    dict(
                        **key,
                        **pair,
                        entry_m=link["entry_m"],
                        blocked=link["blocked"],
                        q=link["q"],
                        no_common_best=not set.intersection(*(set(minima(values(k))) for k in blocks)),
                        **interaction(
                            values(str(pair["opened"])), values(str(pair["closed"])), state["previous"]
                        ),
                    )
                )
    for t, labels in seen.items():
        if sorted(labels) != sorted(["E3", "E6", "M1", "M14", "S123", "control", "pair"]):
            raise ValueError(f"Missing sampling groups at t={t}")
    return dict(seed=seed, counts=dict(counts), rates=rates(counts), traces=len(traces), **result)


def write_csv(path, rows):
    fields = dict.fromkeys(k for r in rows for k in r)
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(fields))
        out.writeheader()
        out.writerows(rows)


def stats(values):
    x = [v for v in values if v is not None]
    return dict(n=len(x), mean=fmean(x) if x else None, sd=pstdev(x) if x else None)


def contrasts(rows, pairs, h):
    c = [r for r in rows if r["horizon"] == h]
    p = [r for r in pairs if r["horizon"] == h]
    return dict(
        regret=stats(r["regret"] for r in c),
        network_gain=stats(r["network_gain"] for r in c),
        E3_gain=stats(r["E3_gain"] for r in c if r["hidden"]),
        E6_hold_gain=stats(r["hold_gain"] for r in c if r["missed"]),
        E6_group_gain_15s=stats(r["hold_group_gain"] for r in c if r["missed"]),
        M1_gain=stats(r["M1_gain"] for r in c if r["q"] and not r["unknown"]),
        M14_gain=stats(r["M14_gain"] for r in c if r["max_hol"] and not r["unknown"]),
        M14_served_gap_15s=stats(r["served_gap"] for r in c if r["chosen_hol"]),
        S123_no_common=stats(r["no_common_best"] for r in p),
        S123_flip=stats(r["flip"] for r in p),
        S123_strength=stats(r["strength"] for r in p),
        S123_transfer_loss=stats(r["transfer_loss"] for r in p),
    )


def summarize(folder, config):
    comparisons, pairs, candidates, results, lane_rows = [], [], [], [], []
    total = Counter()
    for seed in config["seeds"]:
        data = analyze_seed(folder / str(seed), seed, config, comparisons, pairs, candidates, lane_rows)
        total.update(data["counts"])
        results.append(data)
    write_csv(folder / "comparisons.csv", comparisons)
    write_csv(folder / "pairs.csv", pairs)
    write_csv(folder / "lane_service.csv", lane_rows)
    write_csv(folder / "candidates.csv", candidates)
    write_csv(
        folder / "seeds.csv",
        [
            {**d["metrics"], **d["rates"], "elapsed_s": d["elapsed_s"], "traces": d["traces"]}
            for d in results
        ],
    )
    metrics = {
        k: stats(r["metrics"][k] for r in results) for k in ("ATT", "AWT", "AQL", "completed_vehicles")
    }
    by_h = {h: contrasts(comparisons, pairs, h) for h in config["horizons"]}
    r = rates(total)
    hol_gap = stats(x["lane_served_gap"] for x in lane_rows if x["hol"])
    summary = dict(
        hol_gap_15s=hol_gap, seeds=results, counts=dict(total), rates=r, metrics=metrics, contrasts=by_h
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    def pct(v):
        return "无样本" if v is None else f"{v:.2%}"

    def fmt(x):
        return f"{x['mean']:.2f} ({x['n']})" if x["n"] else "无样本"

    lines = [
        "# Unicorn 五组交通瓶颈诊断",
        "",
        f"冻结第 1050 轮模型，{len(results)} 个种子，各 {config['seconds']} 秒。"
        f"共 {total['decisions']} 次路口决策，核对 {sum(len(d['verified']) for d in results)} 个原动作分支，"
        f"执行 {sum(d['traces'] for d in results)} 条去重后的分支轨迹（含原动作）。",
        "",
        "基线跨种子均值（括号为种子数）  " + "，".join(k + " " + fmt(v) for k, v in metrics.items()),
        "",
        "## 基线实测",
        "",
        f"- E3　50 米外排队车辆占比 {pct(r['hidden_share'])}，检测区停车至少 6 辆的比例 {pct(r['e2_busy_rate'])}，前后最优相位集合不相交 {pct(r['E3_flip'])}。",
        f"- E6　临近车队失去绿灯的决策比例 {pct(r['lost_green_rate'])}，切换后 15 秒无放行比例 {pct(r['idle_switch_rate'])}。",
        f"- M1　排队车道中混合转向占比 {pct(r['mixed_rate'])}，未知转向车辆占比 {pct(r['unknown_share'])}，转向分解后最优集合不相交 {pct(r['M1_flip'])}。",
        f"- M14　部分放行候选下队首阻塞率 {pct(r['hol_rate'])}，策略已选相位下该比例 {pct(r['chosen_hol_rate'])}。",
        f"- S123　内部连接车道入口有静止车辆阻挡的比例 {pct(r['blocked_rate'])}。基线传送事件共 {total['teleports']} 次。",
        "",
        "## 同一状态的动作对照",
        "",
        "|窗口（秒）|原动作损失|E3 全车道|E6 保持|M1 转向|M14 顺序|S123 反转率|交互强度|",
        "|---|---|---|---|---|---|---|---|",
    ]
    for h, x in by_h.items():
        cells = [fmt(x[k]) for k in ("regret", "E3_gain", "E6_hold_gain", "M1_gain", "M14_gain")]
        lines.append(
            f"|{h}|"
            + "|".join(cells)
            + f"|{pct(x['S123_flip']['mean'])} ({x['S123_flip']['n']})|{fmt(x['S123_strength'])}|"
        )
    lines += [
        "",
        f"在有队首阻塞的候选车道上，与该车道放行最多的相位相比，15 秒内原排队车辆的平均放行差为 {fmt(hol_gap)}。这一差值还受下游空间和相位切换影响。",
        "",
        "括号为样本数。成本为本路口及一跳邻居的累计停车车辆秒。收益为正代表后者降低成本。"
        "E3、M1、M14 比较相邻两种需求排序，E6 比较失去绿灯时保持与实际切换。"
        "原动作损失采用事后最优候选。S123 测试全部 25 种组合，表中选一对放行与封闭连接车道的下游相位，反转要求上游最优集合无交集。",
        "",
        "各组按不同条件筛选，可能重叠。定向抽样结果不能直接外推到全网 ATT。"
        "样本少时请结合逐种子结果检查。口径、分母与原始文件见代码目录 README.md。",
    ]
    (folder / "report.md").write_text("\n".join(lines) + "\n")

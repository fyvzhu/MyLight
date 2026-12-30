"""Analyze frozen-policy validation ATT in each baseline's native training units."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from statistics import fmean, pstdev

# Support both python baselines/<script>.py and python -m baselines.<module>.
if __name__ == "__main__" and not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import convergence as curve

VERSION = "baseline_validation_v1"
METRICS = ("ATT", "AWT", "AQL", "Queue Length", "Trip Completion Rate")


def _options(config):
    opts = config.get("convergence", {})
    fixed = opts.get("minimum_stable_span", opts.get("minimum_stable_updates"))
    if fixed is None:
        ratio = opts.get("minimum_stable_ratio", 1 / 3)
        if curve.number(ratio) is None or not 0 < ratio <= 1:
            raise ValueError("minimum_stable_ratio must be in (0, 1]")
        fixed = math.ceil(config["budget"] * ratio)
    settings = {k: opts.get(k, default) for k, default in curve.DEFAULT_CONFIG.items()}
    settings["minimum_stable_updates"] = fixed
    return curve.validate_config(settings)


def _progress(row):
    return {
        "progress": row.get("progress") if type(row.get("progress")) is int else None,
        "environment_steps": row.get("environment_steps")
        if type(row.get("environment_steps")) is int
        else None,
        "wall_seconds": curve.number(row.get("wall_seconds")),
    }


def _validation(row, seeds):
    report = row.get("report") or {}
    aggregate = report.get("aggregate") or {}
    episodes = report.get("episodes") or []
    valid = bool(episodes) and all(
        (curve.number(ep.get("completed_vehicles")) or 0) > 0
        and (curve.number(ep.get("ATT")) or 0) > 0
        for ep in episodes
    )
    if seeds and [ep.get("seed") for ep in episodes] != seeds:
        valid = False
    metrics = {k: curve.number(aggregate.get(k, {}).get("mean")) for k in METRICS}
    score = curve.number(row.get("score"))
    # A best-so-far score mixed into the series can make a worsening run look flat.
    if (
        valid
        and score is not None
        and math.isclose(score, fmean(ep["ATT"] for ep in episodes))
    ):
        metrics["ATT"] = score
    else:
        metrics["ATT"] = None
    return {
        **_progress(row),
        "metrics": metrics,
        "episodes": [
            {k: curve.number(ep.get(k)) for k in METRICS}
            | {
                "seed": ep.get("seed"),
                "completed_vehicles": curve.number(ep.get("completed_vehicles")),
            }
            for ep in episodes
        ],
    }


def build_data(config, history, training, complete=True):
    """Store only training and validation series, with invalid scores kept as gaps."""
    seeds = list(config.get("validation_seeds") or [])
    if not seeds and history:
        episodes = (history[0].get("report") or {}).get("episodes") or []
        seeds = [ep.get("seed") for ep in episodes]
    meta = {
        key: config.get(key)
        for key in ("algorithm", "budget", "unit", "seed", "validation_interval")
    }
    meta.update(complete=complete, validation_seeds=seeds)
    return {
        "format_version": VERSION,
        "reference": curve.REFERENCE,
        "metadata": meta,
        "analysis_config": _options(config),
        "validation": [_validation(row, seeds) for row in history],
        "training": [
            {
                **_progress(row),
                "reward": curve.number(row.get("reward")),
                "loss": curve.number(row.get("loss")),
                "optimizer_updates": row.get("optimizer_updates"),
            }
            for row in training
        ],
    }


def _tail(rows):
    """Raw validation ATT slope per unit of progress, irrespective of evaluation spacing."""
    x = [row["progress"] for row in rows[-5:]]
    y = [row["metrics"]["ATT"] for row in rows[-5:]]
    stats = {"count": len(y), "mean": None, "std": None, "slope": None}
    if len(y) < 5 or None in y or None in x:
        return stats
    mx, my = fmean(x), fmean(y)
    ss = sum((a - mx) ** 2 for a in x)
    if ss:
        stats.update(
            mean=my,
            std=pstdev(y),
            slope=sum((a - mx) * (b - my) for a, b in zip(x, y)) / ss,
        )
    return stats


def analyze_data(data):
    if data["format_version"] != VERSION:
        raise ValueError("Unsupported learning data format")
    meta, cfg, rows = data["metadata"], data["analysis_config"], data["validation"]
    progress = [row["progress"] for row in rows]
    att = [row["metrics"]["ATT"] for row in rows]
    try:
        result = curve.analyze_curve(progress, att, cfg)
    except ValueError as exc:
        # Keep malformed progress visible in the export, never reorder or bridge gaps.
        result = curve.analyze_curve([], [], cfg)
        result.update(
            status="invalid_measurements",
            reason=str(exc),
            validation_points=len(rows),
            smoothed_att=[None] * len(rows),
        )
    if not meta["complete"] or (
        result["status"] == "converged" and progress[-1] < meta["budget"]
    ):
        result.update(
            status="incomplete_training",
            reason="Training or final validation is incomplete",
            estimated_convergence_update=None,
            confirmation_update=None,
            CR=None,
            observed_stable_updates=None,
        )
    best = min(
        (row for row in rows if row["metrics"]["ATT"] is not None),
        key=lambda row: row["metrics"]["ATT"],
        default=None,
    )
    tc = result["estimated_convergence_update"]
    stable = next(
        (row for row in rows if tc is not None and row["progress"] == tc), None
    )
    for label, row in (("best", best), ("convergence", stable)):
        for key in ("progress", "environment_steps", "wall_seconds"):
            result[f"{label}_{key}"] = row[key] if row else None
    result.update(
        format_version=VERSION,
        reference=curve.REFERENCE,
        metadata=meta,
        analysis_config=cfg,
        minimum_stable_span=cfg["minimum_stable_updates"],
        best_att=best["metrics"]["ATT"] if best else None,
        last_5=_tail(rows),
        interpretation="Progress and update fields use the declared training unit. Best and last five use raw validation ATT. Empirical stability can include degraded performance.",
    )
    return result


def _plot(data, summary, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(13, 10), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2).flatten()
    rows, train, meta = data["validation"], data["training"], data["metadata"]
    xs = [row["progress"] for row in rows]
    xt = [row["progress"] for row in train]
    blue, orange, green = "#27659a", "#b35417", "#13805b"
    for ax, title, unit in zip(
        axes,
        (
            "Validation travel time",
            "Training reward",
            "Validation waiting time",
            "Validation queues",
            "Validation trip completion rate",
            "Training loss",
        ),
        (
            "ATT (s)",
            "Reward",
            "AWT (s)",
            "AQL (vehicles / intersection)",
            "Vehicles / s",
            "Loss",
        ),
    ):
        ax.set(title=title, ylabel=unit, xlabel="Completed " + meta["unit"])
        ax.grid(alpha=0.18)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines["top"].set_visible(False)

    def series(ax, x, y, color, label):
        ax.plot(
            x,
            [v if v is not None else math.nan for v in y],
            "o-",
            ms=3 if len(x) < 200 else 0,
            lw=1.5,
            color=color,
            label=label,
        )
        if label in ("Reward", "Loss") and not any(v is not None for v in y):
            ax.set(xticks=[], yticks=[])
            ax.text(
                0.5,
                0.5,
                "No measurements",
                transform=ax.transAxes,
                ha="center",
                color="#636363",
            )

    for i, key in ((0, "ATT"), (2, "AWT"), (3, "AQL"), (4, "Trip Completion Rate")):
        series(axes[i], xs, [row["metrics"][key] for row in rows], blue, key)
    for i, key in ((1, "reward"), (5, "loss")):
        series(axes[i], xt, [row[key] for row in train], green, key.title())
    queue = axes[3].twinx()
    queue.set_ylabel("Queue Length (vehicles / lane)", color=orange)
    axes[3].yaxis.label.set_color(blue)
    queue.spines["top"].set_visible(False)
    queue.tick_params(axis="y", colors=orange)
    axes[3].tick_params(axis="y", colors=blue)
    series(
        queue,
        xs,
        [row["metrics"]["Queue Length"] for row in rows],
        orange,
        "Queue Length",
    )
    att = axes[0]
    series(att, xs, summary["smoothed_att"], orange, "Trailing mean")
    if summary["tolerance_band"]:
        att.axhspan(
            *summary["tolerance_band"], color=green, alpha=0.1, label="Tolerance"
        )
    if summary["convergence_progress"] is not None:
        att.axvline(
            summary["convergence_progress"], ls="--", color=green, label="Stable from"
        )
    att.legend(fontsize=8, loc="best")
    fig.suptitle(
        f"{meta['algorithm']}  |  {summary['status'].replace('_', ' ')}  |  Budget {meta['budget']} {meta['unit']}",
        fontsize=15,
    )
    temporary = output / "learning_curve.png.tmp"
    try:
        fig.savefig(temporary, format="png", dpi=150)
        os.replace(temporary, output / "learning_curve.png")
    finally:
        temporary.unlink(missing_ok=True)
        fig.clear()


def regenerate(input_path, output=None):
    path = Path(input_path)
    data = json.loads(path.read_text())
    folder = Path(output) if output else path.parent
    summary = analyze_data(data)
    curve.write_json(folder / "summary.json", summary)
    _plot(data, summary, folder)
    return summary


def finish(
    run: Path,
    config: dict,
    history: list[dict],
    training: list[dict],
    complete: bool = True,
):
    path = Path(run) / "convergence" / "learning_data.json"
    curve.write_json(path, build_data(config, history, training, complete))
    return regenerate(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    from loguru import logger

    from baselines.core.config import logging

    logging("convergence", "analysis")
    with logger.catch(reraise=True):
        report = regenerate(args.input, args.output)
        logger.info("收敛分析完成 输入={} 状态={}", args.input, report["status"])
    print(
        json.dumps(
            {k: report[k] for k in ("status", "best_progress", "convergence_progress")}
        )
    )

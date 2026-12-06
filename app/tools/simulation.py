"""给 Agent 使用的仿真实验工具集：全部基于 lab_data.py 的静态数据确定性推导。"""

from __future__ import annotations

import hashlib
from typing import Literal

from langchain_core.tools import tool

from .lab_data import EXPERIMENTS, EXPERIMENT_BY_ID, METRIC_DEFINITIONS

_METRIC_ALIASES = {
    "p95": "p95_latency_ms",
    "尾延迟": "p95_latency_ms",
    "成功率": "success_rate",
    "时延": "avg_latency_ms",
    "延迟": "avg_latency_ms",
    "吞吐": "throughput_per_h",
    "能耗": "energy_kwh",
}

_LOWER_IS_BETTER = {"avg_latency_ms", "p95_latency_ms", "energy_kwh"}


def _jitter(key: str, amplitude: float) -> float:
    """由字符串派生的确定性扰动，避免每次运行结果不同。"""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    unit = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    return (unit - 0.5) * 2 * amplitude


def _metrics_for(experiment: dict, strategy: str, iterations: int, noise_level: float) -> dict:
    gain = experiment["optimized_gain"] if strategy == "optimized" else {k: 0.0 for k in experiment["optimized_gain"]}
    metrics = {}
    for key, base in experiment["baseline"].items():
        factor = 1.0 + gain[key]
        jitter = 1.0 + _jitter(f"{experiment['id']}|{key}|{strategy}|{iterations}|{noise_level}", noise_level)
        value = base * factor * jitter
        if key == "success_rate":
            value = min(0.999, max(0.01, value))
            metrics[key] = round(value, 4)
        elif key in {"throughput_per_h", "p95_latency_ms", "avg_latency_ms"}:
            metrics[key] = round(value, 1)
        else:
            metrics[key] = round(value, 2)
    return metrics


def _metric_key(metric: str) -> str:
    metric = metric.strip().lower()
    if metric in METRIC_DEFINITIONS:
        return metric
    for alias, key in _METRIC_ALIASES.items():
        if alias in metric:
            return key
    return "success_rate"


@tool
def list_experiments() -> dict:
    """列出所有可运行的仿真实验，返回实验 ID、名称和场景摘要。无参数。"""
    return {
        "total": len(EXPERIMENTS),
        "experiments": [
            {
                "id": item["id"],
                "name": item["name"],
                "scenario": item["scenario"],
                "description": item["description"],
                "aliases": item["aliases"],
            }
            for item in EXPERIMENTS
        ],
        "hint": "使用 run_simulation 运行实验，或使用 compare_experiments 横向对比。",
    }


@tool
def get_experiment_config(experiment_id: str) -> dict:
    """查询某个仿真实验的配置参数与基线指标。

    参数:
        experiment_id: 实验 ID，例如 exp-001。
    """
    experiment = EXPERIMENT_BY_ID.get(experiment_id.strip().lower())
    if not experiment:
        return {"error": f"未找到实验 {experiment_id}", "available_ids": list(EXPERIMENT_BY_ID)}
    return {
        "id": experiment["id"],
        "name": experiment["name"],
        "scenario": experiment["scenario"],
        "description": experiment["description"],
        "parameters": experiment["parameters"],
        "baseline_metrics": experiment["baseline"],
    }


@tool
def run_simulation(
    experiment_id: str,
    iterations: int = 500,
    noise_level: float = 0.02,
    strategy: Literal["baseline", "optimized"] = "optimized",
) -> dict:
    """运行一次仿真实验，返回关键指标与结论（数据由静态基线确定性推导）。

    参数:
        experiment_id: 实验 ID，例如 exp-001。
        iterations: 仿真迭代次数，影响随机扰动的种子，默认 500。
        noise_level: 扰动幅度，0 表示完全确定性，默认 0.02。
        strategy: baseline 为原始策略，optimized 为优化策略，默认 optimized。
    """
    experiment = EXPERIMENT_BY_ID.get(experiment_id.strip().lower())
    if not experiment:
        return {"error": f"未找到实验 {experiment_id}", "available_ids": list(EXPERIMENT_BY_ID)}
    iterations = max(1, min(int(iterations), 100_000))
    noise_level = max(0.0, min(float(noise_level), 0.5))
    strategy = "optimized" if str(strategy).lower() not in ("baseline", "optimized") else str(strategy).lower()
    metrics = _metrics_for(experiment, strategy, iterations, noise_level)
    baseline = experiment["baseline"]
    improvement = {
        key: round((metrics[key] - value) / value, 4) if value else 0.0
        for key, value in baseline.items()
    }
    wins = [
        METRIC_DEFINITIONS[key]["name"]
        for key, delta in improvement.items()
        if (delta > 0) != (key in _LOWER_IS_BETTER)
    ]
    return {
        "experiment_id": experiment["id"],
        "experiment_name": experiment["name"],
        "strategy": strategy,
        "iterations": iterations,
        "noise_level": noise_level,
        "metrics": metrics,
        "vs_baseline": improvement,
        "conclusion": f"{strategy} 策略在 {len(wins)}/{len(improvement)} 项指标上优于基线"
        + (f"：{'、'.join(wins)}" if wins else "，未观察到明显改善"),
        "note": "本工具使用写死的实验基线 + 确定性扰动，不执行真实物理仿真。",
    }


@tool
def compare_experiments(experiment_ids: list[str], metric: str = "success_rate") -> dict:
    """按指定指标横向对比多个实验（使用优化策略的指标），给出排名与推荐。

    参数:
        experiment_ids: 至少 2 个实验 ID，例如 ["exp-001", "exp-002"]。
        metric: 对比指标，支持 success_rate / avg_latency_ms / p95_latency_ms /
            throughput_per_h / energy_kwh，也支持中文如“成功率”“时延”。
    """
    metric_key = _metric_key(metric)
    if len(experiment_ids) < 2:
        return {"error": "compare_experiments 至少需要 2 个实验 ID", "example": ["exp-001", "exp-002"]}
    rows = []
    for experiment_id in experiment_ids:
        experiment = EXPERIMENT_BY_ID.get(experiment_id.strip().lower())
        if not experiment:
            return {"error": f"未找到实验 {experiment_id}", "available_ids": list(EXPERIMENT_BY_ID)}
        metrics = _metrics_for(experiment, "optimized", 500, 0.0)
        rows.append(
            {
                "id": experiment["id"],
                "name": experiment["name"],
                "value": metrics[metric_key],
                "baseline_value": experiment["baseline"][metric_key],
            }
        )
    rows.sort(key=lambda row: row["value"], reverse=metric_key not in _LOWER_IS_BETTER)
    best, worst = rows[0], rows[-1]
    definition = METRIC_DEFINITIONS[metric_key]
    delta = round(best["value"] - worst["value"], 4)
    return {
        "metric": metric_key,
        "metric_name": definition["name"],
        "direction": definition["direction"],
        "ranking": rows,
        "winner": best["id"],
        "winner_name": best["name"],
        "spread": delta,
        "recommendation": f"若只关注{definition['name']}（{definition['direction']}），推荐 {best['name']}（{best['id']}），领先幅度 {abs(delta)}。",
        "note": "对比基于静态基线推导，仅用于演示 Agent 的多步工具调用。",
    }


@tool
def explain_metric(metric: str) -> dict:
    """解释某个仿真指标的含义、单位与计算方式。

    参数:
        metric: 指标名，例如 success_rate、吞吐量、能耗、P95。
    """
    key = _metric_key(metric)
    definition = METRIC_DEFINITIONS[key]
    return {"metric": key, **definition}


SIMULATION_TOOLS = [list_experiments, get_experiment_config, run_simulation, compare_experiments, explain_metric]

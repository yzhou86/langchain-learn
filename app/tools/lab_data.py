"""仿真实验的静态种子数据（写死在代码里，便于离线演示）。"""

from __future__ import annotations

EXPERIMENTS: list[dict] = [
    {
        "id": "exp-001",
        "name": "港口 AGV 穿梭车路径优化",
        "scenario": "port_shuttle",
        "description": "20 台 AGV 在集装箱码头执行取箱任务，比较静态路径与动态重调度策略。",
        "aliases": ["港口", "穿梭车", "agv", "码头"],
        "parameters": {
            "vehicles": 20,
            "tasks": 480,
            "map_size": "240m x 160m",
            "time_limit_s": 3600,
            "scheduler": "dynamic-replan-v2",
        },
        "baseline": {
            "success_rate": 0.912,
            "avg_latency_ms": 182.0,
            "p95_latency_ms": 421.0,
            "throughput_per_h": 720,
            "energy_kwh": 48.6,
        },
        "optimized_gain": {
            "success_rate": 0.061,
            "avg_latency_ms": -0.18,
            "p95_latency_ms": -0.24,
            "throughput_per_h": 0.14,
            "energy_kwh": -0.11,
        },
    },
    {
        "id": "exp-002",
        "name": "无人机编队避障仿真",
        "scenario": "uav_formation",
        "description": "8 架无人机穿越障碍走廊，评估编队控制算法在风扰下的稳定性。",
        "aliases": ["无人机", "编队", "避障", "uav"],
        "parameters": {
            "drones": 8,
            "obstacles": 36,
            "wind_speed_mps": 6.5,
            "time_limit_s": 900,
            "controller": "mpc-consensus-v3",
        },
        "baseline": {
            "success_rate": 0.864,
            "avg_latency_ms": 96.0,
            "p95_latency_ms": 255.0,
            "throughput_per_h": 340,
            "energy_kwh": 12.4,
        },
        "optimized_gain": {
            "success_rate": 0.094,
            "avg_latency_ms": -0.12,
            "p95_latency_ms": -0.19,
            "throughput_per_h": 0.09,
            "energy_kwh": -0.07,
        },
    },
    {
        "id": "exp-003",
        "name": "LLM 客服调度策略 A/B",
        "scenario": "llm_dispatch",
        "description": "模拟 5000 通客服会话，对比规则路由与 LLM 语义路由的分流效果。",
        "aliases": ["调度", "客服", "llm", "路由", "ab"],
        "parameters": {
            "sessions": 5000,
            "queues": 6,
            "arrival_rate_per_min": 42,
            "time_limit_s": 7200,
            "router": "semantic-bert-zh",
        },
        "baseline": {
            "success_rate": 0.938,
            "avg_latency_ms": 245.0,
            "p95_latency_ms": 610.0,
            "throughput_per_h": 1180,
            "energy_kwh": 26.8,
        },
        "optimized_gain": {
            "success_rate": 0.033,
            "avg_latency_ms": -0.22,
            "p95_latency_ms": -0.31,
            "throughput_per_h": 0.11,
            "energy_kwh": -0.05,
        },
    },
]

METRIC_DEFINITIONS: dict[str, dict] = {
    "success_rate": {
        "name": "任务成功率",
        "unit": "%",
        "direction": "越高越好",
        "definition": "在给定时限内完成且通过校验的任务数 / 总任务数。",
        "formula": "completed_valid_tasks / total_tasks",
    },
    "avg_latency_ms": {
        "name": "平均响应时延",
        "unit": "ms",
        "direction": "越低越好",
        "definition": "从任务下发到首次有效结果返回的平均耗时。",
        "formula": "sum(task_latency) / task_count",
    },
    "p95_latency_ms": {
        "name": "P95 尾延迟",
        "unit": "ms",
        "direction": "越低越好",
        "definition": "95% 分位的任务时延，用于观察长尾问题。",
        "formula": "percentile(task_latency, 0.95)",
    },
    "throughput_per_h": {
        "name": "每小时吞吐",
        "unit": "tasks/h",
        "direction": "越高越好",
        "definition": "单位时间内完成的有效任务数量。",
        "formula": "completed_tasks / duration_hours",
    },
    "energy_kwh": {
        "name": "能耗",
        "unit": "kWh",
        "direction": "越低越好",
        "definition": "仿真周期内集群/机队的累计耗电量。",
        "formula": "sum(device_power_kw * active_hours)",
    },
}

EXPERIMENT_BY_ID = {item["id"]: item for item in EXPERIMENTS}

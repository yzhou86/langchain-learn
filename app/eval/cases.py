"""Agent 验证用例集：预期工具轨迹 + 回答关键词。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    """一条评测用例。

    参数:
        case_id: 用例唯一 ID，出现在评测报告中。
        prompt: 送给 Agent 的用户输入。
        category: 用例类别（单工具 / 参数 / 多步 / 指标解释）。
        expected_trajectory: 预期的工具调用分组；每个内层列表代表一次 AI 消息中
            并行发出的 tool_calls，外层顺序代表 Agent 的推理步数。
        expected_keywords: 最终回答中必须出现的关键词（全部命中才算通过）。
        description: 用例说明，展示在 Web 评测页。
    """

    case_id: str
    prompt: str
    category: str
    expected_trajectory: list[list[dict]]
    expected_keywords: tuple[str, ...]
    description: str = ""


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="EV-01",
        category="工具选择",
        prompt="列出所有可运行的仿真实验",
        description="验证 Agent 面对目录类问题时选择 list_experiments，且不编造实验。",
        expected_trajectory=[[{"name": "list_experiments", "args": {}}]],
        expected_keywords=("exp-001", "exp-002", "exp-003"),
    ),
    EvalCase(
        case_id="EV-02",
        category="参数提取",
        prompt="查看 exp-001 的实验配置参数",
        description="验证从自然语言中提取实验 ID 并传入 get_experiment_config。",
        expected_trajectory=[[{"name": "get_experiment_config", "args": {"experiment_id": "exp-001"}}]],
        expected_keywords=("exp-001", "vehicles", "dynamic-replan-v2"),
    ),
    EvalCase(
        case_id="EV-03",
        category="工具选择",
        prompt="运行 exp-002 仿真，对比基线效果",
        description="验证运行类意图调用 run_simulation，并正确传递实验 ID。",
        expected_trajectory=[[{"name": "run_simulation", "args": {"experiment_id": "exp-002"}}]],
        expected_keywords=("exp-002", "success_rate", "optimized"),
    ),
    EvalCase(
        case_id="EV-04",
        category="多步规划",
        prompt="先运行港口和无人机实验，再按吞吐量对比",
        description="验证多步轨迹：先并行运行两个实验，再调用 compare_experiments 并按吞吐排序。",
        expected_trajectory=[
            [
                {"name": "run_simulation", "args": {"experiment_id": "exp-001"}},
                {"name": "run_simulation", "args": {"experiment_id": "exp-002"}},
            ],
            [{"name": "compare_experiments", "args": {"experiment_ids": ["exp-001", "exp-002"], "metric": "throughput_per_h"}}],
        ],
        expected_keywords=("每小时吞吐", "exp-001", "exp-002"),
    ),
    EvalCase(
        case_id="EV-05",
        category="指标解释",
        prompt="解释一下 P95 尾延迟指标的含义",
        description="验证指标别名映射到 explain_metric 的 p95_latency_ms 参数。",
        expected_trajectory=[[{"name": "explain_metric", "args": {"metric": "p95_latency_ms"}}]],
        expected_keywords=("P95 尾延迟", "95%"),
    ),
    EvalCase(
        case_id="EV-06",
        category="工具内工作流",
        prompt="用 LangGraph 工作流分析 exp-003 的风险",
        description="验证工作流意图调用 run_workflow_analysis，并由工具内部状态机返回风险报告。",
        expected_trajectory=[[{"name": "run_workflow_analysis", "args": {"experiment_id": "exp-003"}}]],
        expected_keywords=("exp-003", "风险等级", "工作流"),
    ),
]

"""工具内部的 LangGraph 工作流：把一次风险分析拆成多个可追踪节点。"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from langchain_core.callbacks import Callbacks
from langchain_core.tools import tool
from langgraph.graph import END, StateGraph

from .lab_data import EXPERIMENT_BY_ID
from .simulation import _metrics_for


class AnalysisState(TypedDict, total=False):
    """工作流在各节点之间流转的状态。

    字段:
        experiment_id: 待分析的实验 ID。
        focus: 分析关注点，当前支持 ``risk`` / ``efficiency``。
        metrics: collect_metrics 节点写入的仿真指标。
        flags: evaluate_risk 节点识别出的风险项。
        risk_level: low / medium / high。
        steps: 工作流实际经过的节点名，便于在追踪中核对分支。
        report: build_report 节点生成的最终结构化结果。
        errors: 校验失败时记录的错误信息。
    """

    experiment_id: str
    focus: str
    metrics: dict[str, float]
    flags: list[str]
    risk_level: str
    steps: list[str]
    report: dict[str, Any]
    errors: list[str]


class SimulationAnalysisWorkflow:
    """在单个 Tool 内部运行的 LangGraph 状态机。

    参数:
        name: 编译后图的名称，出现在 LangChain 回调事件的 name 字段中。
        iterations: 传给静态基线推导的迭代次数，控制确定性扰动种子。
        risk_thresholds: 风险/效率判定阈值，传入的键会覆盖默认值。
    """

    def __init__(
        self,
        name: str = "simulation-analysis-workflow",
        iterations: int = 500,
        risk_thresholds: dict[str, float] | None = None,
    ) -> None:
        self.name = name
        self.iterations = iterations
        defaults = {
            "min_success_rate": 0.95,
            "max_p95_latency_ms": 350.0,
            "max_energy_kwh": 45.0,
            "min_throughput_ratio": 0.95,
            "max_energy_ratio": 1.0,
        }
        self.risk_thresholds = {**defaults, **(risk_thresholds or {})}
        self._graph = None

    def validate_input(self, state: AnalysisState) -> dict[str, Any]:
        """校验并规范化实验 ID 与关注点，决定后续分支。"""
        errors: list[str] = []
        experiment_id = str(state.get("experiment_id", "")).strip().lower()
        focus = str(state.get("focus", "risk")).strip().lower()
        if experiment_id not in EXPERIMENT_BY_ID:
            errors.append(f"未知实验 {state.get('experiment_id')}")
        if focus not in ("risk", "efficiency"):
            errors.append(f"不支持的关注点 {state.get('focus')}")
        return {
            "experiment_id": experiment_id,
            "focus": focus,
            "errors": errors,
            "steps": ["validate_input"],
        }

    def collect_metrics(self, state: AnalysisState) -> dict[str, Any]:
        """读取静态基线并计算优化策略指标。"""
        experiment = EXPERIMENT_BY_ID[state["experiment_id"]]
        metrics = _metrics_for(experiment, "optimized", self.iterations, 0.02)
        return {"metrics": metrics, "steps": state.get("steps", []) + ["collect_metrics"]}

    def evaluate_risk(self, state: AnalysisState) -> dict[str, Any]:
        """按关注点与阈值识别异常项并给出等级。"""
        metrics = state.get("metrics", {})
        flags: list[str] = []
        if state.get("focus") == "efficiency":
            baseline = EXPERIMENT_BY_ID[state["experiment_id"]]["baseline"]
            if metrics.get("throughput_per_h", 0.0) < baseline["throughput_per_h"] * self.risk_thresholds["min_throughput_ratio"]:
                flags.append("吞吐低于基线")
            if metrics.get("energy_kwh", 0.0) > baseline["energy_kwh"] * self.risk_thresholds["max_energy_ratio"]:
                flags.append("能耗高于基线")
        else:
            if metrics.get("success_rate", 1.0) < self.risk_thresholds["min_success_rate"]:
                flags.append("成功率偏低")
            if metrics.get("p95_latency_ms", 0.0) > self.risk_thresholds["max_p95_latency_ms"]:
                flags.append("P95 尾延迟偏高")
            if metrics.get("energy_kwh", 0.0) > self.risk_thresholds["max_energy_kwh"]:
                flags.append("能耗偏高")
        level = "high" if len(flags) >= 2 else "medium" if flags else "low"
        return {"flags": flags, "risk_level": level, "steps": state.get("steps", []) + ["evaluate_risk"]}

    def build_report(self, state: AnalysisState) -> dict[str, Any]:
        """把工作流状态收敛成工具返回值。"""
        steps = state.get("steps", []) + ["build_report"]
        if state.get("errors"):
            report = {
                "error": "；".join(state["errors"]),
                "available_ids": list(EXPERIMENT_BY_ID),
            }
        else:
            report = {
                "experiment_id": state["experiment_id"],
                "focus": state.get("focus", "risk"),
                "risk_level": state.get("risk_level", "unknown"),
                "flags": state.get("flags", []),
                "metrics": state.get("metrics", {}),
                "conclusion": (
                    f"工作流分析完成：{state['experiment_id']} "
                    f"{'效率评估' if state.get('focus') == 'efficiency' else '风险等级'} "
                    f"{state.get('risk_level', 'unknown')}"
                ),
                "note": "该结果由 Tool 内部的 LangGraph 工作流生成，节点可在 Trace 中查看。",
            }
        return {"report": report, "steps": steps}

    @staticmethod
    def _route_after_validation(state: AnalysisState) -> Literal["collect_metrics", "build_report"]:
        return "build_report" if state.get("errors") else "collect_metrics"

    def build(self):
        """编译返回 StateGraph；节点名会成为追踪中的 chain span 名称。"""
        builder = StateGraph(AnalysisState)
        builder.add_node("validate_input", self.validate_input)
        builder.add_node("collect_metrics", self.collect_metrics)
        builder.add_node("evaluate_risk", self.evaluate_risk)
        builder.add_node("build_report", self.build_report)
        builder.set_entry_point("validate_input")
        builder.add_conditional_edges(
            "validate_input",
            self._route_after_validation,
            {"collect_metrics": "collect_metrics", "build_report": "build_report"},
        )
        builder.add_edge("collect_metrics", "evaluate_risk")
        builder.add_edge("evaluate_risk", "build_report")
        builder.add_edge("build_report", END)
        return builder.compile()

    def run(
        self,
        experiment_id: str,
        focus: str = "risk",
        callbacks: Callbacks | None = None,
    ) -> dict[str, Any]:
        """运行工作流并返回 report。

        参数:
            experiment_id: 实验 ID。
            focus: risk 或 efficiency。
            callbacks: LangChain 注入的回调管理器，用于把节点写入 Langfuse/本地追踪。
        """
        state: AnalysisState = {"experiment_id": experiment_id, "focus": focus}
        if self._graph is None:
            self._graph = self.build()
        result = self._graph.invoke(
            state,
            config={
                "callbacks": callbacks,
                "tags": ["langgraph-workflow", "inside-tool"],
                "run_name": self.name,
            },
        )
        return result.get("report", {"error": "工作流未生成报告"})


_WORKFLOW = SimulationAnalysisWorkflow()


@tool
def run_workflow_analysis(experiment_id: str, focus: str = "risk", callbacks: Callbacks | None = None) -> dict:
    """调用内部 LangGraph 工作流分析仿真实验的风险，返回指标、风险等级和风险项。

    参数:
        experiment_id: 实验 ID，例如 exp-001。
        focus: 关注点，risk 或 efficiency，默认 risk。
        callbacks: 由 LangChain 自动注入的追踪回调，调用方无需填写。
    """
    return _WORKFLOW.run(experiment_id, focus, callbacks)

"""离线规则模型：一个真正的 BaseChatModel 实现，会输出标准的 tool_calls。

没有 OpenAI Key 也能完整演示 Agent -> Tool -> Agent 循环与 Langfuse 追踪。
配置 OPENAI_API_KEY 后，factory 会改用 ChatOpenAI，本文件不参与。
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, Field

from app.tools.lab_data import EXPERIMENTS

_EXPERIMENT_IDS = [item["id"] for item in EXPERIMENTS]


@dataclass
class _Step:
    """一次工具调用批次。"""

    tool_name: str
    args_list: list[dict[str, Any]]


@dataclass
class _Plan:
    """规则模型根据用户输入生成的执行计划。"""

    intent: str
    thinking: str
    steps: list[_Step]


def _detect_ids(text: str) -> list[str]:
    """从自然语言中提取实验 ID 或别名。"""
    lowered = text.lower()
    found: list[str] = []
    for match in re.findall(r"exp[-_]?0*(\d+)", lowered):
        candidate = f"exp-{int(match):03d}"
        if candidate in _EXPERIMENT_IDS and candidate not in found:
            found.append(candidate)
    for item in EXPERIMENTS:
        for alias in item["aliases"]:
            matched = (
                bool(re.search(r"\b" + re.escape(alias) + r"\b", lowered))
                if alias.isascii()
                else alias in lowered
            )
            if matched and item["id"] not in found:
                found.append(item["id"])
                break
    return found


def _infer_metric(text: str) -> str:
    lowered = text.lower()
    for keyword, metric in [
        ("p95", "p95_latency_ms"),
        ("尾延迟", "p95_latency_ms"),
        ("时延", "avg_latency_ms"),
        ("延迟", "avg_latency_ms"),
        ("吞吐", "throughput_per_h"),
        ("能耗", "energy_kwh"),
        ("成功率", "success_rate"),
    ]:
        if keyword in lowered:
            return metric
    return "success_rate"


def _plan_for(text: str) -> _Plan | None:
    """用关键词规则决定工具组合；一次可规划多步以支持复杂 demo。"""
    lowered = text.lower().replace("可运行", "").replace("对比基线", "").replace("与基线", "")
    ids = _detect_ids(text)
    wants_compare = any(k in lowered for k in ["对比", "比较", "哪个", "优劣", "排名", "compare"])
    wants_run = any(k in lowered for k in ["运行", "仿真", "执行", "跑", "run", "simulate"])
    wants_config = any(k in lowered for k in ["配置", "参数", "设置", "config"])
    wants_explain = any(k in lowered for k in ["解释", "定义", "含义", "什么是", "explain"])
    wants_list = any(k in lowered for k in ["列表", "列出", "有哪些", "所有", "目录", "list"])
    wants_workflow = any(k in lowered for k in ["工作流", "workflow", "风险评估", "风险分析", "深度分析"])

    if wants_workflow:
        eid = ids[0] if ids else _EXPERIMENT_IDS[0]
        return _Plan(
            intent="run_workflow_analysis",
            thinking=f"用户要求在工作流中分析实验风险，调用 run_workflow_analysis({eid}, focus=risk)。",
            steps=[_Step("run_workflow_analysis", [{"experiment_id": eid, "focus": "risk"}])],
        )
    if wants_explain and not (wants_compare and len(ids) >= 2):
        return _Plan(
            intent="explain_metric",
            thinking=f"用户想理解指标含义，先解析关键词并调用 explain_metric（指标={_infer_metric(text)}）。",
            steps=[_Step("explain_metric", [{"metric": _infer_metric(text)}])],
        )
    if wants_compare:
        selected = ids[:3] if len(ids) >= 2 else _EXPERIMENT_IDS[:2]
        steps: list[_Step] = []
        if wants_run:
            steps.append(_Step("run_simulation", [{"experiment_id": eid} for eid in selected]))
        steps.append(_Step("compare_experiments", [{"experiment_ids": selected, "metric": _infer_metric(text)}]))
        return _Plan(
            intent="compare_experiments",
            thinking=f"用户要对比实验 {', '.join(selected)}"
            + ("，先逐个运行再横向比较。" if wants_run else "，直接调用比较工具。"),
            steps=steps,
        )
    if wants_config:
        eid = ids[0] if ids else _EXPERIMENT_IDS[0]
        return _Plan(
            intent="get_experiment_config",
            thinking=f"用户想查看实验配置，调用 get_experiment_config({eid})。",
            steps=[_Step("get_experiment_config", [{"experiment_id": eid}])],
        )
    if wants_list:
        return _Plan(
            intent="list_experiments",
            thinking="用户想了解可用实验，调用 list_experiments 获取实验目录。",
            steps=[_Step("list_experiments", [{}])],
        )
    if wants_run:
        selected = ids or _EXPERIMENT_IDS[:1]
        return _Plan(
            intent="run_simulation",
            thinking=f"用户想运行仿真实验，调用 run_simulation（{', '.join(selected)}）。",
            steps=[_Step("run_simulation", [{"experiment_id": eid} for eid in selected])],
        )
    return None


def _round(value: Any, digits: int = 4) -> Any:
    return round(value, digits) if isinstance(value, float) else value


def _summarize(plan: _Plan | None, tool_messages: list[ToolMessage], text: str) -> str:
    """把工具结果整理成可读的中文回答，并显式展示推理过程。"""
    lines = ["**思考过程**"]
    if plan:
        lines.append(f"1. 识别意图：{plan.intent}")
        lines.append(f"2. 决策依据：{plan.thinking}")
    else:
        lines.append("1. 识别意图：一般性咨询，无需调用工具。")
    lines.append("")
    lines.append("**执行结果**")
    if not tool_messages:
        lines.append("当前演示支持：列出实验、查看配置、运行仿真、对比实验、解释指标、LangGraph 工作流分析。")
        lines.append("试试输入：『运行 exp-001』或『用工作流分析 exp-002 的风险』。")
    for message in tool_messages:
        try:
            payload = json.loads(message.content)
        except (TypeError, ValueError):
            payload = {"raw": str(message.content)}
        if not isinstance(payload, dict):
            payload = {"value": payload}
        if "error" in payload:
            lines.append(f"- {message.name}：失败 — {payload['error']}")
            continue
        if message.name == "list_experiments":
            for item in payload.get("experiments", []):
                lines.append(f"- {item['id']} {item['name']}（{item['scenario']}）")
        elif message.name == "get_experiment_config":
            params = payload.get("parameters", {})
            lines.append(f"- {payload.get('id')} {payload.get('name')}：{json.dumps(params, ensure_ascii=False)}")
        elif message.name == "run_simulation":
            lines.append(
                f"- {payload.get('experiment_id')} [{payload.get('strategy')}]："
                + "、".join(f"{k}={_round(v)}" for k, v in payload.get("metrics", {}).items())
            )
            lines.append(f"  - 结论：{payload.get('conclusion', '')}")
        elif message.name == "compare_experiments":
            lines.append(f"- 指标：{payload.get('metric_name')}（{payload.get('direction')}）")
            for index, row in enumerate(payload.get("ranking", []), start=1):
                lines.append(f"  - 第{index}名：{row['name']} = {_round(row['value'])}")
            lines.append(f"  - {payload.get('recommendation', '')}")
        elif message.name == "explain_metric":
            lines.append(
                f"- {payload.get('name')}（{payload.get('unit')}，{payload.get('direction')}）："
                f"{payload.get('definition')}"
            )
            lines.append(f"  - 公式：{payload.get('formula')}")
        elif message.name == "run_workflow_analysis":
            label = "效率评估" if payload.get("focus") == "efficiency" else "风险等级"
            lines.append(f"- {payload.get('experiment_id')} 工作流分析：{label} {payload.get('risk_level')}")
            lines.append(f"  - 异常项：{'、'.join(payload.get('flags', [])) or '无'}")
            lines.append("  - 指标：" + "、".join(f"{k}={_round(v)}" for k, v in payload.get("metrics", {}).items()))
            lines.append(f"  - {payload.get('conclusion', '')}（节点可在可观测性页展开查看）")
        else:
            lines.append(f"- {message.name}：{json.dumps(payload, ensure_ascii=False)[:400]}")
    lines.append("")
    lines.append("可在「可观测性」页查看本次调用的完整追踪链路。")
    return "\n".join(lines)


class RuleBasedSimulationModel(BaseChatModel):
    """确定性 ChatModel：输出 LangChain 标准 tool_calls，无需外部 API。

    参数:
        bound_tools: bind_tools() 注入的工具列表（仅用于演示，规划逻辑按工具名硬编码）。
        max_tokens_hint: 用于模拟 token 统计的上限提示。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    bound_tools: list[Any] = Field(default_factory=list)
    max_tokens_hint: int = 4096

    @property
    def _llm_type(self) -> str:
        return "rule-based-simulator"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "RuleBasedSimulationModel":
        """模拟 ChatOpenAI.bind_tools，返回携带工具信息的新实例。"""
        return self.model_copy(update={"bound_tools": list(tools)})

    @staticmethod
    def _last_human(messages: Sequence[BaseMessage]) -> str:
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                return str(message.content)
        return ""

    def _token_usage(self, messages: Sequence[BaseMessage], content: str) -> dict[str, int]:
        input_tokens = min(max(1, sum(len(str(m.content)) // 4 + 1 for m in messages)), self.max_tokens_hint)
        output_tokens = min(max(1, len(content) // 4 + 1), self.max_tokens_hint)
        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }

    def _generate(
        self,
        messages: Sequence[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = self._last_human(messages)
        plan = _plan_for(text)
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        tool_calls: list[dict[str, Any]] = []

        if plan:
            call_args_by_id: dict[str, dict[str, Any]] = {}
            for message in messages:
                if isinstance(message, AIMessage):
                    for call in getattr(message, "tool_calls", None) or []:
                        call_args_by_id[call.get("id", "")] = call.get("args", {})
            remaining = [
                (m.name, call_args_by_id.get(getattr(m, "tool_call_id", ""), {}))
                for m in tool_messages
            ]
            step_index = 0
            for step in plan.steps:
                matched = True
                for expected in step.args_list:
                    index = next(
                        (
                            i
                            for i, (name, args) in enumerate(remaining)
                            if name == step.tool_name
                            and all(args.get(key) == value for key, value in expected.items())
                        ),
                        None,
                    )
                    if index is None:
                        matched = False
                        break
                    remaining.pop(index)
                if not matched:
                    break
                step_index += 1
            if step_index < len(plan.steps):
                step = plan.steps[step_index]
                tool_calls = [
                    {
                        "name": step.tool_name,
                        "args": args,
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "tool_call",
                    }
                    for args in step.args_list
                ]
                content = plan.thinking
            else:
                content = _summarize(plan, tool_messages, text)
        else:
            content = _summarize(None, tool_messages, text)

        message = AIMessage(content=content, tool_calls=tool_calls, usage_metadata=self._token_usage(messages, content))
        return ChatResult(generations=[ChatGeneration(message=message)])

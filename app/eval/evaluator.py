"""基于 AgentEvals 的 Agent 轨迹评测器。

评测信号：
1. trajectory：agentevals 的 strict match，比较每一步工具调用的名称与参数。
2. answer：最终回答是否包含用例要求的关键词。
3. latency：单次调用耗时是否在预算内。
总分 = 0.6 * trajectory + 0.3 * answer + 0.1 * latency；trajectory 与 answer 必须同时通过才算 pass。
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from agentevals.trajectory import create_trajectory_match_evaluator
from langchain_core.messages import AIMessage, HumanMessage

from app.observability import ObservabilityService

from .cases import EVAL_CASES, EvalCase

MatchMode = Literal["strict", "unordered", "subset", "superset"]
ArgsMatchMode = Literal["exact", "ignore", "subset", "superset"]


def trajectory_to_messages(groups: list[list[dict[str, Any]]], prefix: str = "call") -> list[dict[str, Any]]:
    """把工具调用分组转换成 agentevals 可消费的 assistant 消息列表。

    参数:
        groups: 每个内层列表是一次 AI 消息里并行发出的 tool_calls。
        prefix: tool_call id 前缀，仅用于对齐，不参与匹配。
    """
    messages = []
    for index, group in enumerate(groups):
        if not group:
            continue
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "name": call["name"],
                        "args": call.get("args", {}),
                        "id": f"{prefix}_{index}_{number}",
                        "type": "tool_call",
                    }
                    for number, call in enumerate(group)
                ],
            }
        )
    return messages


def extract_trajectory(messages: list[Any]) -> list[list[dict[str, Any]]]:
    """从 Agent 的消息列表中提取实际工具调用分组。"""
    groups: list[list[dict[str, Any]]] = []
    for message in messages:
        calls = getattr(message, "tool_calls", None)
        if isinstance(message, AIMessage) and calls:
            groups.append(
                [
                    {"name": call.get("name"), "args": call.get("args", {})}
                    for call in calls
                ]
            )
    return groups


class AgentEvaluator:
    """运行 Agent 验证并返回结构化报告。

    参数:
        agent: `build_agent()` 构造的已编译 Agent。
        observability: ObservabilityService，评测调用同样会被追踪，可在可观测性页查看。
        cases: EvalCase 列表，默认使用 `EVAL_CASES`。
        match_mode: agentevals 轨迹匹配模式，默认 strict（顺序与分组完全一致）。
        args_match_mode: 工具参数匹配模式，默认 superset（允许实际调用携带额外参数）。
        latency_budget_ms: 单次调用延迟预算，默认 5000ms。
    """

    def __init__(
        self,
        *,
        agent: Any,
        observability: ObservabilityService,
        cases: list[EvalCase] | None = None,
        match_mode: MatchMode = "strict",
        args_match_mode: ArgsMatchMode = "superset",
        latency_budget_ms: float = 5000.0,
    ) -> None:
        self.agent = agent
        self.observability = observability
        self.cases = cases if cases is not None else EVAL_CASES
        self.match_mode = match_mode
        self.args_match_mode = args_match_mode
        self.latency_budget_ms = latency_budget_ms
        self._evaluator = create_trajectory_match_evaluator(
            trajectory_match_mode=match_mode,
            tool_args_match_mode=args_match_mode,
        )

    @staticmethod
    def _final_answer(messages: list[Any]) -> str:
        for message in reversed(messages):
            if isinstance(message, AIMessage) and message.content and not getattr(message, "tool_calls", None):
                return str(message.content)
        for message in reversed(messages):
            if isinstance(message, AIMessage):
                return str(message.content)
        return ""

    def run_case(self, case: EvalCase) -> dict[str, Any]:
        """运行单条用例，写入本地评测记录并返回结果。"""
        started = time.time() * 1000
        trace_id = self.observability.new_trace(f"[eval] {case.prompt}")
        callback = self.observability.callback(trace_id, f"[eval] {case.prompt}")
        record: dict[str, Any] = {
            "id": uuid.uuid4().hex,
            "case_id": case.case_id,
            "prompt": case.prompt,
            "category": case.category,
            "description": case.description,
            "trace_id": trace_id,
            "created_at": time.time() * 1000,
        }
        try:
            result = self.agent.invoke(
                {"messages": [HumanMessage(content=case.prompt)]},
                config={"callbacks": [callback], "tags": ["agent-eval", case.case_id]},
            )
            messages = result["messages"]
            answer = self._final_answer(messages)
            actual_groups = extract_trajectory(messages)
            evaluation = self._evaluator(
                outputs=trajectory_to_messages(actual_groups),
                reference_outputs=trajectory_to_messages(case.expected_trajectory, prefix="ref"),
            )
            trajectory_pass = bool(evaluation.get("score"))
            lowered = answer.lower()
            found = [kw for kw in case.expected_keywords if kw.lower() in lowered]
            missing = [kw for kw in case.expected_keywords if kw.lower() not in lowered]
            answer_pass = not missing
            latency_ms = max(0.0, time.time() * 1000 - started)
            latency_pass = latency_ms <= self.latency_budget_ms
            score = round(
                0.6 * float(trajectory_pass) + 0.3 * float(answer_pass) + 0.1 * float(latency_pass), 3
            )
            record.update(
                {
                    "status": "pass" if trajectory_pass and answer_pass else "fail",
                    "score": score,
                    "trajectory_pass": trajectory_pass,
                    "trajectory_detail": {
                        "key": evaluation.get("key"),
                        "score": evaluation.get("score"),
                        "comment": evaluation.get("comment"),
                        "mode": self.match_mode,
                        "args_mode": self.args_match_mode,
                        "expected": case.expected_trajectory,
                        "actual": actual_groups,
                    },
                    "answer_pass": answer_pass,
                    "answer_detail": {"found": found, "missing": missing, "answer": answer},
                    "latency_ms": round(latency_ms, 1),
                    "latency_pass": latency_pass,
                    "error": None,
                }
            )
            self.observability.finalize_if_needed(trace_id, answer)
        except Exception as exc:
            record.update(
                {
                    "status": "error",
                    "score": 0.0,
                    "trajectory_pass": False,
                    "trajectory_detail": {"expected": case.expected_trajectory, "actual": []},
                    "answer_pass": False,
                    "answer_detail": {"found": [], "missing": list(case.expected_keywords), "answer": ""},
                    "latency_ms": round(max(0.0, time.time() * 1000 - started), 1),
                    "latency_pass": False,
                    "error": str(exc),
                }
            )
            self.observability.store.finalize_trace(
                trace_id,
                output={"error": str(exc)},
                status="error",
                duration_ms=max(0.0, time.time() * 1000 - started),
            )
        self.observability.store.save_eval_result(record)
        return record

    def run_all(self) -> dict[str, Any]:
        """运行全部用例，返回本轮结果与汇总。"""
        results = [self.run_case(case) for case in self.cases]
        return {
            "results": results,
            "summary": {
                "total": len(results),
                "passed": sum(1 for r in results if r["status"] == "pass"),
                "pass_rate": round(sum(1 for r in results if r["status"] == "pass") / len(results), 3) if results else 0.0,
                "avg_score": round(sum(r["score"] for r in results) / len(results), 3) if results else 0.0,
                "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / len(results), 1) if results else 0.0,
                "trajectory_passed": sum(1 for r in results if r["trajectory_pass"]),
                "answer_passed": sum(1 for r in results if r["answer_pass"]),
            },
        }

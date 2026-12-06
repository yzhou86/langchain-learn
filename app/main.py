"""FastAPI Web 应用：演示页面 + Agent 调用 API + 追踪查询 API。"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from app.agent import build_agent
from app.config import PROJECT_ROOT, Settings
from app.eval import EVAL_CASES, AgentEvaluator
from app.observability import ObservabilityService
from app.tools import ALL_TOOLS, EXPERIMENTS

settings = Settings.from_env()
agent = build_agent(settings)
observability = ObservabilityService(settings)
evaluator = AgentEvaluator(agent=agent, observability=observability, cases=EVAL_CASES)

STATIC_DIR = PROJECT_ROOT / "app" / "static"
INDEX_FILE = STATIC_DIR / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    observability.shutdown()


app = FastAPI(
    title="仿真实验 Agent Demo",
    version="0.1.0",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class InvokeRequest(BaseModel):
    """POST /api/agent/invoke 请求体。

    参数:
        message: 用户自然语言问题。
    """

    message: str = Field(min_length=1, max_length=4000)


class ScoreRequest(BaseModel):
    """POST /api/traces/{trace_id}/score 请求体。

    参数:
        value: 反馈分数（1~5）。
        comment: 可选备注。
    """

    value: float = Field(ge=1, le=5)
    comment: str | None = None


def _page() -> FileResponse:
    return FileResponse(INDEX_FILE, media_type="text/html; charset=utf-8")


@app.get("/", include_in_schema=False)
def demo_page():
    return _page()


@app.get("/observability", include_in_schema=False)
def observability_page():
    return _page()


@app.get("/tools", include_in_schema=False)
def tools_page():
    return _page()


@app.get("/docs", include_in_schema=False)
def docs_page():
    return _page()


@app.get("/evals", include_in_schema=False)
def evals_page():
    return _page()


@app.get("/api/docs", include_in_schema=False)
def api_docs():
    return get_swagger_ui_html(openapi_url=app.openapi_url, title="SimLab Agent API Docs")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model": settings.model_name, "langfuse_enabled": observability.enabled}


@app.get("/api/config")
def config() -> dict[str, Any]:
    return {
        "model": settings.model_name,
        "provider": "openai" if settings.use_openai else "rule-based",
        "langfuse_enabled": observability.enabled,
        "langfuse_host": settings.langfuse_host,
        "tools": [
            {"name": tool.name, "description": tool.description} for tool in ALL_TOOLS
        ],
        "experiments": EXPERIMENTS,
    }


def _parse_content(content: Any) -> Any:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except ValueError:
            return content
    return content


def _steps_from_messages(messages: list[Any]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for message in messages[1:]:
        if isinstance(message, AIMessage):
            steps.append(
                {
                    "role": "assistant",
                    "content": message.content,
                    "tool_calls": [
                        {"name": call.get("name"), "args": call.get("args", {})}
                        for call in (getattr(message, "tool_calls", None) or [])
                    ],
                }
            )
        elif isinstance(message, ToolMessage):
            steps.append(
                {
                    "role": "tool",
                    "name": message.name,
                    "content": _parse_content(message.content),
                }
            )
    return steps


@app.post("/api/agent/invoke")
def invoke(request: InvokeRequest) -> dict[str, Any]:
    """运行 Agent，返回回答、逐步工具调用和对应的追踪摘要。"""
    trace_id = observability.new_trace(request.message)
    callback = observability.callback(trace_id, request.message)
    started = time.time() * 1000
    try:
        result = agent.invoke(
            {"messages": [HumanMessage(content=request.message)]},
            config={"callbacks": [callback], "tags": ["web-demo"]},
        )
        messages = result["messages"]
        final = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        answer = str(final.content) if final else "（无回答）"
        observability.finalize_if_needed(trace_id, answer)
    except Exception as exc:
        observability.store.finalize_trace(
            trace_id,
            output={"error": str(exc)},
            status="error",
            duration_ms=max(0.0, time.time() * 1000 - started),
        )
        raise HTTPException(status_code=500, detail=f"Agent 执行失败: {exc}") from exc
    finally:
        observability.flush()

    trace = observability.store.get_trace(trace_id)
    return {
        "trace_id": trace_id,
        "answer": answer,
        "steps": _steps_from_messages(messages),
        "trace": {
            "status": trace["status"],
            "duration_ms": trace["duration_ms"],
            "llm_calls": trace["llm_calls"],
            "tool_calls": trace["tool_calls"],
            "tokens_in": trace["tokens_in"],
            "tokens_out": trace["tokens_out"],
        },
        "langfuse_url": trace.get("langfuse_url"),
    }


@app.get("/api/traces")
def list_traces(limit: int = 50, trace_id: str | None = None) -> dict[str, Any]:
    return {"traces": observability.store.list_traces(limit=min(limit, 200), trace_id=trace_id)}


@app.get("/api/traces/{trace_id}")
def get_trace(trace_id: str) -> dict[str, Any]:
    trace = observability.store.get_trace(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail="trace 不存在")
    trace["langfuse_url"] = observability.trace_url(trace_id)
    return trace


@app.post("/api/traces/{trace_id}/score")
def score_trace(trace_id: str, request: ScoreRequest) -> dict[str, Any]:
    if not observability.store.get_trace(trace_id):
        raise HTTPException(status_code=404, detail="trace 不存在")
    observability.score(trace_id, request.value, request.comment)
    observability.flush()
    return {"trace_id": trace_id, "score": request.value}


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    data = observability.store.metrics()
    data["langfuse_enabled"] = observability.enabled
    data["langfuse_host"] = settings.langfuse_host
    return data


@app.get("/api/evals/cases")
def eval_cases() -> dict[str, Any]:
    """列出内置评测用例及其预期工具轨迹。"""
    return {
        "cases": [
            {
                "case_id": case.case_id,
                "prompt": case.prompt,
                "category": case.category,
                "description": case.description,
                "expected_trajectory": case.expected_trajectory,
                "expected_keywords": list(case.expected_keywords),
            }
            for case in EVAL_CASES
        ],
        "config": {
            "match_mode": evaluator.match_mode,
            "args_match_mode": evaluator.args_match_mode,
            "latency_budget_ms": evaluator.latency_budget_ms,
            "library": "agentevals",
        },
    }


@app.get("/api/evals")
def list_evals() -> dict[str, Any]:
    """返回每个用例最新的评测结果和汇总。"""
    return {
        "summary": observability.store.eval_summary(),
        "results": observability.store.list_eval_results(),
    }


@app.post("/api/evals/run")
def run_evals(case_id: str | None = None) -> dict[str, Any]:
    """运行全部或指定用例（query 参数 case_id）。"""
    selected = [case for case in EVAL_CASES if not case_id or case.case_id == case_id]
    if not selected:
        raise HTTPException(status_code=404, detail=f"未知用例 {case_id}")
    runner = evaluator if not case_id else AgentEvaluator(
        agent=agent,
        observability=observability,
        cases=selected,
        match_mode=evaluator.match_mode,
        args_match_mode=evaluator.args_match_mode,
        latency_budget_ms=evaluator.latency_budget_ms,
    )
    try:
        return runner.run_all()
    finally:
        observability.flush()

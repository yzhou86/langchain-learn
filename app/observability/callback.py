"""LangChain CallbackHandler：把 Agent 的链路同时写入 Langfuse 和本地 SQLite。"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage

from .store import TraceStore

logger = logging.getLogger(__name__)


def _jsonable(value: Any, depth: int = 0) -> Any:
    """把 LangChain 对象安全地转换为可序列化结构。"""
    if depth > 8:
        return "...(truncated)"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:8000]
    if isinstance(value, BaseMessage):
        result: dict[str, Any] = {
            "type": value.type,
            "content": _jsonable(value.content, depth + 1),
        }
        if getattr(value, "name", None):
            result["name"] = value.name
        if getattr(value, "tool_calls", None):
            result["tool_calls"] = _jsonable(value.tool_calls, depth + 1)
        if getattr(value, "tool_call_id", None):
            result["tool_call_id"] = value.tool_call_id
        return result
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item, depth + 1) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item, depth + 1) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        try:
            return _jsonable(value.model_dump(), depth + 1)
        except Exception:
            pass
    return str(value)[:8000]


@dataclass
class _SpanState:
    obs_id: str
    obs_type: str
    name: str
    started_at: float
    remote: Any = None


class LangfuseTraceCallback(BaseCallbackHandler):
    """单次 Agent 调用的追踪回调，需每次 invoke 新建一个实例。

    参数:
        trace_id: 32 位十六进制 trace ID，本地镜像与 Langfuse 远端共用。
        store: TraceStore 实例，负责本地持久化。
        client: Langfuse 客户端；None 表示只写本地镜像。
        input_value: 用户输入，写入根 span 与 trace。
        model_name: 写入 generation / trace 的模型名。
        langfuse_url: 远端 trace 链接，写入本地记录便于页面跳转。
    """

    def __init__(
        self,
        *,
        trace_id: str,
        store: TraceStore,
        client: Any,
        input_value: Any,
        model_name: str,
        langfuse_url: str | None = None,
    ) -> None:
        self.trace_id = trace_id
        self.store = store
        self.client = client
        self.input_value = input_value
        self.model_name = model_name
        self.langfuse_url = langfuse_url
        self._spans: dict[str, _SpanState] = {}
        self._obs_ids: dict[str, str] = {}
        self._llm_started: set[str] = set()
        self._root_run_id: str | None = None
        self._started_at = time.time() * 1000

    def _remote_start(
        self, *, obs_id: str, parent_run_id: str | None, obs_type: str, name: str, input_value: Any, metadata: Any
    ) -> Any:
        if self.client is None:
            return None
        trace_context: dict[str, str] = {"trace_id": self.trace_id}
        if parent_run_id and parent_run_id in self._obs_ids:
            # Langfuse 5.x 的 TraceContext 键名是 parent_span_id（16 位十六进制）。
            trace_context["parent_span_id"] = self._obs_ids[parent_run_id]
        try:
            return self.client.start_observation(
                name=name,
                as_type=obs_type,
                trace_context=trace_context,
                input=_jsonable(input_value),
                metadata=_jsonable(metadata),
            )
        except Exception:
            logger.warning("Langfuse start_observation failed for %s", name, exc_info=True)
            return None

    def _start(
        self,
        run_id: str,
        *,
        obs_type: str,
        name: str,
        parent_run_id: str | None,
        input_value: Any = None,
        metadata: Any = None,
        model: str | None = None,
    ) -> None:
        if run_id in self._spans:
            return
        obs_id = uuid.uuid4().hex[:16]
        if parent_run_id is None and self._root_run_id is None:
            self._root_run_id = run_id
        self.store.add_observation(
            obs_id=obs_id,
            trace_id=self.trace_id,
            parent_obs_id=self._obs_ids.get(parent_run_id) if parent_run_id else None,
            run_id=run_id,
            obs_type=obs_type,
            name=name,
            input_value=_jsonable(input_value),
            metadata=_jsonable(metadata),
            model=model,
            started_at=time.time() * 1000,
        )
        self._obs_ids[run_id] = obs_id
        self._spans[run_id] = _SpanState(
            obs_id=obs_id,
            obs_type=obs_type,
            name=name,
            started_at=time.time() * 1000,
            remote=self._remote_start(
                obs_id=obs_id,
                parent_run_id=parent_run_id,
                obs_type=obs_type,
                name=name,
                input_value=input_value,
                metadata=metadata or {"session_id": "demo-web"},
            ),
        )

    def _finish(
        self,
        run_id: str,
        *,
        output: Any = None,
        level: str = "DEFAULT",
        status_message: str | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        is_error: bool = False,
    ) -> None:
        state = self._spans.get(run_id)
        if not state:
            return
        duration = max(0.0, time.time() * 1000 - state.started_at)
        self.store.update_observation(
            state.obs_id,
            output=_jsonable(output),
            level=level,
            status_message=status_message,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            duration_ms=duration,
        )
        if state.remote is not None:
            try:
                update_kwargs: dict[str, Any] = {
                    "output": _jsonable(output),
                    "level": level,
                    "status_message": status_message,
                }
                if state.obs_type == "generation":
                    update_kwargs["usage_details"] = {
                        "input": tokens_in,
                        "output": tokens_out,
                        "total": tokens_in + tokens_out,
                    }
                state.remote.update(**update_kwargs)
                state.remote.end()
            except Exception:
                logger.warning("Langfuse update/end failed for %s", state.name, exc_info=True)
        if self._root_run_id == run_id:
            self.store.finalize_trace(
                self.trace_id,
                output=output,
                status="error" if is_error else "success",
                duration_ms=max(0.0, time.time() * 1000 - self._started_at),
                langfuse_url=self.langfuse_url,
            )

    @staticmethod
    def _name(serialized: dict[str, Any] | None, kwargs: dict[str, Any], default: str) -> str:
        return (
            kwargs.get("name")
            or (serialized or {}).get("name")
            or (serialized or {}).get("id", [None])[0]
            or default
        )

    def on_chain_start(
        self, serialized: dict[str, Any] | None, inputs: dict[str, Any], *, run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None, tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None, name: str | None = None, **kwargs: Any
    ) -> None:
        resolved = name or self._name(serialized, {"name": name}, "chain")
        self._start(
            str(run_id),
            obs_type="agent" if parent_run_id is None else "chain",
            name=str(resolved),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            input_value=inputs,
            metadata=metadata,
        )

    def on_chain_end(self, outputs: dict[str, Any], *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._finish(str(run_id), output=outputs)

    def on_chain_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._finish(str(run_id), level="ERROR", status_message=str(error)[:1000], is_error=True)

    def _start_llm(
        self, serialized: dict[str, Any] | None, run_id: uuid.UUID, parent_run_id: uuid.UUID | None,
        input_value: Any, metadata: dict[str, Any] | None = None
    ) -> None:
        key = str(run_id)
        if key in self._llm_started:
            return
        self._llm_started.add(key)
        self._start(
            key,
            obs_type="generation",
            name=self._name(serialized, {}, "chat_model"),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            input_value=input_value,
            metadata=metadata,
            model=self.model_name,
        )

    def on_chat_model_start(
        self, serialized: dict[str, Any] | None, messages: list[list[BaseMessage]], *, run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None, tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        self._start_llm(serialized, run_id, parent_run_id, messages, metadata)

    def on_llm_start(
        self, serialized: dict[str, Any] | None, prompts: list[str], *, run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None, tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        self._start_llm(serialized, run_id, parent_run_id, prompts, metadata)

    @staticmethod
    def _usage(response: Any) -> tuple[int, int]:
        llm_output = getattr(response, "llm_output", None) or {}
        usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
        input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        output_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 0
        for generations in getattr(response, "generations", []) or []:
            for generation in generations:
                message = getattr(generation, "message", None)
                meta = getattr(message, "usage_metadata", None) or {}
                input_tokens = input_tokens or meta.get("input_tokens") or 0
                output_tokens = output_tokens or meta.get("output_tokens") or 0
        return int(input_tokens or 0), int(output_tokens or 0)

    def on_llm_end(self, response: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        inputs, outputs = self._usage(response)
        messages = [
            _jsonable(getattr(generation, "message", generation))
            for generations in getattr(response, "generations", []) or []
            for generation in generations
        ]
        self._finish(str(run_id), output=messages, tokens_in=inputs, tokens_out=outputs)

    def on_llm_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._finish(str(run_id), level="ERROR", status_message=str(error)[:1000], is_error=True)

    def on_tool_start(
        self, serialized: dict[str, Any] | None, input_str: str, *, run_id: uuid.UUID,
        parent_run_id: uuid.UUID | None = None, tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None, inputs: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        self._start(
            str(run_id),
            obs_type="tool",
            name=self._name(serialized, {}, "tool"),
            parent_run_id=str(parent_run_id) if parent_run_id else None,
            input_value=inputs or input_str,
            metadata=metadata,
        )

    def on_tool_end(self, output: Any, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._finish(str(run_id), output=output)

    def on_tool_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._finish(str(run_id), level="ERROR", status_message=str(error)[:1000], is_error=True)

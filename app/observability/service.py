"""可观测性服务：统一封装 Langfuse SDK 与本地追踪镜像。"""

from __future__ import annotations

import uuid
from typing import Any

from langfuse import Langfuse

from app.config import Settings

from .callback import LangfuseTraceCallback
from .store import TraceStore


class ObservabilityService:
    """追踪采集与查询入口。

    参数:
        settings: 全局配置。langfuse_enabled=True 时创建真实 Langfuse 客户端，
            否则 client=None，所有 span 只写本地 SQLite（页面仍可查看完整链路）。
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = TraceStore(settings.db_path)
        self.client: Langfuse | None = None
        if settings.langfuse_enabled:
            self.client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
                tracing_enabled=True,
                environment="demo",
            )

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def trace_url(self, trace_id: str) -> str | None:
        """生成 Langfuse 前端链接（未配置密钥时返回 None）。"""
        if not self.client:
            return None
        try:
            return self.client.get_trace_url(trace_id=trace_id)
        except Exception:
            return f"{self.settings.langfuse_host.rstrip('/')}/trace/{trace_id}"

    def new_trace(self, input_value: Any) -> str:
        """创建一次调用对应的 trace，返回 ID。"""
        trace_id = uuid.uuid4().hex
        self.store.create_trace(trace_id, input_value, self.settings.model_name)
        return trace_id

    def callback(self, trace_id: str, input_value: Any) -> LangfuseTraceCallback:
        """为单次 invoke 构造回调处理器。"""
        return LangfuseTraceCallback(
            trace_id=trace_id,
            store=self.store,
            client=self.client,
            input_value=input_value,
            model_name=self.settings.model_name,
            langfuse_url=self.trace_url(trace_id),
        )

    def finalize_if_needed(self, trace_id: str, output: Any) -> None:
        """兜底：若根 chain 未正常结束，补写 trace 终态。"""
        trace = self.store.get_trace(trace_id)
        if trace and trace["status"] == "running":
            self.store.finalize_trace(trace_id, output=output, status="success", duration_ms=0.0, langfuse_url=self.trace_url(trace_id))

    def score(self, trace_id: str, value: float, comment: str | None = None) -> None:
        """记录用户反馈分数，同时写入 Langfuse score。"""
        self.store.add_score(trace_id, "user_feedback", value, comment)
        if self.client:
            try:
                self.client.create_score(
                    name="user_feedback",
                    value=value,
                    trace_id=trace_id,
                    data_type="NUMERIC",
                    comment=comment,
                )
            except Exception:
                pass

    def flush(self) -> None:
        if self.client:
            try:
                self.client.flush()
            except Exception:
                pass

    def shutdown(self) -> None:
        if self.client:
            try:
                self.client.shutdown()
            except Exception:
                pass

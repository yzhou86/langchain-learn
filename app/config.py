"""应用配置：全部可通过环境变量覆盖，默认值保证零密钥也能运行。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """运行时配置。

    参数:
        model_provider: ``auto``/``rule``/``openai``。auto 表示有 OPENAI_API_KEY
            时用 OpenAI，否则用内置的确定性规则模型（无需联网）。
        openai_model: OpenAI chat 模型名，仅 model_provider=openai 时生效。
        openai_api_key: OpenAI API Key；为空时不调用外部模型。
        openai_base_url: 可选，兼容 OpenAI 协议的网关地址。
        langfuse_public_key / langfuse_secret_key: Langfuse 项目密钥；两者都
            配置时才会真正向 Langfuse 服务端上报，否则只写本地 SQLite 镜像。
        langfuse_host: Langfuse 服务地址（云版为 https://cloud.langfuse.com）。
        db_path: 本地追踪镜像的 SQLite 文件路径。
        host / port: Web 服务监听地址。
    """

    model_provider: str = "auto"
    openai_model: str = "gpt-4o-mini"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    db_path: Path = PROJECT_ROOT / "data" / "traces.db"
    host: str = "0.0.0.0"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        """从环境变量（含 .env）构造配置。"""
        return cls(
            model_provider=os.getenv("MODEL_PROVIDER", "auto").strip().lower(),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
            langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY") or None,
            langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY") or None,
            langfuse_host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
            db_path=Path(os.getenv("TRACE_DB_PATH", str(PROJECT_ROOT / "data" / "traces.db"))),
            host=os.getenv("HOST", "0.0.0.0"),
            port=int(os.getenv("PORT", "8000")),
        )

    @property
    def use_openai(self) -> bool:
        """是否使用真实 OpenAI 兼容模型。"""
        if self.model_provider == "openai":
            return bool(self.openai_api_key)
        if self.model_provider == "rule":
            return False
        return bool(self.openai_api_key)

    @property
    def model_name(self) -> str:
        """展示在追踪记录里的模型名称。"""
        return self.openai_model if self.use_openai else "rule-based-simulator"

    @property
    def langfuse_enabled(self) -> bool:
        """是否具备向远端 Langfuse 上报的完整凭据。"""
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

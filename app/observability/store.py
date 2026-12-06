"""本地 SQLite 追踪镜像：与上报给 Langfuse 的 span 一一对应，便于无密钥时查看。"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT 'simulation-lab-agent',
    input TEXT,
    output TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    model TEXT,
    created_at REAL NOT NULL,
    duration_ms REAL NOT NULL DEFAULT 0,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    error_count INTEGER NOT NULL DEFAULT 0,
    feedback_score REAL,
    langfuse_url TEXT
);
CREATE TABLE IF NOT EXISTS observations (
    obs_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    parent_obs_id TEXT,
    run_id TEXT,
    type TEXT NOT NULL,
    name TEXT NOT NULL,
    input TEXT,
    output TEXT,
    metadata TEXT,
    model TEXT,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    level TEXT NOT NULL DEFAULT 'DEFAULT',
    status_message TEXT,
    started_at REAL NOT NULL,
    duration_ms REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    name TEXT NOT NULL,
    value REAL NOT NULL,
    comment TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_results (
    id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    category TEXT,
    description TEXT,
    status TEXT NOT NULL,
    score REAL NOT NULL DEFAULT 0,
    trajectory_pass INTEGER NOT NULL DEFAULT 0,
    trajectory_detail TEXT,
    answer_pass INTEGER NOT NULL DEFAULT 0,
    answer_detail TEXT,
    latency_ms REAL NOT NULL DEFAULT 0,
    latency_pass INTEGER NOT NULL DEFAULT 0,
    trace_id TEXT,
    error TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obs_trace ON observations(trace_id);
CREATE INDEX IF NOT EXISTS idx_scores_trace ON scores(trace_id);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_eval_created ON eval_results(created_at DESC);
"""


def _dump(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return json.dumps(value, ensure_ascii=False, default=str)[:40_000]
    except (TypeError, ValueError):
        return str(value)[:40_000]


def _load(value: str | None) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


class TraceStore:
    """追踪记录的持久化层。

    参数:
        db_path: SQLite 文件位置，父目录不存在时自动创建。
    """

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._session() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    @contextmanager
    def _session(self):
        """提交事务并确保连接关闭，避免长期运行的服务泄漏文件句柄。"""
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def create_trace(self, trace_id: str, input_value: Any, model: str, name: str = "simulation-lab-agent") -> None:
        with self._session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO traces (trace_id, name, input, status, model, created_at) VALUES (?,?,?,?,?,?)",
                (trace_id, name, _dump(input_value), "running", model, time.time() * 1000),
            )

    def add_observation(
        self,
        *,
        obs_id: str,
        trace_id: str,
        parent_obs_id: str | None,
        run_id: str,
        obs_type: str,
        name: str,
        input_value: Any = None,
        metadata: Any = None,
        model: str | None = None,
        started_at: float,
    ) -> None:
        with self._session() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO observations
                   (obs_id, trace_id, parent_obs_id, run_id, type, name, input, metadata, model, started_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    obs_id,
                    trace_id,
                    parent_obs_id,
                    run_id,
                    obs_type,
                    name,
                    _dump(input_value),
                    _dump(metadata),
                    model,
                    started_at,
                ),
            )

    def update_observation(
        self,
        obs_id: str,
        *,
        output: Any = None,
        level: str | None = None,
        status_message: str | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        duration_ms: float = 0.0,
    ) -> None:
        with self._session() as conn:
            conn.execute(
                """UPDATE observations SET output=?, level=?, status_message=?, tokens_in=?,
                   tokens_out=?, duration_ms=? WHERE obs_id=?""",
                (
                    _dump(output),
                    level or "DEFAULT",
                    status_message,
                    tokens_in,
                    tokens_out,
                    duration_ms,
                    obs_id,
                ),
            )

    def finalize_trace(
        self, trace_id: str, *, output: Any, status: str, duration_ms: float, langfuse_url: str | None = None
    ) -> None:
        with self._session() as conn:
            row = conn.execute(
                """SELECT
                     SUM(CASE WHEN type='generation' THEN 1 ELSE 0 END) AS llm_calls,
                     SUM(CASE WHEN type='tool' THEN 1 ELSE 0 END) AS tool_calls,
                     SUM(tokens_in) AS tokens_in,
                     SUM(tokens_out) AS tokens_out,
                     SUM(CASE WHEN level='ERROR' THEN 1 ELSE 0 END) AS errors
                   FROM observations WHERE trace_id=?""",
                (trace_id,),
            ).fetchone()
            conn.execute(
                """UPDATE traces SET output=?, status=?, duration_ms=?, llm_calls=?, tool_calls=?,
                   tokens_in=?, tokens_out=?, error_count=?, langfuse_url=? WHERE trace_id=?""",
                (
                    _dump(output),
                    status,
                    duration_ms,
                    row["llm_calls"] or 0,
                    row["tool_calls"] or 0,
                    row["tokens_in"] or 0,
                    row["tokens_out"] or 0,
                    row["errors"] or 0,
                    langfuse_url,
                    trace_id,
                ),
            )

    def add_score(self, trace_id: str, name: str, value: float, comment: str | None = None) -> None:
        with self._session() as conn:
            conn.execute(
                "INSERT INTO scores (trace_id, name, value, comment, created_at) VALUES (?,?,?,?,?)",
                (trace_id, name, value, comment, time.time() * 1000),
            )
            if name == "user_feedback":
                conn.execute("UPDATE traces SET feedback_score=? WHERE trace_id=?", (value, trace_id))

    def list_traces(self, limit: int = 50, trace_id: str | None = None) -> list[dict[str, Any]]:
        with self._session() as conn:
            if trace_id:
                rows = conn.execute(
                    "SELECT * FROM traces WHERE trace_id LIKE ? ORDER BY created_at DESC LIMIT ?",
                    (f"%{trace_id}%", limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM traces ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["input"] = _load(item["input"])
                item["output"] = _load(item["output"])
                result.append(item)
            return result

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM traces WHERE trace_id=?", (trace_id,)).fetchone()
            if not row:
                return None
            trace = dict(row)
            trace["input"] = _load(trace["input"])
            trace["output"] = _load(trace["output"])
            obs_rows = conn.execute(
                "SELECT * FROM observations WHERE trace_id=? ORDER BY started_at ASC, obs_id ASC", (trace_id,)
            ).fetchall()
            trace["observations"] = []
            for obs in obs_rows:
                item = dict(obs)
                item["input"] = _load(item["input"])
                item["output"] = _load(item["output"])
                item["metadata"] = _load(item["metadata"])
                trace["observations"].append(item)
            score_rows = conn.execute(
                "SELECT name, value, comment, created_at FROM scores WHERE trace_id=? ORDER BY id DESC", (trace_id,)
            ).fetchall()
            trace["scores"] = [dict(score) for score in score_rows]
            return trace

    def metrics(self) -> dict[str, Any]:
        with self._session() as conn:
            traces = [dict(row) for row in conn.execute("SELECT * FROM traces").fetchall()]
            tools = [
                dict(row)
                for row in conn.execute(
                    "SELECT name, COUNT(*) AS count, AVG(duration_ms) AS avg_ms, "
                    "SUM(CASE WHEN level='ERROR' THEN 1 ELSE 0 END) AS errors "
                    "FROM observations WHERE type='tool' GROUP BY name ORDER BY count DESC"
                ).fetchall()
            ]
            models = [
                dict(row)
                for row in conn.execute(
                    "SELECT model, COUNT(*) AS count, SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out "
                    "FROM observations WHERE type='generation' AND model IS NOT NULL GROUP BY model"
                ).fetchall()
            ]
        durations = sorted(t["duration_ms"] for t in traces if t["status"] != "running")
        total = len(traces)
        p95 = durations[min(len(durations) - 1, int(len(durations) * 0.95))] if durations else 0.0
        feedback = [t["feedback_score"] for t in traces if t["feedback_score"] is not None]
        return {
            "total_traces": total,
            "successful_traces": sum(1 for t in traces if t["status"] == "success"),
            "error_traces": sum(1 for t in traces if t["status"] == "error"),
            "llm_calls": sum(t["llm_calls"] for t in traces),
            "tool_calls": sum(t["tool_calls"] for t in traces),
            "tokens_in": sum(t["tokens_in"] for t in traces),
            "tokens_out": sum(t["tokens_out"] for t in traces),
            "avg_duration_ms": round(sum(durations) / len(durations), 1) if durations else 0.0,
            "p95_duration_ms": round(p95, 1),
            "avg_feedback": round(sum(feedback) / len(feedback), 2) if feedback else None,
            "tool_breakdown": tools,
            "model_breakdown": models,
        }

    def save_eval_result(self, record: dict[str, Any]) -> None:
        """写入或覆盖一条 Agent 评测结果。"""
        with self._session() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO eval_results
                   (id, case_id, prompt, category, description, status, score,
                    trajectory_pass, trajectory_detail, answer_pass, answer_detail,
                    latency_ms, latency_pass, trace_id, error, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    record["id"],
                    record["case_id"],
                    record["prompt"],
                    record.get("category"),
                    record.get("description"),
                    record["status"],
                    record.get("score", 0.0),
                    int(bool(record.get("trajectory_pass"))),
                    _dump(record.get("trajectory_detail")),
                    int(bool(record.get("answer_pass"))),
                    _dump(record.get("answer_detail")),
                    record.get("latency_ms", 0.0),
                    int(bool(record.get("latency_pass"))),
                    record.get("trace_id"),
                    record.get("error"),
                    record.get("created_at", time.time() * 1000),
                ),
            )

    def list_eval_results(self, limit: int = 100) -> list[dict[str, Any]]:
        """按时间倒序返回评测记录（默认只展示每个 case 的最新结果）。"""
        with self._session() as conn:
            rows = conn.execute(
                """SELECT * FROM (
                     SELECT *, ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY created_at DESC, id DESC) AS rn
                     FROM eval_results
                   ) WHERE rn = 1 ORDER BY case_id ASC LIMIT ?""",
                (limit,),
            ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item.pop("rn", None)
            item["trajectory_pass"] = bool(item["trajectory_pass"])
            item["answer_pass"] = bool(item["answer_pass"])
            item["latency_pass"] = bool(item["latency_pass"])
            item["trajectory_detail"] = _load(item["trajectory_detail"])
            item["answer_detail"] = _load(item["answer_detail"])
            results.append(item)
        return results

    def eval_summary(self) -> dict[str, Any]:
        """聚合当前每个 case 最新结果的通过率与得分。"""
        results = self.list_eval_results(limit=200)
        total = len(results)
        passed = sum(1 for item in results if item["status"] == "pass")
        return {
            "total": total,
            "passed": passed,
            "pass_rate": round(passed / total, 3) if total else 0.0,
            "avg_score": round(sum(item["score"] for item in results) / total, 3) if total else 0.0,
            "avg_latency_ms": round(sum(item["latency_ms"] for item in results) / total, 1) if total else 0.0,
            "trajectory_passed": sum(1 for item in results if item["trajectory_pass"]),
            "answer_passed": sum(1 for item in results if item["answer_pass"]),
            "last_run_at": max((item["created_at"] for item in results), default=None),
        }

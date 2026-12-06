"""构建 LangChain Agent（create_agent = LangGraph 的 ReAct 风格工具调用循环）。"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from app.config import Settings
from app.tools import ALL_TOOLS

from .rule_model import RuleBasedSimulationModel

SYSTEM_PROMPT = """你是「仿真实验助手」，负责帮助用户使用工具完成仿真实验分析。

可用工具：
- list_experiments：列出可用实验
- get_experiment_config：查看实验参数配置
- run_simulation：运行仿真（返回成功率、时延、吞吐、能耗）
- compare_experiments：按指标横向对比多个实验
- explain_metric：解释指标含义
- run_workflow_analysis：调用工具内部的 LangGraph 工作流做风险/效率分析，节点会被追踪

行为要求：
1. 需要事实时必须先调用工具，不要凭空编造实验数据。
2. 可以一次调用多个工具，也可以分多步（例如先运行再比较）。
3. 最终回答用中文，先简述推理过程，再给出工具返回的关键结论。
4. 用户问题与仿真无关时，礼貌说明能力边界。
"""


def build_model(settings: Settings) -> BaseChatModel:
    """按配置构造聊天模型。"""
    if settings.use_openai:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            temperature=0,
        )
    return RuleBasedSimulationModel()


def build_agent(settings: Settings):
    """构造并返回已编译的 Agent（可多次 invoke，无会话状态）。

    核心参数:
        model: BaseChatModel，必须支持 bind_tools。
        tools: BaseTool 序列，这里传入 5 个仿真工具 + 1 个工作流工具。
        system_prompt: 统一的行为约束，会作为 SystemMessage 注入。
        name: Agent 名称，出现在 LangGraph 追踪元数据中。
    """
    return create_agent(
        model=build_model(settings),
        tools=ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        name="simulation-lab-agent",
    )

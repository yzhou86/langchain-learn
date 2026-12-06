# SimLab Agent：LangChain 工具调用 + Langfuse 可观测性 Demo

一个可直接启动的 Web 应用：用自然语言驱动「仿真实验 Agent」完成工具调用，在页面里查看 Langfuse 风格的完整追踪（Agent 推理、LLM 生成、工具 I/O、Token、耗时、用户反馈分数），并用 AgentEvals 对工具调用轨迹做自动化验证。其中 `run_workflow_analysis` 工具内部运行一个 LangGraph 状态机，节点同样可以被追踪。

**默认零密钥可运行**：内置 `RuleBasedSimulationModel` 是一个真正的 `BaseChatModel`，会输出标准 `tool_calls`，因此不需要 OpenAI Key 也能演示完整的 `Agent → Tool → Agent` 循环。配置了 `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` 后，同一份 span 会同步上报到 Langfuse 远端项目，页面上会出现直达链接。

测试环境：Python 3.14、LangChain 1.5.2、LangGraph 1.2.25、Langfuse 5.3.0、AgentEvals 0.0.9、FastAPI 0.165.1。

## 1. 快速启动

```bash
cd langchain-learn
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # 可不改任何配置
uvicorn app.main:app --reload
```

打开 <http://localhost:8000>。架构说明页在 <http://localhost:8000/docs>，Swagger API 文档在 <http://localhost:8000/api/docs>。

接入真实模型 / 远端 Langfuse 时，编辑 `.env`：

```dotenv
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

自托管 Langfuse 可用官方 docker-compose 启动，然后把 `LANGFUSE_HOST` 改成例如 `http://localhost:3000`；项目密钥在 Langfuse 的 Settings → API Keys 中获取。没有密钥也不会报错，追踪会自动落到本地 SQLite 镜像。

## 2. 页面与演示问题

| 路由 | 页面 | 作用 |
| --- | --- | --- |
| `/` | 实验台 Demo | 输入问题，逐条展示 Agent 推理、tool call、tool result；包含「工具内部 LangGraph 工作流」一键试跑入口 |
| `/observability` | 可观测性 | 指标卡片、工具调用分布、Trace 列表、完整调用链时间线（含工具内部工作流节点）、反馈打分、Langfuse 跳转 |
| `/evals` | Agent 验证 | 一键运行 AgentEvals 用例，查看通过率、轨迹对比、关键词与延迟结果 |
| `/tools` | 工具与数据 | 6 个工具的定义/参数、3 个实验的写死数据、工作流节点图与一键试跑示例 |
| `/docs` | 架构说明 | 分层架构、工作流调用时序、Span 映射、状态机、评测链路与核心类说明 |

示例输入与预期工具链：

| 输入 | 工具链 |
| --- | --- |
| `列出所有可运行的仿真实验` | `list_experiments` |
| `查看 exp-001 的实验配置参数` | `get_experiment_config(exp-001)` |
| `运行 exp-002 仿真，对比基线效果` | `run_simulation(exp-002)` |
| `先运行港口和无人机实验，再按吞吐量对比` | `run_simulation(exp-001)` ×2 → `compare_experiments(metric=throughput_per_h)` |
| `解释一下 P95 尾延迟指标的含义` | `explain_metric(p95_latency_ms)` |
| `用 LangGraph 工作流分析 exp-003 的风险`（Demo 页一键试跑） | `run_workflow_analysis(exp-003, focus=risk)` → 内部 StateGraph |

每一步都会在 `/observability` 中体现为层级 span，例如：

```text
simulation-lab-agent             (agent)
├─ chain.model                   (chain)
│  └─ RuleBasedSimulationModel   (generation，含 usage_details)
├─ chain.tools                   (chain)
│  └─ run_workflow_analysis      (tool，含 input/output)
│     └─ simulation-analysis-workflow (chain)
│        ├─ validate_input       (chain，条件分支)
│        ├─ collect_metrics      (chain)
│        ├─ evaluate_risk        (chain)
│        └─ build_report         (chain)
├─ chain.model                   (chain)
│  └─ ...                        (generation)
└─ ...
```

工作流节点之所以出现在 Trace 中，是因为工具函数声明了 `callbacks: Callbacks` 参数：LangChain 会把当前工具的 child callback manager 注入进来，工具再把它传给 `graph.invoke(config={"callbacks": callbacks})`。

## 3. 项目结构

```text
app/
├── main.py                      # FastAPI 路由与页面
├── config.py                    # Settings（环境变量配置）
├── agent/
│   ├── factory.py               # build_model / build_agent / SYSTEM_PROMPT
│   └── rule_model.py            # RuleBasedSimulationModel（离线 ChatModel）
├── tools/
│   ├── lab_data.py              # 写死的实验配置与指标定义
│   ├── simulation.py            # 5 个仿真 @tool 工具
│   └── workflow.py              # 工具内部 LangGraph 状态机 + run_workflow_analysis
├── observability/
│   ├── callback.py              # LangfuseTraceCallback（LangChain 回调 → span）
│   ├── store.py                 # TraceStore（SQLite 镜像 + metrics + eval 聚合）
│   └── service.py               # ObservabilityService（SDK 封装）
├── eval/
│   ├── cases.py                 # EvalCase 用例集（预期轨迹 + 关键词）
│   └── evaluator.py             # AgentEvaluator（AgentEvals 轨迹评测）
└── static/                      # index.html / styles.css / app.js
data/traces.db                   # 运行后自动生成
```

## 4. 核心类与参数详解

### `Settings`（`app/config.py`）

由 `Settings.from_env()` 从环境变量 / `.env` 构造，是 frozen dataclass。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `model_provider` | `str` | `auto` | `auto`：有 Key 用 OpenAI，否则用规则模型；`rule` / `openai` 强制指定 |
| `openai_model` | `str` | `gpt-4o-mini` | 传给 `ChatOpenAI(model=...)` |
| `openai_api_key` | `str \| None` | 环境变量 | 为空时不走外部模型 |
| `openai_base_url` | `str \| None` | `None` | 兼容 OpenAI 协议的自定义网关 |
| `langfuse_public_key` | `str \| None` | 环境变量 | Langfuse 项目公钥 |
| `langfuse_secret_key` | `str \| None` | 环境变量 | Langfuse 项目密钥 |
| `langfuse_host` | `str` | `https://cloud.langfuse.com` | Langfuse 服务地址，用于 SDK 上报与前端链接 |
| `db_path` | `Path` | `./data/traces.db` | 本地追踪镜像 SQLite 路径，可用 `TRACE_DB_PATH` 覆盖 |
| `host` / `port` | `str` / `int` | `0.0.0.0` / `8000` | Web 监听地址 |

派生属性：`use_openai`（是否用真实模型）、`model_name`（写入 span 的模型标识）、`langfuse_enabled`（密钥齐全才上报远端）。

### `RuleBasedSimulationModel`（`app/agent/rule_model.py`）

继承 `BaseChatModel`，可用 `bind_tools()` 绑定工具，输出 LangChain 标准 `AIMessage.tool_calls`。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `bound_tools` | `list` | `[]` | `bind_tools(tools)` 注入的工具列表；演示逻辑按工具名做确定性规划 |
| `max_tokens_hint` | `int` | `4096` | 模拟 token 统计的提示上限（非真实分词器） |

关键方法：

- `bind_tools(tools, **kwargs)`：返回携带工具的新实例，模拟 `ChatOpenAI.bind_tools` 行为，满足 `create_agent` 的要求。
- `_generate(messages, stop=None, run_manager=None, **kwargs)`：从最后一条 `HumanMessage` 识别意图（列出/配置/运行/对比/解释），生成一次或多次工具调用；收到 `ToolMessage` 后输出带「思考过程 + 执行结果」的最终回答，并附带 `usage_metadata`。
- `_llm_type`：`rule-based-simulator`，与 `Settings.model_name` 一致，出现在追踪元数据中。

若配置 OpenAI Key，`build_model()` 改用 `ChatOpenAI(model=openai_model, api_key=..., base_url=..., temperature=0)`，其余链路完全不变。

### 仿真工具（`app/tools/simulation.py`）

通过 `@tool` 注册，`create_agent` 自动把函数签名/文档字符串转成工具 schema。

| 工具 | 参数 | 返回要点 |
| --- | --- | --- |
| `list_experiments` | 无 | 实验总数、ID、名称、场景、别名 |
| `get_experiment_config` | `experiment_id: str` | 实验参数字典、基线指标 |
| `run_simulation` | `experiment_id: str`, `iterations: int = 500`, `noise_level: float = 0.02`, `strategy: "baseline"\|"optimized" = "optimized"` | 成功率、平均/尾时延、吞吐、能耗、与基线差异、结论 |
| `compare_experiments` | `experiment_ids: list[str]`（≥2）, `metric: str = "success_rate"` | 排名、领先幅度、推荐结论；`metric` 支持英文键名或中文别名 |
| `explain_metric` | `metric: str` | 指标名称、单位、方向、定义、公式 |
| `run_workflow_analysis` | `experiment_id: str`, `focus: str = "risk"`, `callbacks: Callbacks = None`（LangChain 自动注入） | 工具内部 LangGraph 工作流返回的风险等级、风险项、指标与结论 |

`iterations` 与 `noise_level` 被 clamp 到合理范围；结果由 `lab_data.py` 的静态基线 + SHA256 确定性扰动推导，因此同一输入每次结果一致，也**不是**真实物理仿真。

### `AnalysisState`（`app/tools/workflow.py`）

LangGraph 节点间流转的 `TypedDict`，字段即工作流状态：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `experiment_id` | `str` | 输入：实验 ID |
| `focus` | `str` | 输入：关注点，`risk` / `efficiency` |
| `metrics` | `dict[str, float]` | `collect_metrics` 写入的指标 |
| `flags` | `list[str]` | `evaluate_risk` 识别的风险项 |
| `risk_level` | `str` | `low` / `medium` / `high` |
| `steps` | `list[str]` | 已执行节点名，便于核对条件分支 |
| `report` | `dict` | `build_report` 生成、最终作为工具返回值 |
| `errors` | `list[str]` | 校验错误信息；非空时走 `build_report` 的错误分支 |

### `SimulationAnalysisWorkflow`（`app/tools/workflow.py`）

在工具内部编译并运行 `StateGraph` 的类。

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `name` | `str` | `simulation-analysis-workflow` | 编译图的 run_name，显示为 Trace 中的 chain span 名称 |
| `iterations` | `int` | `500` | 静态基线推导的迭代次数（确定性种子） |
| `risk_thresholds` | `dict[str, float] \| None` | 成功率下限 0.95、P95 上限 350ms、能耗上限 45kWh、吞吐比下限 0.95、能耗比上限 1.0 | 判定阈值；传入的键覆盖默认值，不会丢失未传入的键 |

节点与方法：`validate_input()`（校验并规范化 ID/focus，决定分支）、`collect_metrics()`、`evaluate_risk()`（risk 用成功率/尾延迟/能耗，efficiency 用吞吐比/能耗比）、`build_report()`、`_route_after_validation()`（条件边）、`build()`（编译图并缓存）、`run(experiment_id, focus, callbacks)`（执行并返回 report）。`run()` 的 `callbacks` 参数来自工具的回调注入，会把每个节点写成 Langfuse/本地 observation。

工具函数 `run_workflow_analysis` 的 `callbacks` 参数不会出现在模型可见的 schema 中（LangChain 将其视为过滤参数），但它让工具内部状态机完整继承 Agent 调用的 trace 上下文。

### `build_agent(settings)`（`app/agent/factory.py`）

封装 `langchain.agents.create_agent`，使用到的参数：

| 参数 | 传入值 | 说明 |
| --- | --- | --- |
| `model` | `RuleBasedSimulationModel()` 或 `ChatOpenAI(...)` | 必须实现 `bind_tools`；决定推理与工具选择 |
| `tools` | `ALL_TOOLS`（6 个 `@tool`） | Agent 可调用的工具集合（含工作流工具） |
| `system_prompt` | `SYSTEM_PROMPT` | 工具事实约束、中文回答格式，注入为 SystemMessage |
| `name` | `simulation-lab-agent` | 出现在 LangGraph 事件与 trace 名称中 |

`create_agent` 内部是 LangGraph 的 `model → tools → model` 循环，回调事件会携带 `parent_run_id`，这是构建父子 span 的依据。其他可用参数（本项目未用）：`middleware`、`state_schema`、`checkpointer`、`response_format`、`debug` 等。

### `LangfuseTraceCallback`（`app/observability/callback.py`）

继承 `BaseCallbackHandler`，**每次 `agent.invoke` 新建一个实例**，把回调事件同时写入 Langfuse 与本地镜像。

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `trace_id` | `str` | 32 位十六进制 ID，本地与远端共用，可跨页面定位 |
| `store` | `TraceStore` | 本地持久化层 |
| `client` | `Langfuse \| None` | 远端客户端；`None` 时只写本地 |
| `input_value` | `Any` | 用户输入，写入根 span / trace |
| `model_name` | `str` | 写入 generation 与 trace 的模型名 |
| `langfuse_url` | `str \| None` | 远端 trace URL，写入本地记录供页面跳转 |

事件映射：

| 回调 | 生成的 observation | 备注 |
| --- | --- | --- |
| `on_chain_start/end/error` | `agent`（根）/ `chain` | 根结束时汇总并 finalize trace |
| `on_chat_model_start` / `on_llm_start` | `generation` | 两者去重，避免重复 span |
| `on_llm_end` | 更新 generation | 写入模型输出、`usage_details.input/output/total` |
| `on_tool_start/end/error` | `tool` | 写入参数、返回值、耗时、`level=ERROR` |
| `on_chain_error` / `on_llm_error` | 标记错误 | trace 状态置为 `error` |

### `TraceStore`（`app/observability/store.py`）

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `db_path` | `Path` | SQLite 文件；父目录自动创建，启用 WAL |

主要方法：`create_trace()`、`add_observation()`、`update_observation()`、`finalize_trace()`（汇总 LLM/工具次数、Token、错误数、耗时）、`add_score()`、`list_traces(limit, trace_id)`、`get_trace(trace_id)`、`metrics()`；评测相关：`save_eval_result(record)`、`list_eval_results(limit)`（每个 case 只取最新）、`eval_summary()`。所有结构复杂的值以 JSON 字符串落库，读取时反序列化。

### `ObservabilityService`（`app/observability/service.py`）

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `settings` | `Settings` | 密钥齐全时构造 `Langfuse(public_key=..., secret_key=..., host=..., tracing_enabled=True, environment="demo")` |

主要方法：

- `new_trace(input_value) -> str`：生成 trace_id 并写入本地。
- `callback(trace_id, input_value) -> LangfuseTraceCallback`：构造单次调用回调。
- `finalize_if_needed(trace_id, output)`：根 chain 异常时的兜底终态。
- `score(trace_id, value, comment)`：本地写入 + `client.create_score(name="user_feedback", trace_id=..., data_type="NUMERIC")`。
- `trace_url(trace_id)`：调用 `client.get_trace_url()` 生成远端链接。
- `flush()` / `shutdown()`：确保 span 与 score 上报。

### `EvalCase`（`app/eval/cases.py`）

一条验证用例的不可变数据类。

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `case_id` | `str` | 用例 ID，如 `EV-04` |
| `prompt` | `str` | 送给 Agent 的用户输入 |
| `category` | `str` | 用例类别：工具选择 / 参数提取 / 多步规划 / 指标解释 |
| `expected_trajectory` | `list[list[dict]]` | 预期工具轨迹；内层列表是一次 AI 消息中并行的 tool_calls，外层顺序是推理步数 |
| `expected_keywords` | `tuple[str, ...]` | 最终回答必须全部包含的词 |
| `description` | `str` | 展示在 Web 报告里的说明 |

内置 6 条用例覆盖：列实验、提取参数、运行仿真、先运行后对比的多步链路、指标别名映射、工具内部工作流调用。

### `AgentEvaluator`（`app/eval/evaluator.py`）

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `agent` | compiled agent | 必填 | 被评测的 Agent，与实验台共用同一个实例 |
| `observability` | `ObservabilityService` | 必填 | 评测调用也产生 trace，可在可观测性页/Langfuse 中查看 |
| `cases` | `list[EvalCase] \| None` | `EVAL_CASES` | 要运行的用例集合 |
| `match_mode` | `str` | `strict` | 传给 agentevals 的轨迹模式：strict / unordered / subset / superset |
| `args_match_mode` | `str` | `superset` | 工具参数匹配模式：允许实际调用携带参考之外的额外参数 |
| `latency_budget_ms` | `float` | `5000` | 单次调用延迟预算 |

核心方法：`run_case(case)` 运行单条并落库；`run_all()` 运行全部并返回 `results` 与 `summary`。辅助函数 `trajectory_to_messages()` / `extract_trajectory()` 负责在 LangChain 消息与 agentevals 输入格式之间转换。

评分口径：

```text
score = 0.6 × 轨迹匹配 + 0.3 × 回答关键词全命中 + 0.1 × 延迟达标
status = pass 仅当「轨迹匹配」与「回答关键词」同时通过
```

轨迹匹配由 `agentevals.trajectory.create_trajectory_match_evaluator()` 给出（比较每步工具名与参数），不依赖 LLM Judge，因此离线、稳定、可复现。结果写入 `eval_results` 表，Web 页只展示每个用例的最新结果。

### HTTP API（`app/main.py`）

| 方法 / 路径 | 请求参数 | 响应 |
| --- | --- | --- |
| `POST /api/agent/invoke` | `InvokeRequest.message: str`（1~4000 字） | `trace_id`、`answer`、`steps`（推理/工具调用/工具结果）、`trace` 摘要、`langfuse_url` |
| `GET /api/traces` | query: `limit`（≤200）、`trace_id`（模糊匹配） | Trace 列表 |
| `GET /api/traces/{trace_id}` | path: trace_id | Trace 详情 + observations + scores |
| `POST /api/traces/{trace_id}/score` | `ScoreRequest.value: float`（1~5）、`comment?: str` | 写入结果 |
| `GET /api/metrics` | — | 聚合指标与工具/模型分布 |
| `GET /api/config` | — | 模型、Langfuse 状态、工具定义、实验数据 |
| `GET /api/evals/cases` | — | 内置用例及 eval 配置（库、匹配模式、延迟预算） |
| `GET /api/evals` | — | 每个用例的最新结果与汇总 |
| `POST /api/evals/run` | query: `case_id?`（不传则跑全部） | 本轮 `results` 与 `summary` |
| `GET /api/health` | — | 健康检查 |

## 5. Agent 验证：用 AgentEvals 跑评测

验证目标是「Agent 有没有按预期选对工具、传对参数、按对顺序」，而不是只检查最终文本。

**运行方式**（任选其一）：

- Web：打开 `/evals`，点击「运行全部评测」；表格显示通过率、分数、轨迹/回答/延迟三项状态，点击行查看预期与实际轨迹对比，并可跳转到对应 Trace。
- API：`curl -X POST http://localhost:8000/api/evals/run`，再用 `GET /api/evals` 查询结果；`?case_id=EV-04` 可只跑一条。
- 代码：

```python
from app.agent import build_agent
from app.config import Settings
from app.eval import AgentEvaluator
from app.observability import ObservabilityService

settings = Settings.from_env()
obs = ObservabilityService(settings)
report = AgentEvaluator(agent=build_agent(settings), observability=obs).run_all()
print(report["summary"])
```

**为什么用 agentevals**：它提供 `create_trajectory_match_evaluator()`，可直接比较 LangChain 工具调用轨迹；本项目使用 `strict` 分组匹配 + `superset` 参数匹配（实际调用可多传默认参数），无需 LLM Judge，离线即可稳定运行。6 条内置用例覆盖单工具、参数提取、多步规划、指标解释与工具内工作流；当前基线结果为 **6/6 通过**，页面会展示每次运行的真实数据。评测调用本身也走同一套 Langfuse 回调，可在 Trace 列表里用 `[eval]` 前缀找到。

## 6. 在 Langfuse 里看什么

配置密钥后，一次调用在 Langfuse 中可见：

- **Trace**：名称为 `simulation-lab-agent`，input 是用户问题，output 是最终回答，metadata 含 `session_id=demo-web`；页面「可观测性」里点「在 Langfuse 打开」可直达。
- **Observation / Tools**：`agent`、`chain.model`、`chain.tools`、`tool.run_simulation` 等层级；每个 tool span 有 input 参数、output 结果和 duration。
- **Generation**：模型名、prompt/completion（规则模型会显示其显式推理文本）、`usage_details`（input/output/total tokens）。
- **Scores**：页面上的「好评 (5) / 待改进 (1)」会创建 `user_feedback` score。
- **Metrics**：可观测性页展示调用次数、成功率、平均/P95 耗时、Token 总量、按工具名的调用分布。

未配置密钥时，页面读取的是同一套回调写入的 SQLite 镜像，字段与远端 span 一一对应，因此界面体验一致，只是没有远端链接。

## 7. 注意事项

- `data/traces.db` 是本地演示存储，生产环境应替换为企业级存储并增加鉴权/限流。
- 工具数据全部写死，适合脱机演示；要接真实仿真器，只需替换 `app/tools/simulation.py` 中工具的实现，保留函数签名与 docstring 即可。
- 规则模型按中文关键词规划工具，不是通用推理模型；需要自然语言泛化能力时配置 `OPENAI_API_KEY`。
- 若端口被占用：`PORT=8010 uvicorn app.main:app --reload`。

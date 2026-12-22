# Hello Agent Framework

一个基于原生 OpenAI Chat Completions API 的极简 Agent 框架，核心能力包括：

- `@tool` 函数工具装饰器
- 自动生成工具参数 JSON Schema
- `ToolRegistry` 工具注册、校验和执行
- 基于原生 Function Calling 的 ReAct 工具循环
- 进程内短期会话 Memory
- 非流式、Trace 和流式三种运行方式
- 单轮和交互式命令行入口

当前框架不依赖 LangChain 或 LangGraph。

## 环境要求

- Python 3.10+
- 支持 OpenAI Chat Completions 和 Function Calling 的模型接口

## 安装

```powershell
python -m pip install -r requirements.txt
```

根据 `.env.example` 创建 `.env`，至少配置：

```dotenv
LLM_API_KEY=your-api-key
LLM_MODEL=your-model-name
LLM_BASE_URL=
```

`LLM_BASE_URL` 留空时使用 OpenAI 默认地址。

## 目录结构

```text
hello-agent-framework/
|-- agent.py          # Agent 主循环、Trace、流式事件和工具编排
|-- config.py         # 环境变量配置
|-- llm.py            # 原生 OpenAI 非流式与流式封装
|-- main.py           # CLI 入口和示例工具
|-- memory.py         # 进程内短期会话记忆
|-- message.py        # 内部统一消息模型
|-- streaming.py      # Agent 流式事件模型
|-- trace.py          # 执行轨迹模型
|-- requirements.txt
|-- tool/
|   |-- tool.py       # Tool 与 ToolParameter 抽象
|   |-- toolfactory.py
|   |-- toolregistry.py
|   `-- toolresponse.py
`-- tests/
    `-- test_toolfactory.py
```

## 定义工具

工具函数必须为每个参数提供类型注解：

```python
from tool import tool


@tool
def add(x: int, y: int) -> int:
    """计算两个整数之和。"""
    return x + y


@tool(name="current_time", description="返回当前时间")
def get_time() -> str:
    return "2026-01-01T00:00:00"
```

当前支持的参数类型：

- `str`
- `int`
- `float`
- `bool`
- `list[T]`
- `dict`
- `dict[str, T]`

函数名或显式工具名只能包含字母、数字、下划线和短横线，且长度不超过 64。

第一版不支持：

- 异步工具函数
- `*args`、`**kwargs`
- 位置限定参数
- `Optional`、`Union`
- `Literal`、`Enum`
- 嵌套 Pydantic 模型

工具实现可以返回 `ToolResponse`，也可以返回字符串、字典、列表、数字、布尔值或 `None`，框架会自动转换为统一响应。

## 创建 Agent

```python
from agent import Agent
from config import load_settings
from llm import LLM
from tool import tool


@tool
def add(x: int, y: int) -> int:
    """计算两个整数之和。"""
    return x + y


settings = load_settings()
model = LLM(settings)
agent = Agent(
    model=model,
    name="assistant",
    tools=[add],
)

answer = agent.run("default", "帮我计算 1 + 8")
print(answer)
```

创建后也可以继续绑定工具：

```python
agent.bind_tools(another_tool)
agent.bind_tools([tool_a, tool_b])
```

## 运行方式

### 普通运行

`run(session_id, user_input) -> str`

- 执行完整 ReAct 工具循环。
- Memory 只保存短期用户、助手和工具消息。
- 返回最终文本。

### 带轨迹运行

`run_with_trace(session_id, user_input) -> AgentResult`

```python
result = agent.run_with_trace("default", "帮我计算 1 + 8")

print(result.answer)
print(result.trace.model_dump_json(indent=2))
```

Trace 会记录：

- 每次模型调用
- Assistant 可见文本
- 工具名称、参数、状态和结果
- 模型与工具耗时
- 最终回答或错误

如果模型调用或执行过程失败，会抛出 `AgentRunError`，可通过 `exc.trace` 获取失败轨迹。

### 流式运行

`stream(session_id, user_input) -> Iterator[AgentStreamEvent]`

```python
for event in agent.stream("default", "帮我计算 1 + 8"):
    if event.type == "content":
        print(event.content, end="", flush=True)
    elif event.type == "final":
        print()
```

流式事件类型：

- `content`：模型文本增量
- `tool_start`：工具开始执行
- `tool_result`：工具执行完成
- `final`：本轮结束

流式路径不记录 Trace。完整回答已经通过 `content` 事件输出，消费 `final` 事件时不要重复打印其中的文本。

## 命令行使用

单轮请求：

```powershell
python main.py "帮我计算 1 + 8"
```

显示执行轨迹：

```powershell
python main.py --trace "帮我计算 1 + 8"
```

实时流式输出：

```powershell
python main.py --stream "帮我计算 1 + 8"
```

指定会话：

```powershell
python main.py --session demo "现在几点"
```

交互模式：

```powershell
python main.py
```

交互模式下输入 `exit` 或 `quit` 退出。

`--trace` 与 `--stream` 互斥，不能同时使用。

## 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `LLM_API_KEY` | 无 | 模型 API Key，必填 |
| `LLM_MODEL` | 无 | 模型名称，必填 |
| `LLM_BASE_URL` | 空 | OpenAI 兼容接口地址 |
| `MAX_AGENT_STEPS` | `6` | 单次请求最大模型调用轮数 |
| `MAX_CONTEXT_MESSAGES` | `20` | 上下文最大消息数 |
| `MAX_CONTEXT_CHARS` | `12000` | 上下文最大字符数 |
| `MAX_TOOL_OUTPUT_CHARS` | `4000` | 单个工具结果最大字符数 |
| `REQUEST_TIMEOUT_SECONDS` | `60` | 模型请求超时时间 |
| `MAX_RETRIES` | `1` | 模型请求最大重试次数 |
| `LLM_TEMPERATURE` | `0.0` | 模型温度 |

## 测试

当前仓库只包含工具层自动化测试：

```powershell
python -m unittest discover -s tests -v
```

测试不需要网络或真实 API Key。

## 当前限制

- Memory 只保存在当前进程内，退出后不会保留。
- 重复传入同一个 `session_id` 可以共享短期会话历史。
- Agent 和工具执行目前是同步接口。
- 流式路径不记录 Trace。
- 不包含 RAG、向量数据库、多 Agent、MCP、Web UI 和分布式调度。

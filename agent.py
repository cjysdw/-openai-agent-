import copy
import datetime
import json
import time
from dataclasses import dataclass
from json import JSONDecodeError
from typing import Any, Iterator, Optional

from llm import LLM, LLMError
from memory import Memory
from message import Message
from streaming import AgentStreamEvent
from tool import ToolRegistry, Tool, ToolResponse
from trace import AgentResult, AgentTrace, AgentStepTrace, ToolExecutionTrace

SYS_PROMPT = "你是一个聪明的AI助手"


@dataclass(frozen=True)
class _ToolCallExecution:
    tool_call_id: str
    tool_name: str
    raw_arguments: str
    parsed_arguments: Optional[dict[str, Any]]
    response: ToolResponse
    error: Optional[str] = None

    @property
    def status(self) -> str:
        if self.error is not None:
            return "INVALID_ARGUMENTS"
        return self.response.status.value

    @property
    def result_text(self) -> str:
        return self.response.to_model_text()


class AgentRunError(LLMError):
    trace: AgentTrace

    def __init__(self, message, trace: AgentTrace):
        super().__init__(message)
        self.trace = trace


class Agent:
    model: LLM
    memory: Memory
    tools: ToolRegistry
    system_prompt: str

    def __init__(self, model, name: str, tools: Optional[list] = None, system_prompt=None, max_steps=6):
        if model is None:
            raise ValueError("model cannot be None")

        if not isinstance(name, str):
            raise ValueError("name must be str")
        elif name.strip() == "":
            raise ValueError("name cannot be empty")

        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps 必须大于0")

        if tools is not None and not isinstance(tools, list):
            raise TypeError("tools must be a list")

        if system_prompt is None:
            system_prompt = SYS_PROMPT
        elif not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be str")
        elif system_prompt.strip() == "":
            raise ValueError("system_prompt cannot be empty")

        self.system_prompt = system_prompt.strip()
        self.model = model
        self.name = name.strip()
        self.max_steps = max_steps
        self.memory = Memory()
        self.tools = self._build_registry(tools)

    def _build_registry(self, tools):
        registry = ToolRegistry()
        if tools is None:
            return registry
        if not isinstance(tools, list):
            raise TypeError("tools must be a list")
        for tool in tools:
            if not isinstance(tool, Tool):
                raise TypeError("tool must be a Tool")
            registry.register(tool)
        return registry

    def bind_tools(self, tools: Tool | list[Tool]):
        if isinstance(tools, Tool):
            self.tools.register(tools)
        elif isinstance(tools, list):
            for tool in tools:
                if not isinstance(tool, Tool):
                    raise TypeError("tool must be a Tool")
            for tool in tools:
                self.tools.register(tool)
        else:
            raise TypeError("tools must be a Tool")

    def run(self, session_id, user_input):
        result = self.run_with_trace(session_id, user_input)
        return result.answer

    def _normalize_ai_message(self, response):
        if response is None:
            raise ValueError("response cannot be None")

        if isinstance(response, Message):
            return response
        elif isinstance(response, dict):
            content = response.get("content")
            tool_calls = response.get("tool_calls", None)
        elif hasattr(response, "content"):
            content = getattr(response, "content")
            tool_calls = getattr(response, "tool_calls", None)
        else:
            raise TypeError(f"不支持的 response 类型: {type(response)}")

        if content is not None and not isinstance(content, str):
            raise TypeError(f"content 必须是 None 或 str，实际为 {type(content).__name__}")

        parsed_tool_calls = []
        if tool_calls:
            for tool_call in tool_calls:
                if isinstance(tool_call, dict):
                    tool = copy.deepcopy(tool_call)
                elif hasattr(tool_call, "model_dump"):
                    tool = tool_call.model_dump(exclude_none=True)
                else:
                    func_obj = getattr(tool_call, "function", None)
                    if func_obj is None:
                        raise TypeError(f"无法解析的 tool_call 格式，缺少 function 属性: {type(tool_call)}")
                    if isinstance(func_obj, dict):
                        name = func_obj.get("name")
                        arguments = func_obj.get("arguments")
                    else:
                        name = getattr(func_obj, "name", None)
                        arguments = getattr(func_obj, "arguments", None)

                    tool = {
                        "id": getattr(tool_call, "id", None),
                        "type": getattr(tool_call, "type", "function"),
                        "function": {
                            "name": name,
                            "arguments": arguments
                        }
                    }

                function = tool.get("function")
                if not isinstance(tool.get("id"), str) or not tool.get("id").strip():
                    raise TypeError("tool id cannot be None")

                if not function or not isinstance(function, dict):
                    raise TypeError("tool function cannot be None")
                if not isinstance(function.get("name"), str) or not function.get("name").strip():
                    raise TypeError("tool function name cannot be None")
                # 提取 arguments
                func_args = function.get("arguments")

                # 预处理：如果它本身是字符串，先去掉首尾空格，方便后续判断
                # 如果它是 None，isinstance 会是 False，不会执行 strip，保留 None
                normalized_args = func_args.strip() if isinstance(func_args, str) else func_args

                if normalized_args is None:
                    # 1. None：转成 "{}"
                    function["arguments"] = "{}"
                elif isinstance(normalized_args, str):
                    if not normalized_args:
                        # 2. 字符串且去除空格后为空：转成 "{}"
                        function["arguments"] = "{}"
                    else:
                        # 3. 字符串非空：保留
                        function["arguments"] = normalized_args
                else:
                    # 4. 其他类型：抛 TypeError
                    raise TypeError(f"tool function arguments must be a string or None, got {type(func_args)}")
                tool["type"] = tool.get("type") if tool.get("type") else "function"
                parsed_tool_calls.append(tool)
        return Message.assistant(content=content, tool_calls=parsed_tool_calls or None)

    def _parse_tool_arguments(self, raw_arguments):
        if isinstance(raw_arguments, dict):
            return copy.deepcopy(raw_arguments)
        elif raw_arguments is None:
            return {}
        elif isinstance(raw_arguments, str):
            raw_arguments = raw_arguments.strip()
            if not raw_arguments:
                return {}
            try:
                json_arguments = json.loads(raw_arguments)
            except JSONDecodeError:
                raise ValueError("解析参数列表失败")
            if not isinstance(json_arguments, dict):
                raise ValueError(f"tool arguments must be a dict, got {type(json_arguments)}")
            return json_arguments
        else:
            raise TypeError(f"tool arguments must be a dict, got {type(raw_arguments)}")

    @staticmethod
    def _extract_tool_call(tool_call: dict[str, Any]) -> tuple[str, str, str]:
        function = tool_call.get("function") or {}
        return (
            tool_call.get("id"),
            function.get("name"),
            function.get("arguments"),
        )

    def _execute_tool_call(
        self,
        tool_call: dict[str, Any],
    ) -> _ToolCallExecution:
        call_id, name, raw_arguments = self._extract_tool_call(tool_call)

        try:
            parsed_arguments = self._parse_tool_arguments(raw_arguments)
        except Exception as exc:
            response = ToolResponse.error(
                code="INVALID_ARGUMENTS",
                message=f"工具{name}参数解析错误,{exc}",
            )
            return _ToolCallExecution(
                tool_call_id=call_id,
                tool_name=name,
                raw_arguments=raw_arguments,
                parsed_arguments=None,
                response=response,
                error=str(exc),
            )

        response = self.tools.execute(name, parsed_arguments)
        return _ToolCallExecution(
            tool_call_id=call_id,
            tool_name=name,
            raw_arguments=raw_arguments,
            parsed_arguments=parsed_arguments,
            response=response,
        )

    def run_with_trace(self, session_id, user_input) -> AgentResult:
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        trace = AgentTrace(session_id=session_id,
                           agent_name=self.name,
                           user_input=user_input,
                           steps=[],
                           final_answer=None,
                           success=False,
                           error=None,
                           started_at=now,
                           finished_at=None
                           )

        if not isinstance(session_id, str):
            raise TypeError("session_id 必须为字符串")
        elif not session_id.strip():
            raise ValueError("session_id cannot be empty")
        if not isinstance(user_input, str):
            raise TypeError("user_input must be str")
        elif not user_input.strip():
            raise ValueError("user_input cannot be empty")
        tool_schemas = self.tools.schemas() or None
        message = Message.user(user_input)
        self.memory.append(session_id, message)
        try:
            for step in range(self.max_steps):
                start = time.perf_counter()
                sys_message = Message.system(self.system_prompt)
                message_list = [sys_message, *self.memory.get_context(session_id)]
                try:
                    response = self.model.chat(message_list, tools=tool_schemas or None)
                except AgentRunError:
                    raise
                except Exception as exc:
                    trace.success = False
                    trace.error = f"大模型调用失败，{exc}"
                    trace.finished_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    raise AgentRunError(
                        f"Agent 执行失败: {type(exc).__name__}: {exc}",
                        trace,
                    )from exc
                response = self._normalize_ai_message(response)
                model_duration_ms = time.perf_counter() - start
                step_trace = AgentStepTrace(step=step + 1,
                                            assistant_content=response.content,
                                            tool_calls=[],
                                            model_duration_ms=model_duration_ms * 1000)
                trace.steps.append(step_trace)
                self.memory.append(session_id, response)

                if getattr(response, "tool_calls", None) is not None:

                    tool_calls = response.tool_calls
                    for tool_call in tool_calls:
                        start = time.perf_counter()
                        execution = self._execute_tool_call(tool_call)
                        duration_ms = (time.perf_counter() - start) * 1000
                        result_text = execution.result_text
                        tool_trace = ToolExecutionTrace(
                            tool_call_id=execution.tool_call_id,
                            tool_name=execution.tool_name,
                            raw_arguments=execution.raw_arguments,
                            parsed_arguments=execution.parsed_arguments,
                            status=execution.status,
                            result_text=result_text,
                            duration_ms=duration_ms,
                            error=execution.error,
                        )
                        step_trace.tool_calls.append(tool_trace)

                        tool_message = Message.tool(
                            tool_call_id=execution.tool_call_id,
                            content=result_text,
                        )
                        self.memory.append(session_id, tool_message)

                else:
                    res = getattr(response, "content", None)
                    if not res or not res.strip():
                        raise LLMError("模型返回内容不能为空")
                    trace.final_answer = res
                    trace.success = True
                    trace.finished_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    return AgentResult(answer=res, trace=trace)
        except AgentRunError:
            raise
        except Exception as exc:
            trace.success = False
            trace.error = str(exc)
            trace.finished_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            raise AgentRunError(f"Agent 执行失败: {type(exc).__name__}: {exc}", trace)
        trace.final_answer = "已达到每轮对话最大调用次数"
        trace.success = False
        trace.error = "max_steps_exceeded"
        trace.finished_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return AgentResult(
            answer="已达到每轮对话最大调用次数",
            trace=trace)

    def stream(self, session_id, user_input) -> Iterator[AgentStreamEvent]:
        if not isinstance(session_id, str):
            raise TypeError("session_id 必须为字符串")
        elif not session_id.strip():
            raise ValueError("session_id cannot be empty")
        if not isinstance(user_input, str):
            raise TypeError("user_input must be str")
        elif not user_input.strip():
            raise ValueError("user_input cannot be empty")
        tool_schemas = self.tools.schemas() or None
        message = Message.user(user_input)
        self.memory.append(session_id, message)

        for step in range(self.max_steps):
            assistant_message = None
            sys_message = Message.system(self.system_prompt)
            message_list = [sys_message, *self.memory.get_context(session_id)]
            stream = self.model.stream_chat(message_list, tools=tool_schemas)
            for event in stream:
                if event.type == "content":
                    yield AgentStreamEvent(type="content", content=event.content)
                elif event.type == "message":
                    assistant_message = self._normalize_ai_message(event.message)

            if assistant_message:
                self.memory.append(session_id, assistant_message)
                tool_calls = assistant_message.tool_calls
                if tool_calls:
                    for tool_call in tool_calls:
                        call_id, name, _ = self._extract_tool_call(tool_call)
                        yield AgentStreamEvent(
                            type="tool_start",
                            tool_call_id=call_id,
                            tool_name=name,
                        )

                        execution = self._execute_tool_call(tool_call)
                        tool_message = Message.tool(
                            tool_call_id=execution.tool_call_id,
                            content=execution.result_text,
                        )
                        self.memory.append(session_id, tool_message)
                        yield AgentStreamEvent(
                            type="tool_result",
                            tool_call_id=execution.tool_call_id,
                            tool_name=execution.tool_name,
                            tool_status=execution.status,
                        )
                else:
                    if isinstance(assistant_message.content, str) and assistant_message.content.strip() != "":
                        yield AgentStreamEvent(type="final", content=assistant_message.content)
                        return
                    else:
                        raise LLMError("模型调用返回错误")
            else:
                raise LLMError("模型调用返回错误")
            if step == self.max_steps - 1:
                yield AgentStreamEvent(type="final", content="模型调用达到最大轮次限制")
                ai_message=Message.assistant(content="模型调用达到最大轮次限制")
                self.memory.append(session_id, ai_message)


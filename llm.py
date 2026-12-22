from typing import Iterator, Literal, Any

from openai import AuthenticationError, OpenAI
from openai.types.chat import ChatCompletionMessage, ChatCompletionChunk
from pydantic import BaseModel
import copy as cp
from config import Settings
from message import Message


class LLMError(Exception):
    pass


class LLMStreamEvent(BaseModel):
    type: Literal["content", "message"]
    content: str = ""
    message: dict | None = None


class LLMStreamAccumulator:
    content_parts: list[str]
    tool_calls_by_index: dict[int, dict[str, Any]]

    def __init__(self) -> None:
        self.content_parts: list[str] = []
        self.tool_calls_by_index: dict[int, dict[str, Any]] = {}

    def consume(self, chunk):
        text_delta = ""
        if not chunk.choices:
            return ""
        elif len(chunk.choices) > 1:
            raise ValueError("仅支持单个 choice")
        choice = chunk.choices[0]
        delta = choice.delta
        if not delta:
            return ""
        content = delta.content
        if content is None:
            pass

        elif not isinstance(content, str):
            raise TypeError(f"content must be str, got {type(content)}")
        elif content:
            self.content_parts.append(content)
            text_delta = content

        tool_calls = delta.tool_calls
        if tool_calls:
            for tool_call in tool_calls:
                index = tool_call.index
                if index not in self.tool_calls_by_index:
                    self.tool_calls_by_index[index] = {"id": "", "type": "function",
                                                       "function": {"name": "", "arguments": ""}}

                call_id = tool_call.id
                if call_id:
                    self.tool_calls_by_index[index]["id"] = call_id
                if tool_call.type:
                    func_type = tool_call.type
                    self.tool_calls_by_index[index]["type"] = func_type
                function = tool_call.function

                if function is not None:

                    delta_function_name = function.name
                    if delta_function_name is not None:
                        self.tool_calls_by_index[index]["function"]["name"] = \
                        self.tool_calls_by_index[index]["function"]["name"] + delta_function_name
                    delta_function_arguments = function.arguments
                    if delta_function_arguments is not None:
                        self.tool_calls_by_index[index]["function"]["arguments"] = \
                        self.tool_calls_by_index[index]["function"]["arguments"] + delta_function_arguments
        return text_delta

    def finalize(self) -> dict[str, Any]:
        for content in self.content_parts:
            if not isinstance(content, str):
                raise TypeError(f"content must be str, got {type(content)}")

        content_res = "".join(self.content_parts) or None
        tool_calls: list[dict[str, Any]] = []

        for index, raw_call in sorted(self.tool_calls_by_index.items()):
            call = cp.deepcopy(raw_call)

            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id.strip():
                raise ValueError(
                    f"tool call {index} is missing a valid id"
                )

            call_type = call.get("type")
            if call_type is None or call_type == "":
                call_type = "function"
            elif not isinstance(call_type, str) or not call_type.strip():
                raise ValueError(
                    f"tool call {index} type must be a non-empty str"
                )

            function = call.get("function")
            if not isinstance(function, dict):
                raise ValueError(
                    f"tool call {index} is missing function"
                )

            function_name = function.get("name")
            if (
                    not isinstance(function_name, str)
                    or not function_name.strip()
            ):
                raise ValueError(
                    f"tool call {index} is missing a valid function name"
                )

            function_arguments = function.get("arguments")
            if not isinstance(function_arguments, str):
                raise ValueError(
                    f"tool call {index} arguments must be str"
                )

            call["type"] = call_type
            tool_calls.append(call)

        return {
            "content": content_res,
            "tool_calls": tool_calls or None,
        }


class LLM:
    def __init__(self, setting: Settings) -> None:
        self._api_key = setting.llm_api_key
        self.client = OpenAI(
            api_key=setting.llm_api_key,
            base_url=setting.llm_base_url,
            timeout=setting.request_timeout_seconds,
            max_retries=setting.max_retries,
        )
        self.model_name = setting.llm_model
        self.temperature = setting.llm_temperature

    def chat(self, messages: list[Message], tools: list[dict] | None = None) -> ChatCompletionMessage:
        messages = [m.to_dict() for m in messages]
        kwargs = {
            "messages": messages,
            "model": self.model_name,
            "temperature": self.temperature,
        }
        if tools:
            kwargs["tools"] = tools

        try:
            response = self.client.chat.completions.create(**kwargs)
        except AuthenticationError as exc:
            raise LLMError(self._sanitize(f"认证失败: {exc}")) from exc
        except Exception as exc:
            raise LLMError(self._sanitize(f"{type(exc).__name__}: {exc}"))
        if not response.choices:
            raise LLMError("模型调用失败")
        if not response.choices[0].message:
            raise LLMError("模型调用无返回消息")
        return response.choices[0].message

    def stream_chat(self,
                    messages: list[Message],
                    tools: list[dict] | None = None
                   ) -> Iterator[LLMStreamEvent]:
        messages = [m.to_dict() for m in messages]
        kwargs = {
            "messages": messages,
            "model": self.model_name,
            "temperature": self.temperature,
            "stream": True
        }
        if tools:
            kwargs["tools"] = tools
        accumulator=LLMStreamAccumulator()
        try:
            stream = self.client.chat.completions.create(**kwargs)
            for chunk in stream:
                res_chunk = accumulator.consume(chunk)
                if res_chunk:
                    yield LLMStreamEvent(type="content", content=res_chunk)
            res_dict = accumulator.finalize()
            yield LLMStreamEvent(type="message", message=res_dict)
        except AuthenticationError as exc:
            raise LLMError(self._sanitize(f"认证失败: {exc}")) from exc
        except Exception as exc:
            raise LLMError(self._sanitize(f"{type(exc).__name__}: {exc}")) from exc





    def _sanitize(self, text: str) -> str:
        if self._api_key and self._api_key in text:
            text = text.replace(self._api_key, "***")
        return text

from copy import deepcopy

from .tool import Tool
from .toolresponse import ToolResponse

_TYPE_MAP = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
    }

class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def _validate(self, tool: Tool, arguments: dict) -> str | None:
        params = {p.name: p for p in tool.get_parameters()}

        missing = [p.name for p in params.values() if p.required and p.name not in arguments]
        if missing:
            return f"缺少必填参数: {', '.join(missing)}"

        unknown = [k for k in arguments if k not in params]
        if unknown:
            return f"存在未定义的参数: {', '.join(unknown)}"

        for name, value in arguments.items():
            param = params[name]
            check = _TYPE_MAP.get(param.type)
            if check is not None and not check(value):
                return f"参数 {name} 应为 {param.type}"

        for param in params.values():
            if not param.required and param.name not in arguments and param.default is not None:
                arguments[param.name] = deepcopy(param.default)

        return None

    def register(self, tool: Tool) -> None:  # 重名 raise ValueError
        if not isinstance(tool, Tool):
            raise TypeError(f"只能注册 Tool 实例，收到 {type(tool).__name__}")
        if tool.name in self._tools:
            raise ValueError(f"工具已注册: {tool.name}")
        self._tools[tool.name] = tool

    def contains(self, name: str) -> bool:
        return name in self._tools

    def schemas(self) -> list[dict]:  # [t.get_schema() for t in ...]:
        return [tool.to_openai_schema()
                for tool in self._tools.values()]

    def execute(self, name: str, arguments: dict) -> ToolResponse:
        tool = self._tools.get(name)
        if not tool:
            return ToolResponse.error(
                code="UNKNOWN_TOOL", message=f"工具不存在: {name}"
            )
        if not isinstance(arguments, dict):
            return ToolResponse.error(
                code="INVALID_ARGUMENTS", message="工具参数必须是 JSON 对象"
            )
        error = self._validate(tool, arguments)
        if error is not None:
            return ToolResponse.error(code="INVALID_ARGUMENTS", message=error)
        try:
            return tool.run(arguments)
        except Exception as exc:
            return ToolResponse.error(
                code="TOOL_EXCEPTION", message=f"{type(exc).__name__}: {exc}"
            )

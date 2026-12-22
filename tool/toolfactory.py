import inspect
import json
import typing
from typing import Any, Callable, Dict, List, Optional

from .tool import Tool, ToolParameter
from .toolresponse import ToolResponse
import re



class _FunctionTool(Tool):
    func: Callable
    params: List[ToolParameter]
    signature: inspect.Signature
    type_hints: Dict

    def __init__(
            self,
            func: Callable,
            params: Optional[List[ToolParameter]] = None,
            name: Optional[str] = None,
            description: Optional[str] = None,
    ):
        self.func = func
        given_params = params
        resolved_name = self._get_name(name)
        resolved_description = self._get_description(description)
        super().__init__(resolved_name, resolved_description)

        try:
            self.signature = inspect.signature(self.func)


        except (TypeError, ValueError) as exc:
            raise ValueError(f"无法获取工具函数签名: {exc}") from exc
        try:
            self.type_hints = typing.get_type_hints(self.func, include_extras=True)
        except(NameError, TypeError) as exc:
            raise ValueError(f"无法获取工具函数参数签名: {exc}") from exc

        self._validate_signature()

        self.params = self._build_params() if given_params is None else list(given_params)

    def get_parameters(self) -> List[ToolParameter]:
        return self.params

    def _build_params(self) -> List[ToolParameter]:
        params = []
        for name,param in self.signature.parameters.items():

            name =param.name
            try:
                annotation=self.type_hints.get(name, param.annotation)
                if not annotation:
                    raise ValueError(f"无法获取参数类型注解，{name}")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"无法获取参数类型注解，{name}")
            type_arr = self._map_annotation(annotation)
            type=type_arr[0]
            description = f"参数，{name}"
            required = param.default is inspect.Parameter.empty
            default = None if required else param.default
            json_schema=type_arr[1]
            param_tool =ToolParameter(name=name, type=type, description=description, required=required, default=default, json_schema=json_schema)
            params.append(param_tool)
        return params


    def _map_annotation(self,annotation)->tuple:
        if annotation is dict:
            return ("object",None)
        if isinstance(annotation, type):
            if annotation is str:
                return ("string",None)
            elif annotation is bool:
                return ("boolean",None)
            elif annotation is int:
                return ("integer",None)
            elif annotation is float:
                return ("number",None)
            else:
                raise ValueError(f"不支持的参数类型,{annotation}")
        elif typing.get_origin(annotation) is list:
            args=typing.get_args(annotation)
            if len(args) != 1:
                raise ValueError("列表元素种类不符合规则")
            args_type=self._map_annotation(args[0])
            if args_type[1] is None:
                return ("array",{"type": "array", "items": {"type": args_type[0]}})
            else:
                return ("array",{"type": "array", "items": args_type[1]})
        elif typing.get_origin(annotation) is dict:
            args = typing.get_args(annotation)
            if not args:  # 空元组 → 裸 dict / typing.Dict
                return ("object",None)  # 无约束的 object
            if len(args) != 2:
                raise ValueError("字典参数不符合规则")
            key_type, value_type = args
            if key_type is not str:
                raise ValueError("字典键必须为字符串")
            value_type =self._map_annotation(value_type)
            if value_type[1] is None:
                return ("object",{"type": "object", "additionalProperties": {"type": value_type[0]}})
            else:
                return ("object",{"type": "object", "additionalProperties": value_type[1]})
        raise ValueError("目前不支持注解参数类型")

    def _get_description(self, description: Optional[str]) -> str:
        if description is not None:
            resolved = description.strip()
            if not resolved:
                raise ValueError("工具描述不能为空")
            return resolved

        doc = inspect.getdoc(self.func)
        if doc:
            for line in doc.splitlines():
                if line.strip():
                    return line.strip()

        fallback_name = getattr(self.func, "__name__", "工具")
        return f"执行 {fallback_name}"

    def _get_name(self, name: Optional[str]) -> str:
        pattern = re.compile(r'^[A-Za-z0-9_-]+$')
        resolved=name if name is not None else getattr(self.func, "__name__", None)
        if not resolved:
            raise ValueError("工具名称不能为空")
        if len(resolved) > 64 or pattern.match(resolved) is None:
            raise ValueError("工具名称不合法")
        if not isinstance(resolved, str) or not resolved.strip():
            raise ValueError("无法确定工具名称")
        return resolved.strip()

    def _validate_signature(self) -> None:
        allowed_kinds = {
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        }

        for parameter in self.signature.parameters.values():
            if parameter.name in {"self", "cls"}:
                raise ValueError("工具函数不能包含 self 或 cls 参数")
            if parameter.kind not in allowed_kinds:
                raise ValueError(
                    f"参数 {parameter.name} 使用了不支持的参数类型；"
                    "第一版只支持普通参数和关键字参数"
                )
            if parameter.annotation is inspect.Parameter.empty:
                raise ValueError(f"参数 {parameter.name} 缺少类型注解")

    def _to_response(self, result):
        if isinstance(result, ToolResponse):
            return result
        elif isinstance(result, str):
            return ToolResponse.success(text=result)
        elif result is None:
            return ToolResponse.success(text="")
        elif isinstance(result, dict):
            try:
                res = json.dumps(result, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                return ToolResponse.error(code="INVALID_RESULT", message=str(exc))
            return ToolResponse.success(text=res, data=result)
        elif (isinstance(result, list)
              or isinstance(result, int)
              or isinstance(result, bool)
              or isinstance(result, float)):
            try:
                res = json.dumps(result, ensure_ascii=False, allow_nan=False)
                data = {}
                data["result"] = result
            except (TypeError, ValueError) as exc:
                return ToolResponse.error(code="INVALID_RESULT", message=str(exc))

            return ToolResponse.success(text=res, data=data)
        else:
            return ToolResponse.error(code="INVALID_RESULT", message=f"不支持的结果类型,{type(result).__name__}")

    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        if not isinstance(parameters, dict):
            return ToolResponse.error(
                code="INVALID_ARGUMENTS", message="工具参数必须是字典"
            )

        if inspect.iscoroutinefunction(self.func):
            return ToolResponse.error(
                code="UNSUPPORTED_ASYNC",
                message="同步 run() 不支持异步工具函数",
            )

        try:
            self.signature.bind(**parameters)
        except TypeError as exc:
            return ToolResponse.error(
                code="INVALID_ARGUMENTS", message=f"工具参数不匹配: {exc}"
            )

        # return ToolResponse.error(
        #     code="NOT_IMPLEMENTED",
        #     message="参数检查通过，函数执行和返回值转换尚未实现",
        # )
        try:
            result = self.func(**parameters)
        except Exception as exc:
            return ToolResponse.error(code="TOOL_EXCEPTION", message=str(exc))
        return self._to_response(result)

def tool(func: Optional[Callable] = None, *, name: Optional[str] = None,
    description: Optional[str] = None):
    def decorate(target):
        if not callable(target):
            raise TypeError("装饰不可调用对象")
        return _FunctionTool(
              func=target,
              name=name,
              description=description
          )

    if func is None:
        return decorate
    if not callable(func):
        raise TypeError(f"tool() 只能装饰可调用对象，收到 {type(func).__name__}")
    return decorate(func)



































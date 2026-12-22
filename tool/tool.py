import asyncio
import json
from abc import ABC, abstractmethod
from copy import deepcopy

from typing import Any, Optional, Dict, List

from pydantic import BaseModel

from .toolresponse import ToolResponse


class ToolParameter(BaseModel):
    """工具参数定义"""

    name: str
    type: str
    description: str
    required: bool = True
    default: Any = None
    json_schema: Optional[Dict[str, Any]] = None



class Tool(ABC):
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    @abstractmethod
    def run(self, parameters: Dict[str, Any]) -> ToolResponse:
        """执行工具，返回 ToolResponse 对象

                使用便捷方法创建响应：
                - ToolResponse.success(text="...", data={...})
                - ToolResponse.partial(text="...", data={...})
                - ToolResponse.error(code="NOT_FOUND", message="...")

                Args:
                    parameters: 工具参数字典

                Returns:
                    ToolResponse: 标准化的工具响应对象
                """
        pass

    @abstractmethod
    def get_parameters(self) -> List[ToolParameter]:
        """获取工具参数定义"""
        pass

    async def arun(self, parameters: Dict[str, Any]) -> ToolResponse:
        """异步执行工具

                默认实现：在线程池中运行同步 run() 方法
                子类可以重写此方法实现真正的异步执行

                Args:
                    parameters: 工具参数字典

                Returns:
                    ToolResponse: 标准化的工具响应对象
                """
        return await asyncio.to_thread(self.run, parameters)

    def to_openai_schema(self) -> Dict[str, Any]:
        parameters = self.get_parameters()
        properties = {}
        required: List[str] = []
        for param in parameters:
            if param.json_schema is not None:
                prop = deepcopy(param.json_schema)
                if param.description and "description" not in prop:
                    prop["description"] = param.description
            else:
                prop = {"type": param.type}
                if param.description:
                    prop["description"] = param.description
                if param.type == "array":
                    prop["items"] = {"type": "string"}

            # 如果是数组类型，添加 items 定义
            if param.type == "array" and param.json_schema is None:
                prop["items"] = {"type": "string"}  # 默认字符串数组

            if param.name in properties:
                raise ValueError(f"工具 {self.name} 包含重复参数 {param.name}")
            json.dumps(prop, allow_nan=False)
            properties[param.name] = prop

            # 收集必需参数
            if param.required:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }









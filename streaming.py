from typing import Literal

from pydantic import BaseModel


class AgentStreamEvent(BaseModel):
    type: Literal["content", "tool_start", "tool_result", "final"]
    content: str = ""
    tool_call_id: str | None = None
    tool_name: str | None = None
    tool_status: str | None = None

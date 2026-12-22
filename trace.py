from pydantic import BaseModel


class ToolExecutionTrace(BaseModel):
    tool_call_id: str
    tool_name: str
    raw_arguments: str
    parsed_arguments: dict | None
    status: str
    result_text: str
    duration_ms: float
    error: str | None




class AgentStepTrace(BaseModel):
    step: int
    assistant_content: str | None
    tool_calls: list[ToolExecutionTrace]
    model_duration_ms: float




class AgentTrace(BaseModel):
    session_id: str
    agent_name: str
    user_input: str
    steps: list[AgentStepTrace]
    final_answer: str | None
    success: bool
    error: str | None
    started_at: str
    finished_at: str | None

class AgentResult(BaseModel):
    answer: str
    trace: AgentTrace

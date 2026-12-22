import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    llm_base_url: str | None
    llm_model: str
    llm_api_key: str = field(repr=False)
    max_agent_steps: int = 6
    max_context_messages: int = 20
    max_context_chars: int = 12000
    max_tool_output_chars: int = 4000
    request_timeout_seconds: int = 60
    llm_temperature: float = 0.0
    max_retries: int = 1


def load_settings():
    llm_api_key = os.getenv("LLM_API_KEY", "")
    if (llm_api_key.strip() == ""):
        raise ConfigError("未配置 LLM_API_KEY，请检查 .env")
    llm_model = os.getenv("LLM_MODEL", "")
    if (llm_model.strip() == ""):
        raise ConfigError("未配置模型，请检查 .env")
    llm_base_url = os.getenv("LLM_BASE_URL", "")
    if (llm_base_url.strip() == ""):
        llm_base_url = None

    return Settings(
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        max_agent_steps=_read_int("MAX_AGENT_STEPS", Settings.max_agent_steps, 1, 20),
        max_context_messages=_read_int("MAX_CONTEXT_MESSAGES", Settings.max_context_messages, 1, 200),
        max_context_chars=_read_int("MAX_CONTEXT_CHARS", Settings.max_context_chars, 500, 200000),
        max_tool_output_chars=_read_int("MAX_TOOL_OUTPUT_CHARS", Settings.max_tool_output_chars, 100, 100000),
        request_timeout_seconds=_read_int("REQUEST_TIMEOUT_SECONDS", Settings.request_timeout_seconds, 5, 600),
        llm_temperature=_read_float("LLM_TEMPERATURE", Settings.llm_temperature, 0.0, 2.0),
        max_retries=_read_int("MAX_RETRIES", Settings.max_retries, 0, 5),
    )


def _read_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default  # 没配就用类里的默认值
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是整数，当前值为 {raw!r}") from exc
    return max(minimum, min(maximum, value))


def _read_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} 必须是数字，当前值为 {raw!r}") from exc
    return max(minimum, min(maximum, value))

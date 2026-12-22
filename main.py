import argparse
import datetime

from agent import Agent, AgentRunError
from config import ConfigError, load_settings
from llm import LLM, LLMError
from tool import tool


@tool
def time() -> str:
    """返回当前本地时间。"""
    return datetime.datetime.now().isoformat(timespec="seconds")


@tool
def add(x: int, y: int) -> int:
    """计算两个整数之和。"""
    return x + y


def build_agent() -> Agent:
    settings = load_settings()
    llm = LLM(settings)
    return Agent(model=llm, name="assistant", tools=[time, add])


def run_turn(
    agent: Agent,
    session_id: str,
    user_input: str,
    show_trace: bool,
) -> bool:
    try:
        result = agent.run_with_trace(session_id, user_input)
    except AgentRunError as exc:
        print(f"执行失败：{exc}")
        if show_trace:
            print(exc.trace.model_dump_json(indent=2))
        return False
    except (TypeError, ValueError) as exc:
        print(f"输入错误：{exc}")
        return False

    print(result.answer)
    if show_trace:
        print(result.trace.model_dump_json(indent=2))
    return True


def run_stream_turn(
    agent: Agent,
    session_id: str,
    user_input: str,
) -> bool:
    printed = False

    try:
        for event in agent.stream(session_id, user_input):
            if event.type == "content":
                print(event.content, end="", flush=True)
                printed = True
                continue

            if event.type == "final":
                if printed:
                    print()
                elif event.content:
                    print(event.content)
                return True
    except (LLMError, TypeError, ValueError) as exc:
        if printed:
            print()
        print(f"执行失败：{exc}")
        return False

    if printed:
        print()
    print("执行失败：流式响应未返回最终事件")
    return False


def interactive_loop(
    agent: Agent,
    session_id: str,
    show_trace: bool,
    stream: bool,
) -> None:
    print("输入 exit 或 quit 退出。")

    while True:
        try:
            user_input = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        if stream:
            run_stream_turn(agent, session_id, user_input)
        else:
            run_turn(agent, session_id, user_input, show_trace)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="运行 Hello Agent 单轮请求或交互式对话。"
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--trace",
        action="store_true",
        help="输出本轮 Agent 执行轨迹。",
    )
    output_group.add_argument(
        "--stream",
        action="store_true",
        help="启用流式输出。",
    )
    parser.add_argument(
        "--session",
        default="default",
        help="会话 ID，默认使用 default。",
    )
    parser.add_argument(
        "message",
        nargs="*",
        help="单轮用户消息；省略时进入交互模式。",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        agent = build_agent()
    except (ConfigError, TypeError, ValueError) as exc:
        print(f"启动失败：{exc}")
        return 1

    user_input = " ".join(args.message).strip()
    if user_input:
        if args.stream:
            return 0 if run_stream_turn(
                agent,
                args.session,
                user_input,
            ) else 1
        return 0 if run_turn(
            agent,
            args.session,
            user_input,
            args.trace,
        ) else 1

    interactive_loop(agent, args.session, args.trace, args.stream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

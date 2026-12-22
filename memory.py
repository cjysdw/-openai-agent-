from message import Message


class Memory:
    def __init__(self, max_messages: int = 20, max_chars: int = 12000, max_tool_output_chars: int = 4000):
        self.max_messages = max_messages
        self.max_chars = max_chars
        self.max_tool_output_chars = max_tool_output_chars
        if (max_messages < 1):
            raise ValueError("max_messages cannot be negative")
        self._sessions: dict[str, list[Message]] = {}

    def append(self, session_id: str, message: Message) -> None:
        self._sessions.setdefault(session_id, []).append(message)

    def get_messages(self, session_id: str) -> list[Message]:
        messages = [m.__deepcopy__() for m in self._sessions.get(session_id, [])]
        return messages

    def get_context(self, session_id: str) -> list[Message]:
        messages = self.get_messages(session_id)  # 已经是深拷贝副本

        for message in messages:  # 1. 截断工具结果
            if message.role != "tool":
                continue
            content = message.content or ""
            if len(content) > self.max_tool_output_chars:
                message.content = (
                        content[: self.max_tool_output_chars] + "\n[tool output truncated]"
                )

        picked: list[Message] = []  # 2. 从最新往前累积
        total = 0
        for message in reversed(messages):
            size = len(message.content or "")
            if picked and (
                    len(picked) >= self.max_messages or total + size > self.max_chars
            ):
                break
            picked.append(message)
            total += size
        picked.reverse()  # 3. 恢复时间顺序

        while picked and picked[0].role == "tool":  # 4. 剔除孤立 tool
            picked.pop(0)
        return picked

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

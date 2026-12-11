"""大模型调用模块：把中文指令解析成 6x6 栅格目标坐标。

支持两种后端：
- deepseek：用 langchain_deepseek.ChatDeepSeek 调真实 DeepSeek（需要 DEEPSEEK_API_KEY）；
- mock：不联网的关键词解析，保证没有 API Key 也能完整仿真。

实现要点：
- few-shot：用 FewShotChatMessagePromptTemplate 内置示例，教模型输出固定 JSON；
- 多轮上下文：ConversationMemory 维护历史消息、上一轮成功目标和当前任务状态，
  通过 MessagesPlaceholder 注入提示词，支持“再往右一格”“回到刚才那里”这类指令；
- 结构化输出：只接受 {"action","target_x","target_y","reply","confidence"}，
  自动剥离 Markdown 代码块和多余文字，字段类型、坐标范围全部校验；
- 异常处理：网络异常、超时、服务端 5xx/429 自动重试；输出格式错误会带着
  纠正提示重新问模型；API Key 无效等致命错误不重试并给出明确中文原因。
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any

GRID_SIZE = 6
ACTIONS = ("navigate", "clarify", "stop", "reject")
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com"

try:  # openai 是 langchain-deepseek 的传递依赖，仅用于异常分类
    import openai as _openai
except ImportError:  # pragma: no cover
    _openai = None


class LLMError(Exception):
    """大模型相关错误基类。"""


class LLMUnavailableError(LLMError):
    """网络异常、请求超时、服务端错误等，重试后仍不可用。"""


class LLMAuthError(LLMError):
    """API Key 无效、无权限、余额不足等致命配置错误。"""


class LLMOutputError(LLMError):
    """模型返回的内容不是合法 JSON，或字段不满足要求。"""


class LLMTransientError(LLMError):
    """内部使用：可以重试的临时错误。"""


_JSON_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_ACTION_ALIASES = {
    "navigate": "navigate",
    "move": "navigate",
    "go": "navigate",
    "goto": "navigate",
    "导航": "navigate",
    "移动": "navigate",
    "前往": "navigate",
    "去": "navigate",
    "clarify": "clarify",
    "ask": "clarify",
    "question": "clarify",
    "追问": "clarify",
    "澄清": "clarify",
    "stop": "stop",
    "cancel": "stop",
    "停止": "stop",
    "取消": "stop",
    "reject": "reject",
    "unknown": "reject",
    "refuse": "reject",
    "拒绝": "reject",
    "无法": "reject",
}


def _iter_json_candidates(text: str) -> list[str]:
    """从任意文本里找出所有括号配平的 {...} 片段。"""
    candidates: list[str] = []
    start = -1
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if start < 0:
            if char == "{":
                start = index
                depth = 1
                in_string = False
                escaped = False
            continue
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidates.append(text[start : index + 1])
                start = -1
    return candidates


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出里提取第一个合法 JSON 对象，兼容 Markdown 代码块和前后废话。"""
    if not isinstance(text, str) or not text.strip():
        raise LLMOutputError("模型返回内容为空")
    candidates: list[str] = []
    for match in _JSON_FENCE_RE.finditer(text):
        candidates.append(match.group(1).strip())
    candidates.append(text.strip())
    for candidate in candidates:
        for raw in _iter_json_candidates(candidate):
            try:
                obj = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if isinstance(obj, dict):
                return obj
    raise LLMOutputError("模型输出里没有找到合法 JSON 对象：%r" % text[:200])


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
        return int(value.strip())
    return None


def _to_confidence(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        return 0.5
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.5
    return max(0.0, min(1.0, number))


def _default_reply(action: str, target_x: int | None, target_y: int | None) -> str:
    if action == "navigate":
        return "好的，去坐标 (%s, %s)。" % (target_x, target_y)
    if action == "clarify":
        return "我没听清具体位置，能再说一下要去哪里吗？比如“右下角”或“坐标(3,2)”。"
    if action == "stop":
        return "好的，已停止当前任务。"
    return "这个要求我没法执行，可以换成移动指令，比如“去右下角”。"


@dataclass(frozen=True)
class Decision:
    """一次大模型解析的结构化结果。"""

    action: str
    target_x: int | None
    target_y: int | None
    reply: str
    confidence: float = 0.5
    provider: str = "mock"
    attempts: int = 1
    raw: str = ""

    @property
    def has_target(self) -> bool:
        return self.target_x is not None and self.target_y is not None

    def to_payload(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "target_x": self.target_x,
            "target_y": self.target_y,
            "reply": self.reply,
            "confidence": round(self.confidence, 3),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_payload(), ensure_ascii=False)


def parse_decision(raw: str, provider: str = "mock", attempts: int = 1) -> Decision:
    """把模型原始输出严格解析成 Decision，任何不合法都抛 LLMOutputError。"""
    obj = extract_json_object(raw)
    action_raw = obj.get("action")
    target_x_raw = obj.get("target_x")
    target_y_raw = obj.get("target_y")

    if action_raw is None:
        # 兼容最简格式 {"target_x": 5, "target_y": 5}
        action_raw = "navigate" if target_x_raw is not None and target_y_raw is not None else "clarify"
    if not isinstance(action_raw, str) or not action_raw.strip():
        raise LLMOutputError("action 字段不是非空字符串：%r" % (action_raw,))
    action = _ACTION_ALIASES.get(action_raw.strip().lower())
    if action is None:
        raise LLMOutputError("action 字段不合法：%r" % (action_raw,))

    confidence = _to_confidence(obj.get("confidence"))

    if action == "navigate":
        target_x = _as_int(target_x_raw)
        target_y = _as_int(target_y_raw)
        if target_x is None or target_y is None:
            raise LLMOutputError("action=navigate 但 target_x/target_y 不是整数：%r/%r" % (target_x_raw, target_y_raw))
        if target_x == -1 and target_y == -1:
            return Decision(
                action="clarify",
                target_x=None,
                target_y=None,
                reply="我还不确定具体要去哪个位置，能说得再具体一点吗？",
                confidence=min(confidence, 0.3),
                provider=provider,
                attempts=attempts,
                raw=raw,
            )
        if not (0 <= target_x < GRID_SIZE and 0 <= target_y < GRID_SIZE):
            raise LLMOutputError(
                "坐标越界：(%d, %d)，必须都在 0 到 %d 之间" % (target_x, target_y, GRID_SIZE - 1)
            )
        reply = _clean_reply(obj.get("reply"), action, target_x, target_y)
        return Decision(action, target_x, target_y, reply, confidence, provider, attempts, raw)

    reply = _clean_reply(obj.get("reply"), action, None, None)
    return Decision(action, None, None, reply, confidence, provider, attempts, raw)


def _clean_reply(value: Any, action: str, target_x: int | None, target_y: int | None) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return _default_reply(action, target_x, target_y)


# ============================ 提示词（few-shot） ============================

SYSTEM_PROMPT = (
    "你是桌面仿真小车的大脑，负责把用户的中文自然语言指令解析成 6x6 栅格里的目标坐标。\n"
    "坐标约定：左上角是 (0,0)，x 向下表示行，y 向右表示列，x 和 y 都只能在 0 到 5 之间，右下角是 (5,5)。\n"
    "只输出一个 JSON 对象，不要输出 Markdown 代码块、解释或任何多余文字。JSON 必须包含这些字段：\n"
    "action：navigate 表示要去某个格子；clarify 表示信息不足需要向用户追问；stop 表示停止或取消；reject 表示无法执行。\n"
    "target_x、target_y：action 为 navigate 时必须是 0 到 5 的整数，其他 action 用 null。\n"
    "reply：给用户看的一句中文回复。\n"
    "confidence：0 到 1 之间的小数，表示你对坐标的把握。\n"
    "规则：\n"
    "1. 用户没说清位置、或者目标存在歧义时，用 clarify 追问，不要瞎猜。\n"
    "2. 要结合历史对话理解“再往右一格”“刚才那里”“回到上一个目标”等相对指令，基于上一轮目标坐标计算。\n"
    "3. 目标越界、明显到不了、或者和移动无关的请求，用 reject 或 clarify，不要编造坐标。\n"
    "4. 如果用户只是打招呼或闲聊，也用 reject，并礼貌说明你只负责把指令转成目标坐标。\n"
)

FEW_SHOT_EXAMPLES: list[dict[str, str]] = [
    {
        "instruction": "去迷宫右下角",
        "output": '{"action":"navigate","target_x":5,"target_y":5,"reply":"好的，去右下角。","confidence":0.95}',
    },
    {
        "instruction": "回到起点",
        "output": '{"action":"navigate","target_x":0,"target_y":0,"reply":"好的，回起点。","confidence":0.98}',
    },
    {
        "instruction": "走到坐标(3,2)",
        "output": '{"action":"navigate","target_x":3,"target_y":2,"reply":"好的，去坐标(3,2)。","confidence":0.99}',
    },
    {
        "instruction": "去正中间",
        "output": '{"action":"navigate","target_x":2,"target_y":2,"reply":"好的，去中间位置。","confidence":0.9}',
    },
    {
        "instruction": "去那边",
        "output": '{"action":"clarify","target_x":null,"target_y":null,"reply":"你说的“那边”是哪个方向？可以说右下角，或者坐标(3,2)这样的位置。","confidence":0.2}',
    },
    {
        "instruction": "停一下",
        "output": '{"action":"stop","target_x":null,"target_y":null,"reply":"好的，已停止。","confidence":0.99}',
    },
]


def build_prompt():
    """构建 ChatPromptTemplate：系统规则 + 当前任务状态 + few-shot + 历史 + 本轮指令。"""
    try:
        from langchain_core.messages import AIMessage, HumanMessage
        from langchain_core.prompts import (
            ChatPromptTemplate,
            FewShotChatMessagePromptTemplate,
            MessagesPlaceholder,
        )
    except ImportError as exc:  # pragma: no cover
        raise LLMUnavailableError(
            "缺少 langchain 依赖，请先执行：pip install -U langchain-deepseek langchain-core"
        ) from exc

    example_prompt = ChatPromptTemplate.from_messages(
        [
            HumanMessage(content="{instruction}"),
            AIMessage(content="{output}"),
        ]
    )
    few_shot_prompt = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt,
        examples=FEW_SHOT_EXAMPLES,
    )
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("system", "当前任务状态：{task_context}"),
            few_shot_prompt,
            MessagesPlaceholder(variable_name="history"),
            ("human", "{instruction}"),
        ]
    )


# ============================ 多轮会话记忆 ============================


class ConversationMemory:
    """维护多轮对话上下文和当前任务状态。"""

    def __init__(self, max_messages: int = 12) -> None:
        self.max_messages = max(2, int(max_messages))
        self._messages: list[tuple[str, str]] = []
        self.last_target: tuple[int, int] | None = None
        self.task_state = "idle"
        self.last_action = ""
        self.turn_count = 0

    @property
    def messages(self) -> list[tuple[str, str]]:
        return list(self._messages)

    def add_user(self, text: str) -> None:
        self._append("human", str(text))

    def add_ai(self, text: str) -> None:
        self._append("ai", str(text))
        self.turn_count += 1

    def add_turn(self, instruction: str, ai_text: str) -> None:
        self.add_user(instruction)
        self.add_ai(ai_text)

    def _append(self, role: str, text: str) -> None:
        self._messages.append((role, text))
        while len(self._messages) > self.max_messages or (
            self._messages and self._messages[0][0] != "human"
        ):
            self._messages.pop(0)

    def as_langchain_messages(self):
        try:
            from langchain_core.messages import AIMessage, HumanMessage
        except ImportError as exc:  # pragma: no cover
            raise LLMUnavailableError(
                "缺少 langchain-core 依赖，请先执行：pip install -U langchain-core"
            ) from exc
        return [
            HumanMessage(content=text) if role == "human" else AIMessage(content=text)
            for role, text in self._messages
        ]

    def set_target(self, x: int, y: int) -> None:
        self.last_target = (int(x), int(y))

    def set_task_state(self, state: str) -> None:
        self.task_state = str(state)

    def set_last_action(self, action: str) -> None:
        self.last_action = str(action)

    def task_context(self) -> str:
        parts: list[str] = []
        if self.last_target is not None:
            parts.append("上一轮成功规划的目标坐标是 (%d, %d)" % self.last_target)
        else:
            parts.append("目前还没有成功规划过目标")
        parts.append("当前任务状态是 %s" % self.task_state)
        if self.last_action:
            parts.append("上一轮动作是 %s" % self.last_action)
        parts.append("已经进行了 %d 轮对话" % self.turn_count)
        return "；".join(parts) + "。"

    def reset(self) -> None:
        self._messages.clear()
        self.last_target = None
        self.task_state = "idle"
        self.last_action = ""
        self.turn_count = 0


# ============================ Mock 大模型 ============================

_MOCK_CORNERS = (
    ("右下角", (5, 5)),
    ("右下", (5, 5)),
    ("右上角", (0, 5)),
    ("右上", (0, 5)),
    ("左下角", (5, 0)),
    ("左下", (5, 0)),
    ("左上角", (0, 0)),
    ("左上", (0, 0)),
)
_MOCK_CENTERS = (
    ("正中央", (2, 2)),
    ("正中间", (2, 2)),
    ("中心", (2, 2)),
    ("中间", (2, 2)),
    ("中央", (2, 2)),
)
_MOCK_STOP_WORDS = ("停止", "停下", "停一下", "别动", "取消", "算了", "不用了", "结束任务", "暂停")
_MOCK_LAST_WORDS = ("刚才", "上一个", "原路", "回去", "原来那", "刚才那里")
_RELATIVE_DIRECTIONS = {
    "右": (0, 1),
    "左": (0, -1),
    "上": (-1, 0),
    "下": (1, 0),
    "前": (1, 0),
    "后": (-1, 0),
}
_CN_NUMBERS = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
}
_COORD_PATTERNS = (
    re.compile(r"[（(]\s*(\d+)\s*[，,、\s]\s*(\d+)\s*[)）]"),
    re.compile(r"(?:坐标|位置|格子)\s*(?:是|为|在)?\s*[（(]?\s*(\d+)\s*[，,、\s]\s*(\d+)\s*[)）]?"),
    re.compile(r"[xX]\s*[=:：]\s*(\d+)\s*[，,;；\s]+\s*[yY]\s*[=:：]\s*(\d+)"),
    re.compile(r"(?:去|到|走到|移动到|前往)\s*[（(]?\s*(\d+)\s*[，,]\s*(\d+)\s*[)）]?"),
)
_RELATIVE_VERB_RE = re.compile(r"(往|向|朝|再|移动|走|挪|偏|退|前进|后退)")
_RELATIVE_RE = re.compile(
    r"(右|左|上|下|前|后)(?:边|面|方)?\s*(?:移动|走|挪|偏|退|前进|后退)?\s*([一二两三四五六1-6])?\s*(?:格|步)?"
)


def _mock_json(
    action: str,
    target_x: int | None,
    target_y: int | None,
    reply: str,
    confidence: float,
) -> str:
    return json.dumps(
        {
            "action": action,
            "target_x": target_x,
            "target_y": target_y,
            "reply": reply,
            "confidence": confidence,
        },
        ensure_ascii=False,
    )


def _match_coordinate(text: str) -> tuple[int, int] | None:
    for pattern in _COORD_PATTERNS:
        match = pattern.search(text)
        if match:
            return int(match.group(1)), int(match.group(2))
    return None


def _match_relative(text: str) -> tuple[str, int] | None:
    if not _RELATIVE_VERB_RE.search(text):
        return None
    match = _RELATIVE_RE.search(text)
    if not match:
        return None
    direction = match.group(1)
    steps_raw = match.group(2)
    steps = _CN_NUMBERS.get(steps_raw, 1) if steps_raw else 1
    return direction, steps


def mock_decide(instruction: str, memory: ConversationMemory) -> str:
    """不调用大模型的本地规则解析，返回和真实模型同样格式的 JSON 字符串。"""
    text = (instruction or "").strip()
    if not text:
        return _mock_json("clarify", None, None, "你还没有输入指令，请告诉我要去哪里。", 0.1)

    if any(word in text for word in _MOCK_STOP_WORDS):
        return _mock_json("stop", None, None, "好的，已停止当前任务。", 0.95)

    coordinate = _match_coordinate(text)
    if coordinate is not None:
        target_x, target_y = coordinate
        if not (0 <= target_x < GRID_SIZE and 0 <= target_y < GRID_SIZE):
            return _mock_json(
                "clarify",
                None,
                None,
                "坐标 (%d, %d) 超出 0 到 %d 的范围，请重新给一个目标。"
                % (target_x, target_y, GRID_SIZE - 1),
                0.3,
            )
        return _mock_json(
            "navigate",
            target_x,
            target_y,
            "好的，去坐标 (%d, %d)。" % (target_x, target_y),
            0.98,
        )

    if "起点" in text or "原点" in text:
        return _mock_json("navigate", 0, 0, "好的，回起点。", 0.95)
    if "终点" in text:
        return _mock_json("navigate", 5, 5, "好的，去终点。", 0.9)

    for word, (target_x, target_y) in _MOCK_CORNERS:
        if word in text:
            return _mock_json(
                "navigate",
                target_x,
                target_y,
                "好的，去 %s (x=%d, y=%d)。" % (word, target_x, target_y),
                0.92,
            )
    for word, (target_x, target_y) in _MOCK_CENTERS:
        if word in text:
            return _mock_json(
                "navigate",
                target_x,
                target_y,
                "好的，去 %s (x=%d, y=%d)。" % (word, target_x, target_y),
                0.85,
            )

    if any(word in text for word in _MOCK_LAST_WORDS):
        if memory.last_target is not None:
            target_x, target_y = memory.last_target
            return _mock_json(
                "navigate",
                target_x,
                target_y,
                "好的，回到上一个目标 (%d, %d)。" % (target_x, target_y),
                0.9,
            )
        return _mock_json("clarify", None, None, "我还没有上一个目标位置，请先告诉我要去哪里。", 0.3)

    relative = _match_relative(text)
    if relative is not None:
        direction, steps = relative
        if memory.last_target is None:
            return _mock_json(
                "clarify",
                None,
                None,
                "我还没有上一轮目标位置，先告诉我要去哪个格子，再让我相对移动。",
                0.3,
            )
        delta_x, delta_y = _RELATIVE_DIRECTIONS[direction]
        target_x = memory.last_target[0] + delta_x * steps
        target_y = memory.last_target[1] + delta_y * steps
        if not (0 <= target_x < GRID_SIZE and 0 <= target_y < GRID_SIZE):
            return _mock_json(
                "clarify",
                None,
                None,
                "从上一个目标往%s移动 %d 格会超出 0 到 %d 的范围，请直接说要去的格子。"
                % (direction, steps, GRID_SIZE - 1),
                0.4,
            )
        return _mock_json(
            "navigate",
            target_x,
            target_y,
            "好的，从上一个目标往%s移动 %d 格，目标 (%d, %d)。"
            % (direction, steps, target_x, target_y),
            0.86,
        )

    if any(word in text for word in ("去", "到", "走", "移动", "前往", "导航")):
        return _mock_json(
            "clarify",
            None,
            None,
            "我没听清具体要去哪个位置，可以说“右下角”或“坐标(3,2)”这样的目标。",
            0.3,
        )
    return _mock_json(
        "reject",
        None,
        None,
        "我只负责把移动指令解析成 6x6 栅格里的目标坐标，换个和移动有关的说法试试？",
        0.5,
    )


# ============================ 真实大模型调用 ============================


def _classify_api_exception(exc: BaseException) -> tuple[str, bool]:
    """返回 (类别, 是否可重试)。类别为 auth / transient / fatal。"""
    if _openai is not None:
        if isinstance(exc, (_openai.AuthenticationError, _openai.PermissionDeniedError)):
            return "auth", False
        if isinstance(exc, (_openai.APITimeoutError, _openai.APIConnectionError, _openai.RateLimitError)):
            return "transient", True
        if isinstance(exc, _openai.APIStatusError):
            status = getattr(exc, "status_code", 0) or 0
            if status in (408, 409, 429) or status >= 500:
                return "transient", True
            return "fatal", False
        if isinstance(exc, _openai.APIError):
            return "transient", True
    if isinstance(exc, (TimeoutError, ConnectionError, ConnectionResetError, BrokenPipeError)):
        return "transient", True
    text = str(exc).lower()
    transient_keywords = (
        "timeout",
        "timed out",
        "temporarily",
        "connection reset",
        "connection aborted",
        "remote end closed",
        "server error",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
    )
    if any(keyword in text for keyword in transient_keywords):
        return "transient", True
    return "fatal", False


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _shorten(text: str, limit: int = 1500) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "…(%d 字符)" % len(text)


class LLMClient:
    """统一的大模型客户端：openai 兼容的 DeepSeek + 本地 Mock。"""

    def __init__(
        self,
        logger,
        mock: bool | None = None,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout: float = 30.0,
        api_retries: int = 2,
        parse_retries: int = 2,
    ) -> None:
        self.logger = logger
        self.model_name = model_name or os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL
        self._api_key = (api_key or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        self._base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL") or "").strip() or DEFAULT_BASE_URL
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.api_retries = max(0, int(api_retries))
        self.parse_retries = max(1, int(parse_retries))
        self._model = None
        self._prompt = None

        if mock is None:
            mock = not bool(self._api_key)
            if mock:
                self.logger.debug("没有检测到 DEEPSEEK_API_KEY，自动使用 Mock 大模型（离线仿真）")
        self.mock = bool(mock) or not bool(self._api_key)
        if self.mock and mock is False:
            self.logger.warning(
                "没有找到 DEEPSEEK_API_KEY，自动降级为 Mock 大模型（可设置环境变量后重试）"
            )

    @property
    def provider(self) -> str:
        return "mock" if self.mock else "deepseek"

    def _get_model(self):
        if self._model is not None:
            return self._model
        try:
            from langchain_deepseek import ChatDeepSeek
        except ImportError as exc:
            raise LLMUnavailableError(
                "缺少 langchain-deepseek 依赖，请先执行：pip install -U langchain-deepseek langchain-core"
            ) from exc
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "api_key": self._api_key,
            "timeout": self.timeout,
            "max_retries": 0,
        }
        if self._base_url:
            kwargs["base_url"] = self._base_url
        try:
            self._model = ChatDeepSeek(**kwargs)
        except Exception as exc:  # noqa: BLE001 - 初始化失败统一转成可读错误
            raise LLMUnavailableError("初始化 DeepSeek 客户端失败：%s: %s" % (type(exc).__name__, exc)) from exc
        self.logger.debug(
            "DeepSeek 客户端已初始化 model=%s base_url=%s timeout=%.1fs",
            self.model_name,
            self._base_url,
            self.timeout,
        )
        return self._model

    def decide(self, instruction: str, memory: ConversationMemory) -> Decision:
        """一轮完整决策：调用模型 + 解析 + 格式错误自动纠正重问。"""
        attempts = self.parse_retries if not self.mock else 1
        repair_hint = ""
        last_error: Exception | None = None
        for parse_attempt in range(1, attempts + 1):
            self.logger.debug(
                "大模型调用开始 provider=%s model=%s 第 %d/%d 次，历史消息 %d 条，指令=%r",
                self.provider,
                self.model_name,
                parse_attempt,
                attempts,
                len(memory.messages),
                instruction,
            )
            try:
                raw = self._invoke_with_retries(instruction, memory, repair_hint)
                decision = parse_decision(raw, provider=self.provider, attempts=parse_attempt)
            except LLMOutputError as exc:
                last_error = exc
                self.logger.warning(
                    "大模型输出格式不合法（第 %d/%d 次）：%s", parse_attempt, attempts, exc
                )
                repair_hint = str(exc)
                if parse_attempt >= attempts:
                    break
                continue
            self.logger.debug(
                "大模型解析结果 action=%s target=(%s,%s) confidence=%.2f reply=%r",
                decision.action,
                decision.target_x,
                decision.target_y,
                decision.confidence,
                decision.reply,
            )
            return decision
        raise LLMOutputError(
            "模型连续 %d 次输出格式不合法：%s" % (attempts, last_error)
        ) from last_error

    def _invoke_with_retries(self, instruction: str, memory: ConversationMemory, repair_hint: str) -> str:
        attempts = 1 if self.mock else self.api_retries + 1
        for api_attempt in range(1, attempts + 1):
            try:
                return self._invoke(instruction, memory, repair_hint)
            except LLMTransientError as exc:
                if api_attempt >= attempts:
                    raise LLMUnavailableError(
                        "调用大模型失败（已重试 %d 次）：%s" % (attempts - 1, exc)
                    ) from exc
                delay = min(2.0, 0.5 * (2 ** (api_attempt - 1)))
                self.logger.warning(
                    "大模型调用出现临时错误（第 %d/%d 次）：%s，%.1f 秒后重试",
                    api_attempt,
                    attempts,
                    exc,
                    delay,
                )
                time.sleep(delay)
        raise LLMUnavailableError("调用大模型失败")  # pragma: no cover

    def _invoke(self, instruction: str, memory: ConversationMemory, repair_hint: str) -> str:
        if self.mock:
            raw = mock_decide(instruction, memory)
            self.logger.debug("Mock 大模型输出：%s", _shorten(raw))
            return raw

        model = self._get_model()
        messages = self._build_messages(instruction, memory, repair_hint)
        started = time.monotonic()
        try:
            response = model.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - 按类别转换异常
            category, retryable = _classify_api_exception(exc)
            self.logger.debug("大模型调用异常（%s）：%s", category, exc)
            if category == "auth":
                raise LLMAuthError(
                    "DeepSeek API Key 无效或没有权限，请检查环境变量 DEEPSEEK_API_KEY。"
                ) from exc
            if retryable:
                raise LLMTransientError("%s: %s" % (type(exc).__name__, exc)) from exc
            raise LLMUnavailableError(
                "调用 DeepSeek 失败：%s: %s" % (type(exc).__name__, exc)
            ) from exc

        elapsed = time.monotonic() - started
        content = _content_to_text(getattr(response, "content", ""))
        self.logger.debug("DeepSeek 返回（%.0f ms）：%s", elapsed * 1000, _shorten(content))
        if not content.strip():
            raise LLMOutputError("DeepSeek 返回了空内容")
        return content

    def _build_messages(self, instruction: str, memory: ConversationMemory, repair_hint: str):
        if self._prompt is None:
            self._prompt = build_prompt()
        if repair_hint:
            instruction = (
                instruction
                + "\n\n（上一次输出不合法：%s。请重新只输出一个符合要求的 JSON 对象。）" % repair_hint
            )
        values = {
            "task_context": memory.task_context(),
            "history": memory.as_langchain_messages(),
            "instruction": instruction,
        }
        try:
            return self._prompt.invoke(values).to_messages()
        except Exception as exc:  # noqa: BLE001
            raise LLMUnavailableError("构建提示词失败：%s: %s" % (type(exc).__name__, exc)) from exc
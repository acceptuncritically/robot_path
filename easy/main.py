"""easy 版小车大脑端主程序：自然语言 -> 6x6 目标坐标 -> C 端 A* 寻路。

四个文件的分工：
- main.py         主流程：交互式多轮对话、任务状态机、中文反馈、命令行、离线自检
- llm_client.py   大模型：DeepSeek + Mock、few-shot、多轮上下文、JSON 校验、超时重试
- tcp_client.py   通信：按 C 端 tcp_server2.py 协议收发目标与路径，异常分类
- logger_setup.py 日志：DEBUG 最低级，控制台 / 文件 / TCP 三路输出

常用运行方式：
    python main.py                     # 交互式多轮对话（没有 API Key 自动用 Mock）
    python main.py --mock              # 强制 Mock 大模型
    python main.py --once "去迷宫右下角"
    python main.py --selftest          # 离线自检，不调用 DeepSeek、不连真实 C 端
    python logger_setup.py --serve --port 9100   # 另开窗口，接收 TCP 日志

环境变量：
    DEEPSEEK_API_KEY   DeepSeek 的 Key；没设置时自动切 Mock
    DEEPSEEK_MODEL     默认 deepseek-chat
    DEEPSEEK_BASE_URL  默认 https://api.deepseek.com
    EASY_C_HOST / EASY_C_PORT         C 端寻路服务地址，默认 127.0.0.1:9000
    EASY_LOG_DIR / EASY_LOG_TCP_PORT  日志目录 / TCP 日志端口，默认 easy/logs、9100
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from enum import Enum

from llm_client import (
    ConversationMemory,
    Decision,
    LLMAuthError,
    LLMClient,
    LLMError,
    LLMOutputError,
    LLMUnavailableError,
    mock_decide,
    parse_decision,
)
from logger_setup import DEFAULT_LOG_DIR, get_quiet_logger, setup_logging
from tcp_client import (
    PathPoint,
    PlannerReport,
    TcpConnectError,
    TcpError,
    TcpPlannerClient,
    TcpProtocolError,
    TcpResponseTimeout,
    TcpServerError,
    build_target_message,
    extract_json_object,
    validate_report,
)


class TaskStatus(str, Enum):
    IDLE = "idle"
    PARSING = "parsing"
    NEED_CLARIFY = "need_clarify"
    PLANNING = "planning"
    SUCCESS = "success"
    FAILED = "failed"
    STOPPED = "stopped"
    REJECTED = "rejected"


_STATUS_LABELS = {
    TaskStatus.IDLE: "空闲",
    TaskStatus.PARSING: "解析指令中",
    TaskStatus.NEED_CLARIFY: "等待用户补充信息",
    TaskStatus.PLANNING: "请求 C 端寻路中",
    TaskStatus.SUCCESS: "寻路成功",
    TaskStatus.FAILED: "任务失败",
    TaskStatus.STOPPED: "已停止",
    TaskStatus.REJECTED: "无法执行",
}


def status_label(status: TaskStatus) -> str:
    return _STATUS_LABELS.get(status, status.value)


@dataclass
class TaskState:
    """当前任务状态，便于多轮对话和日志排查。"""

    status: TaskStatus = TaskStatus.IDLE
    task_id: int = 0
    instruction: str = ""
    target_x: int | None = None
    target_y: int | None = None
    path: list[PathPoint] = field(default_factory=list)
    error: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0

    @property
    def duration_ms(self) -> float:
        if not self.started_at:
            return 0.0
        end = self.finished_at or time.time()
        return (end - self.started_at) * 1000


@dataclass
class AppConfig:
    host: str = "127.0.0.1"
    port: int = 9000
    connect_timeout: float = 3.0
    response_timeout: float = 8.0
    connect_retries: int = 1
    mock: bool = False
    model: str | None = None
    llm_timeout: float = 30.0
    llm_retries: int = 2
    parse_retries: int = 2
    temperature: float = 0.0


HELP_TEXT = """可用指令示例：
  去迷宫右下角              -> 目标 (5,5)
  走到坐标(3,2)             -> 目标 (3,2)
  回到起点                  -> 目标 (0,0)
  再往左一格                -> 在上一轮成功目标基础上做相对移动（多轮上下文）
  停一下                    -> 停止/取消当前任务
  去那边                    -> 信息不足，大模型会主动追问
命令：
  help / 帮助              查看本帮助
  state / 状态             查看当前任务状态和对话上下文
  reset / 重置             清空对话上下文和任务状态
  q / quit / 退出          退出程序
坐标约定：6x6 栅格，左上角是 (0,0)，x 向下表示行，y 向右表示列，范围 0~5。"""


def format_route(points: list[PathPoint]) -> str:
    if not points:
        return "C 端返回了空路径。"
    if len(points) == 1:
        return "已经在目标点 (%d,%d) 了。" % (points[0].x, points[0].y)
    route = "->".join("(%d,%d)" % (point.x, point.y) for point in points)
    return "已规划路线：%s，共 %d 步。" % (route, len(points) - 1)


class BrainApp:
    """把大模型、TCP 通信、记忆和任务状态串起来。"""

    def __init__(
        self,
        config: AppConfig,
        logger: logging.Logger,
        memory: ConversationMemory | None = None,
        llm: LLMClient | None = None,
        tcp: TcpPlannerClient | None = None,
    ) -> None:
        self.config = config
        self.logger = logger
        self.memory = memory or ConversationMemory()
        self.llm = llm or LLMClient(
            logger=logger,
            mock=True if config.mock else None,
            model_name=config.model,
            temperature=config.temperature,
            timeout=config.llm_timeout,
            api_retries=config.llm_retries,
            parse_retries=config.parse_retries,
        )
        self.tcp = tcp or TcpPlannerClient(
            host=config.host,
            port=config.port,
            connect_timeout=config.connect_timeout,
            response_timeout=config.response_timeout,
            connect_retries=config.connect_retries,
            logger=logger,
        )
        self.state = TaskState()

    # ------------------------------ 输出与状态 ------------------------------

    def say(self, text: str) -> None:
        self.logger.info("%s", text, extra={"event": "dialog"})

    def _transition(self, new_status: TaskStatus, reason: str = "") -> None:
        old_status = self.state.status
        self.state.status = new_status
        self.logger.debug(
            "任务状态 %s -> %s%s",
            old_status.value,
            new_status.value,
            ("（%s）" % reason) if reason else "",
            extra={
                "task_id": self.state.task_id,
                "status": new_status.value,
                "event": "state_transition",
            },
        )

    def describe_state(self) -> str:
        state = self.state
        lines = ["当前任务状态：%s（%s）" % (status_label(state.status), state.status.value)]
        if state.task_id:
            lines.append("任务编号：%d" % state.task_id)
        if state.instruction:
            lines.append("最近指令：%s" % state.instruction)
        if state.target_x is not None and state.target_y is not None:
            lines.append("最近目标：(%d, %d)" % (state.target_x, state.target_y))
        if state.path:
            lines.append("最近路径：%s" % "->".join("(%d,%d)" % (p.x, p.y) for p in state.path))
        if state.error:
            lines.append("最近错误：%s" % state.error)
        if state.started_at:
            lines.append("本任务耗时：%.0f ms" % state.duration_ms)
        if self.memory.last_target is not None:
            lines.append("上一轮成功目标：(%d, %d)" % self.memory.last_target)
        else:
            lines.append("上一轮成功目标：无")
        lines.append(
            "对话轮数：%d，历史消息：%d 条（最多 %d 条）"
            % (self.memory.turn_count, len(self.memory.messages), self.memory.max_messages)
        )
        return "\n".join(lines)

    def reset_context(self) -> None:
        self.memory.reset()
        self.state = TaskState()
        self.logger.debug("对话上下文和任务状态已清空", extra={"event": "reset_context"})
        self.say("对话上下文和任务状态已清空。")

    def print_help(self) -> None:
        self.say(HELP_TEXT)

    # ------------------------------ 主流程 ------------------------------

    def handle_instruction(self, instruction: str) -> TaskState:
        text = (instruction or "").strip()
        if not text:
            self.say("请输入一条指令。")
            return self.state

        self.state = TaskState(
            task_id=self.state.task_id + 1,
            instruction=text,
            started_at=time.time(),
        )
        self.logger.debug(
            "任务 #%d 开始，指令=%r",
            self.state.task_id,
            text,
            extra={"task_id": self.state.task_id, "event": "task_start"},
        )
        self._transition(TaskStatus.PARSING, "收到新指令")
        self.memory.add_user(text)
        self.memory.set_task_state("parsing")

        try:
            decision = self.llm.decide(text, self.memory)
        except LLMError as exc:
            self.logger.error(
                "大模型处理失败：%s: %s",
                type(exc).__name__,
                exc,
                exc_info=True,
                extra={"task_id": self.state.task_id, "event": "llm_error"},
            )
            feedback = self._feedback_for_llm_error(exc)
            self.state.error = feedback
            self.state.finished_at = time.time()
            self.memory.add_ai("（大模型解析失败：%s）" % type(exc).__name__)
            self.memory.set_task_state("failed")
            self._transition(TaskStatus.FAILED, "大模型异常")
            self.say(feedback)
            return self.state

        self.state.target_x = decision.target_x
        self.state.target_y = decision.target_y
        self.memory.set_last_action(decision.action)
        self.logger.debug(
            "模型决策：%s",
            decision.to_json(),
            extra={"task_id": self.state.task_id, "event": "decision"},
        )

        if decision.action == "clarify":
            self.state.finished_at = time.time()
            self.memory.add_ai(decision.to_json())
            self.memory.set_task_state("need_clarify")
            self._transition(TaskStatus.NEED_CLARIFY, "信息不足，等待用户补充")
            self.say(decision.reply)
            return self.state

        if decision.action == "stop":
            self.state.finished_at = time.time()
            self.memory.add_ai(decision.to_json())
            self.memory.set_task_state("stopped")
            self._transition(TaskStatus.STOPPED, "用户要求停止")
            self.say(decision.reply)
            return self.state

        if decision.action == "reject":
            self.state.finished_at = time.time()
            self.memory.add_ai(decision.to_json())
            self.memory.set_task_state("rejected")
            self._transition(TaskStatus.REJECTED, "模型认为无法执行")
            self.say(decision.reply)
            return self.state

        # action == navigate
        assert decision.target_x is not None and decision.target_y is not None
        target_x, target_y = decision.target_x, decision.target_y
        self.state.target_x = target_x
        self.state.target_y = target_y
        self._transition(TaskStatus.PLANNING, "目标 (%d,%d)，请求 C 端 A*" % (target_x, target_y))
        self.memory.set_task_state("planning")

        try:
            report = self.tcp.request_path(target_x, target_y)
        except TcpError as exc:
            self.logger.error(
                "C 端通信失败：%s: %s",
                type(exc).__name__,
                exc,
                exc_info=True,
                extra={"task_id": self.state.task_id, "event": "tcp_error"},
            )
            feedback = self._feedback_for_tcp_error(exc)
            self.state.error = feedback
            self.state.finished_at = time.time()
            self.memory.add_ai(
                decision.to_json() + "\n执行结果：C 端通信失败（%s）" % type(exc).__name__
            )
            self.memory.set_task_state("failed")
            self._transition(TaskStatus.FAILED, "TCP 通信失败")
            self.say(feedback)
            return self.state

        if report.is_fail:
            feedback = (
                "C 端寻路失败：目标 (%d,%d) 可能越界、是障碍物，或者没有可达路径。"
                % (target_x, target_y)
            )
            self.state.path = []
            self.state.error = feedback
            self.state.finished_at = time.time()
            self.memory.add_ai(decision.to_json() + "\n执行结果：C 端寻路失败，没有可用路径")
            self.memory.set_task_state("failed")
            self._transition(TaskStatus.FAILED, "C 端返回 status=fail")
            self.say(feedback)
            return self.state

        self.state.path = list(report.path)
        self.state.finished_at = time.time()
        self.memory.set_target(target_x, target_y)
        self.memory.set_task_state("success")
        self.memory.add_ai(decision.to_json() + "\n执行结果：路径规划成功")
        self._transition(TaskStatus.SUCCESS, "路径 %d 个点" % len(report.path))
        self.logger.debug(
            "任务 #%d 成功，目标=(%d,%d)，路径=%s，耗时=%.0f ms",
            self.state.task_id,
            target_x,
            target_y,
            "->".join("(%d,%d)" % (p.x, p.y) for p in report.path),
            self.state.duration_ms,
            extra={
                "task_id": self.state.task_id,
                "status": "success",
                "target": [target_x, target_y],
                "event": "task_success",
            },
        )
        self.say(format_route(list(report.path)))
        return self.state

    def _feedback_for_llm_error(self, exc: LLMError) -> str:
        if isinstance(exc, LLMAuthError):
            return "调用 DeepSeek 失败：API Key 无效或没有权限，请检查环境变量 DEEPSEEK_API_KEY。"
        if isinstance(exc, LLMOutputError):
            return (
                "大模型连续返回了不合法的 JSON，已自动重试仍未成功。"
                "请换个说法，或者直接用坐标指令，比如“去(3,2)”。"
            )
        if isinstance(exc, LLMUnavailableError):
            return "调用 DeepSeek 失败：网络超时或服务暂时不可用，请检查网络后重试。"
        return "大模型处理失败：%s" % exc

    def _feedback_for_tcp_error(self, exc: TcpError) -> str:
        if isinstance(exc, TcpConnectError):
            return (
                "连不上 C 端寻路服务（%s:%d）。请先启动 C 端的 tcp_server2.py，"
                "或检查 --host/--port 和网络连接。" % (self.config.host, self.config.port)
            )
        if isinstance(exc, TcpResponseTimeout):
            return (
                "等待 C 端寻路结果超时（%.1f 秒）。C 端可能卡住了，"
                "或 planner.exe 没有正常输出 path.json。" % self.config.response_timeout
            )
        if isinstance(exc, TcpServerError):
            return "C 端没有返回结果就断开连接，planner.exe 可能没启动或已经退出。"
        if isinstance(exc, TcpProtocolError):
            return "C 端返回的路径 JSON 格式不对：%s" % exc
        return "和 C 端通信失败：%s" % exc


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="easy 版小车大脑端：自然语言 -> 6x6 栅格目标 -> C 端 A* 寻路",
    )
    parser.add_argument("--host", default=os.environ.get("EASY_C_HOST", "127.0.0.1"), help="C 端 TCP 主机")
    parser.add_argument("--port", type=int, default=_env_int("EASY_C_PORT", 9000), help="C 端 TCP 端口")
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=_env_float("EASY_CONNECT_TIMEOUT", 3.0),
        help="连接 C 端的超时秒数",
    )
    parser.add_argument(
        "--response-timeout",
        type=float,
        default=_env_float("EASY_RESPONSE_TIMEOUT", 8.0),
        help="等待 C 端回包的超时秒数（要大于 C 端桥接的 5 秒）",
    )
    parser.add_argument(
        "--connect-retries",
        type=int,
        default=_env_int("EASY_CONNECT_RETRIES", 1),
        help="连接失败重试次数",
    )
    parser.add_argument("--mock", action="store_true", help="强制使用 Mock 大模型，不调用 DeepSeek")
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"), help="DeepSeek 模型名")
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=_env_float("EASY_LLM_TIMEOUT", 30.0),
        help="单次大模型调用超时秒数",
    )
    parser.add_argument(
        "--llm-retries",
        type=int,
        default=_env_int("EASY_LLM_RETRIES", 2),
        help="大模型网络/超时/服务端错误的重试次数",
    )
    parser.add_argument(
        "--parse-retries",
        type=int,
        default=_env_int("EASY_PARSE_RETRIES", 2),
        help="大模型输出 JSON 不合法时的最多尝试次数（默认 2，即最多问两次）",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="大模型温度，默认 0")
    parser.add_argument("--once", metavar="指令", default=None, help="只执行一条指令后退出")
    parser.add_argument("--selftest", action="store_true", help="离线自检：不调用 DeepSeek、不连真实 C 端")
    parser.add_argument(
        "--log-dir",
        default=os.environ.get("EASY_LOG_DIR", str(DEFAULT_LOG_DIR)),
        help="日志目录，默认 easy/logs",
    )
    parser.add_argument(
        "--log-level",
        default="DEBUG",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="日志级别，默认 DEBUG（最低级）",
    )
    parser.add_argument("--log-file", default=None, help="日志文件路径，默认按日期生成")
    parser.add_argument("--no-console-log", action="store_true", help="不在控制台打印日志")
    parser.add_argument("--no-file-log", action="store_true", help="不写日志文件")
    parser.add_argument(
        "--log-tcp",
        dest="log_tcp",
        action="store_true",
        default=True,
        help="把日志通过 TCP 发给日志服务（默认开启）",
    )
    parser.add_argument("--no-log-tcp", dest="log_tcp", action="store_false", help="关闭 TCP 日志")
    parser.add_argument(
        "--log-tcp-host",
        default=os.environ.get("EASY_LOG_TCP_HOST", "127.0.0.1"),
        help="TCP 日志服务地址",
    )
    parser.add_argument(
        "--log-tcp-port",
        type=int,
        default=_env_int("EASY_LOG_TCP_PORT", 9100),
        help="TCP 日志服务端口",
    )
    return parser


def run_interactive(app: BrainApp) -> int:
    app.say(
        "easy 小车大脑端已启动：大模型=%s，C 端寻路服务=%s:%d。"
        % (app.llm.provider, app.config.host, app.config.port)
    )
    app.say("输入 help 查看帮助，输入 q 退出。")
    while True:
        try:
            text = input("指令> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        lowered = text.lower()
        if lowered in ("q", "quit", "exit") or text in ("退出",):
            break
        if text in ("help", "帮助", "?", "？"):
            app.print_help()
            continue
        if text in ("state", "状态"):
            app.say(app.describe_state())
            continue
        if text in ("reset", "重置", "清空上下文", "清空"):
            app.reset_context()
            continue
        app.handle_instruction(text)
    app.say("已退出。")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    level = getattr(logging, str(args.log_level).upper(), logging.DEBUG)
    logger, tcp_log_handler = setup_logging(
        log_dir=args.log_dir,
        level=level,
        log_file=args.log_file,
        console=not args.no_console_log,
        file=not args.no_file_log,
        tcp_enabled=args.log_tcp,
        tcp_host=args.log_tcp_host,
        tcp_port=args.log_tcp_port,
    )
    logger.debug(
        "启动参数：host=%s port=%d mock=%s model=%s log_level=%s",
        args.host,
        args.port,
        args.mock,
        args.model,
        args.log_level,
        extra={"event": "startup"},
    )
    if tcp_log_handler is not None:
        connected = tcp_log_handler.ensure_connected()
        logger.debug(
            "TCP 日志服务 %s:%d %s",
            args.log_tcp_host,
            args.log_tcp_port,
            "已连接" if connected else "暂不可用，已静默降级（不影响主流程）",
            extra={"event": "tcp_log_status"},
        )

    if args.selftest:
        return run_selftest()

    config = AppConfig(
        host=args.host,
        port=args.port,
        connect_timeout=args.connect_timeout,
        response_timeout=args.response_timeout,
        connect_retries=args.connect_retries,
        mock=args.mock,
        model=args.model,
        llm_timeout=args.llm_timeout,
        llm_retries=args.llm_retries,
        parse_retries=args.parse_retries,
        temperature=args.temperature,
    )
    app = BrainApp(config=config, logger=logger)
    logger.info(
        "大模型=%s，C 端寻路服务=%s:%d，日志目录=%s",
        app.llm.provider,
        args.host,
        args.port,
        args.log_dir,
        extra={"event": "ready"},
    )
    if args.once is not None:
        app.handle_instruction(args.once)
        return 0
    return run_interactive(app)


# ============================== 离线自检 ==============================


def _selftest_path(target_x: int, target_y: int) -> list[tuple[int, int]]:
    """自检用：全 0 栅格上从 (0,0) 先下后右到目标，含起点和终点。"""
    points = [(0, 0)]
    x = 0
    y = 0
    while y < target_y:
        y += 1
        points.append((x, y))
    while x < target_x:
        x += 1
        points.append((x, y))
    return points


class _SelftestCServer:
    """自检用的极简 C 端服务，支持注入各种异常场景。"""

    def __init__(self, mode: str = "normal") -> None:
        self.mode = mode
        self.host = "127.0.0.1"
        self.port = 0
        self.received: list[str] = []
        self._server: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> "_SelftestCServer":
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, 0))
        server.listen(4)
        server.settimeout(0.2)
        self.port = server.getsockname()[1]
        self._server = server
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve, name="selftest-c-server", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        server = self._server
        self._server = None
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def __enter__(self) -> "_SelftestCServer":
        return self.start()

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        self.stop()
        return False

    def _serve(self) -> None:
        server = self._server
        if server is None:
            return
        while not self._stop.is_set():
            try:
                connection, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with connection:
                try:
                    self._handle(connection)
                except OSError:
                    pass

    def _handle(self, connection: socket.socket) -> None:
        connection.settimeout(2.0)
        buffer = b""
        try:
            while b"\n" not in buffer:
                chunk = connection.recv(1024)
                if not chunk:
                    return
                buffer += chunk
        except socket.timeout:
            return
        line = buffer.split(b"\n", 1)[0].decode("utf-8", "replace")
        self.received.append(line)
        if self.mode == "timeout":
            time.sleep(1.0)
            return
        if self.mode == "close":
            return
        if self.mode == "malformed":
            connection.sendall(b'{"status": "running", "path": "bad"}\n')
            return
        if self.mode == "unknown_status":
            connection.sendall(b'{"status":"paused","path":[]}\n')
            return
        if self.mode == "fail":
            connection.sendall(b'{"path":[],"status":"fail"}\n')
            return
        try:
            request = json.loads(line)
            target_x = int(request["target_x"])
            target_y = int(request["target_y"])
        except (KeyError, TypeError, ValueError):
            connection.sendall(b'{"path":[],"status":"fail"}\n')
            return
        points = _selftest_path(target_x, target_y)
        payload = {"path": [{"x": x, "y": y} for x, y in points], "status": "running"}
        text = "===== 上报JSON =====\n" + json.dumps(payload, ensure_ascii=False, indent=4) + "\n"
        connection.sendall(text.encode("utf-8"))


class _FailingLLM:
    """自检用：模拟大模型致命错误。"""

    provider = "deepseek"

    def decide(self, instruction: str, memory: ConversationMemory) -> Decision:
        raise LLMAuthError("测试用：API Key 无效")


def _make_selftest_app(server: _SelftestCServer, quiet: logging.Logger) -> BrainApp:
    config = AppConfig(
        host=server.host,
        port=server.port,
        connect_timeout=1.0,
        response_timeout=2.0,
        connect_retries=0,
        mock=True,
    )
    return BrainApp(
        config=config,
        logger=quiet,
        llm=LLMClient(quiet, mock=True),
        tcp=TcpPlannerClient(
            host=server.host,
            port=server.port,
            connect_timeout=1.0,
            response_timeout=2.0,
            connect_retries=0,
            logger=quiet,
        ),
    )


def _expect_raises(exc_type: type[BaseException], func) -> None:
    try:
        func()
    except exc_type:
        return
    raise AssertionError("预期抛出 %s，但没有抛出" % exc_type.__name__)


def run_selftest() -> int:
    quiet = get_quiet_logger("easy_brain.selftest")
    results: list[tuple[str, bool, str]] = []

    def check(name: str, func) -> None:
        try:
            func()
        except Exception as exc:  # noqa: BLE001 - 自检要收集所有失败
            results.append((name, False, "%s: %s" % (type(exc).__name__, exc)))
        else:
            results.append((name, True, ""))

    def client(server: _SelftestCServer, response_timeout: float = 2.0) -> TcpPlannerClient:
        return TcpPlannerClient(
            host=server.host,
            port=server.port,
            connect_timeout=1.0,
            response_timeout=response_timeout,
            connect_retries=0,
            logger=quiet,
        )

    # ---------- 回包解析 ----------
    def check_json_extract() -> None:
        text = (
            "===== 上报JSON =====\n"
            '{\n\t"path":\t[{"x": 0, "y": 0}],\n\t"status":\t"running"\n}\n'
        )
        payload, complete = extract_json_object(text)
        assert complete and payload is not None
        assert payload["status"] == "running"

    def check_validate_running() -> None:
        report = validate_report({"path": [{"x": 0, "y": 0}, {"x": 5, "y": 5}], "status": "running"})
        assert report.is_running
        assert report.path[-1] == PathPoint(5, 5)

    def check_validate_fail() -> None:
        report = validate_report({"path": [], "status": "fail"})
        assert report.is_fail and report.path == ()

    def check_validate_bad_status() -> None:
        _expect_raises(TcpProtocolError, lambda: validate_report({"path": [], "status": "paused"}))

    def check_validate_bad_path() -> None:
        _expect_raises(TcpProtocolError, lambda: validate_report({"path": "bad", "status": "running"}))

    def check_validate_out_of_range() -> None:
        _expect_raises(
            TcpProtocolError,
            lambda: validate_report({"path": [{"x": 9, "y": 0}], "status": "running"}),
        )

    # ---------- 下发报文 ----------
    def check_target_message() -> None:
        assert build_target_message(5, 5) == '{"target_x":5,"target_y":5}\n'

    def check_target_invalid() -> None:
        _expect_raises(ValueError, lambda: build_target_message(6, 0))

    # ---------- 模型输出解析 ----------
    def check_parse_fenced() -> None:
        raw = (
            '```json\n{"action":"navigate","target_x":3,"target_y":2,'
            '"reply":"好的","confidence":0.9}\n```'
        )
        decision = parse_decision(raw, provider="deepseek")
        assert decision.action == "navigate"
        assert (decision.target_x, decision.target_y) == (3, 2)
        assert abs(decision.confidence - 0.9) < 1e-6

    def check_parse_bad_json() -> None:
        _expect_raises(LLMOutputError, lambda: parse_decision("我觉得应该去右下角"))

    def check_parse_out_of_range() -> None:
        _expect_raises(
            LLMOutputError,
            lambda: parse_decision('{"action":"navigate","target_x":9,"target_y":0}'),
        )

    def check_parse_legacy() -> None:
        decision = parse_decision('{"target_x": 5, "target_y": 5}')
        assert decision.action == "navigate" and decision.target_x == 5

    def check_parse_unknown() -> None:
        decision = parse_decision('{"target_x": -1, "target_y": -1}')
        assert decision.action == "clarify"
        assert not decision.has_target

    # ---------- Mock 大模型 ----------
    def mock_decision(text: str, memory: ConversationMemory | None = None) -> Decision:
        return parse_decision(mock_decide(text, memory or ConversationMemory()))

    def check_mock_corner() -> None:
        decision = mock_decision("去迷宫右下角")
        assert (decision.target_x, decision.target_y) == (5, 5)

    def check_mock_center() -> None:
        decision = mock_decision("去正中间")
        assert (decision.target_x, decision.target_y) == (2, 2)

    def check_mock_coordinate() -> None:
        decision = mock_decision("走到坐标(3,2)")
        assert (decision.target_x, decision.target_y) == (3, 2)

    def check_mock_stop() -> None:
        assert mock_decision("停一下").action == "stop"

    def check_mock_clarify() -> None:
        assert mock_decision("去那边").action == "clarify"

    def check_mock_relative() -> None:
        memory = ConversationMemory()
        memory.set_target(5, 5)
        decision = mock_decision("再往左一格", memory)
        assert (decision.target_x, decision.target_y) == (5, 4)

    def check_mock_relative_without_context() -> None:
        assert mock_decision("往右一格").action == "clarify"

    # ---------- TCP 通信（本地假服务） ----------
    def check_tcp_normal() -> None:
        with _SelftestCServer("normal") as server:
            report = client(server).request_path(2, 3)
            assert report.is_running
            assert report.path[0] == PathPoint(0, 0)
            assert report.path[-1] == PathPoint(2, 3)
            assert server.received and '"target_x":2' in server.received[0]

    def check_tcp_fail() -> None:
        with _SelftestCServer("fail") as server:
            assert client(server).request_path(1, 1).is_fail

    def check_tcp_malformed() -> None:
        with _SelftestCServer("malformed") as server:
            _expect_raises(TcpProtocolError, lambda: client(server).request_path(1, 1))

    def check_tcp_unknown_status() -> None:
        with _SelftestCServer("unknown_status") as server:
            _expect_raises(TcpProtocolError, lambda: client(server).request_path(1, 1))

    def check_tcp_timeout() -> None:
        with _SelftestCServer("timeout") as server:
            _expect_raises(
                TcpResponseTimeout,
                lambda: client(server, response_timeout=0.4).request_path(1, 1),
            )

    def check_tcp_close_without_data() -> None:
        with _SelftestCServer("close") as server:
            _expect_raises(TcpServerError, lambda: client(server).request_path(1, 1))

    def check_tcp_connect_refused() -> None:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        closed_client = TcpPlannerClient(
            host="127.0.0.1",
            port=port,
            connect_timeout=0.5,
            connect_retries=0,
            logger=quiet,
        )
        _expect_raises(TcpConnectError, lambda: closed_client.request_path(1, 1))

    # ---------- 完整主流程 ----------
    def check_app_flow() -> None:
        with _SelftestCServer("normal") as server:
            app = _make_selftest_app(server, quiet)
            state = app.handle_instruction("去迷宫右下角")
            assert state.status == TaskStatus.SUCCESS
            assert (state.target_x, state.target_y) == (5, 5)
            assert state.path and state.path[-1] == PathPoint(5, 5)
            second = app.handle_instruction("再往左一格")
            assert second.status == TaskStatus.SUCCESS
            assert (second.target_x, second.target_y) == (5, 4)
            assert app.memory.last_target == (5, 4)
            assert app.memory.turn_count == 2

    def check_app_tcp_fail() -> None:
        with _SelftestCServer("fail") as server:
            app = _make_selftest_app(server, quiet)
            state = app.handle_instruction("去右下角")
            assert state.status == TaskStatus.FAILED
            assert "寻路失败" in app.describe_state()

    def check_app_connect_error() -> None:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        config = AppConfig(host="127.0.0.1", port=port, connect_timeout=0.5, connect_retries=0, mock=True)
        app = BrainApp(
            config=config,
            logger=quiet,
            llm=LLMClient(quiet, mock=True),
            tcp=TcpPlannerClient(
                host="127.0.0.1",
                port=port,
                connect_timeout=0.5,
                response_timeout=1.0,
                connect_retries=0,
                logger=quiet,
            ),
        )
        state = app.handle_instruction("去右下角")
        assert state.status == TaskStatus.FAILED
        assert "连不上 C 端" in app.describe_state()

    def check_app_llm_error() -> None:
        config = AppConfig(mock=True)
        app = BrainApp(config=config, logger=quiet, llm=_FailingLLM())  # type: ignore[arg-type]
        state = app.handle_instruction("去右下角")
        assert state.status == TaskStatus.FAILED
        assert "API Key" in app.describe_state()

    checks = [
        ("回包 JSON 提取（多行+横幅）", check_json_extract),
        ("回包校验 running", check_validate_running),
        ("回包校验 fail", check_validate_fail),
        ("回包拒绝未知状态", check_validate_bad_status),
        ("回包拒绝非法 path", check_validate_bad_path),
        ("回包拒绝越界坐标", check_validate_out_of_range),
        ("下发报文格式", check_target_message),
        ("下发报文拒绝越界目标", check_target_invalid),
        ("模型输出解析（Markdown 包裹）", check_parse_fenced),
        ("模型输出拒绝非法 JSON", check_parse_bad_json),
        ("模型输出拒绝越界坐标", check_parse_out_of_range),
        ("模型输出兼容最简格式", check_parse_legacy),
        ("模型输出 -1,-1 转追问", check_parse_unknown),
        ("Mock 解析右下角", check_mock_corner),
        ("Mock 解析正中间", check_mock_center),
        ("Mock 解析坐标", check_mock_coordinate),
        ("Mock 解析停止", check_mock_stop),
        ("Mock 歧义指令追问", check_mock_clarify),
        ("Mock 相对移动", check_mock_relative),
        ("Mock 无上下文相对移动追问", check_mock_relative_without_context),
        ("TCP 正常寻路", check_tcp_normal),
        ("TCP status=fail", check_tcp_fail),
        ("TCP 回包格式错误", check_tcp_malformed),
        ("TCP 未知状态", check_tcp_unknown_status),
        ("TCP 回包超时", check_tcp_timeout),
        ("TCP 无数据断开", check_tcp_close_without_data),
        ("TCP 连接被拒绝", check_tcp_connect_refused),
        ("完整流程：成功 + 相对移动", check_app_flow),
        ("完整流程：C 端寻路失败", check_app_tcp_fail),
        ("完整流程：连不上 C 端", check_app_connect_error),
        ("完整流程：大模型致命错误", check_app_llm_error),
    ]

    print("=" * 76)
    print("离线自检开始（不调用 DeepSeek，不连真实 C 端）")
    print("=" * 76)
    for name, func in checks:
        check(name, func)
    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    for name, ok, detail in results:
        if ok:
            print("  [通过] %s" % name)
        else:
            print("  [失败] %s | %s" % (name, detail))
    print("-" * 76)
    print("自检结果：%d/%d 通过" % (passed, total))
    print("=" * 76)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
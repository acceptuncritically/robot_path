import argparse
import os,re,yaml,json,time
import socket
import urllib.error
import urllib.request
# 双端队列 o(1)
from collections import deque
with open("config.yml", "r") as f:
    config = yaml.safe_load(f)

GRID_SIZE = config["grid_size"]
MIN_COORDINATE = config["min_coordinate"]
MAX_COORDINATE = config["max_coordinate"]
START_X = config["start_x"]
START_Y = config["start_y"]
OBSTACLES = frozenset(config["obstacles"])
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
STATUS_RUNNING = "running"
STATUS_FAIL = "fail"
MESSAGE_END = "\n"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = config["model"]
DEFAULT_TCP_HOST = "127.0.0.1"
DEFAULT_TCP_PORT = 9000
DEFAULT_SERIAL_PORT = "COM3"
DEFAULT_BAUDRATE = 115200
QUIT_COMMANDS = ("q", "quit", "exit", "退出")
HELP_COMMANDS = ("help", "帮助", "?")
INSTRUCTION_PATTERN = re.compile(r"用户指令[:：]\s*(.+)")
# 匹配简单的带坐标的语句
COORDINATE_PATTERNS = (
    re.compile(r"[（(]\s*(\d+)\s*[，,]\s*(\d+)\s*[)）]"),
    re.compile(r"坐标\s*[（(]?\s*(\d+)\s*[，,]\s*(\d+)"),
    re.compile(r"(\d+)\s*[，,]\s*(\d+)"),
)
ROW_COLUMN_PATTERN = re.compile(r"第\s*(\d+)\s*行\s*第\s*(\d+)\s*列")
KEYWORD_TARGETS = (
    ("右下角", (5, 5)),
    ("右上角", (0, 5)),
    ("左下角", (5, 0)),
    ("左上角", (0, 0)),
    ("起点对面", (5, 5)),
    ("回到起点", (0, 0)),("回起点", (0, 0)),("原点", (0, 0)),("起点", (0, 0)),
    ("正中央", (2, 2)),("中心", (2, 2)),("中间", (2, 2)),
)
UNCERTAIN_WORDS = ("随便", "不知道", "不确定", "无所谓")
UNCERTAIN_PATTERN = re.compile(r"无法确定|不能确定|不确定|不知道|无法识别|无法判断|没有找到")
FIELD_PATTERN = re.compile(r'"?target_([xy])"?\s*[:：]\s*(-?\d+)', re.IGNORECASE)
BARE_ALLOWED_PATTERN = re.compile(r"[\s,，;；:：{}\[\]()（）\"'`。.!！?？、]")
SYSTEM_PROMPT = (
    "你是一个 6×6 迷宫小车的大脑模块，负责把用户的中文自然语言指令转换成目标栅格坐标。\n"
    "坐标约定：\n"
    "- 迷宫为 6×6 栅格，坐标范围 0~5；\n"
    "- 左上角为 (0,0)；\n"
    "- x 轴向下，x 表示行号，越往下越大；\n"
    "- y 轴向右，y 表示列号，越往右越大；\n"
    "- 右下角为 (5,5)。\n"
    "输出要求：\n"
    "- 只输出一行严格 JSON 对象，格式为 {\"target_x\": 整数, \"target_y\": 整数}；\n"
    "- 只能包含 target_x、target_y 两个字段；\n"
    "- 两个值都必须是 0~5 的 JSON 整数；\n"
    "- 不要输出解释、单位、Markdown 代码块、注释或任何多余文字。\n"
    "语义映射示例：\n"
    "- 小车走到坐标(5,5) -> {\"target_x\":5,\"target_y\":5}\n"
    "- 去迷宫右下角 -> {\"target_x\":5,\"target_y\":5}\n"
    "- 回到(0,0)起点 -> {\"target_x\":0,\"target_y\":0}\n"
    "- 起点对面 -> {\"target_x\":5,\"target_y\":5}\n"
    "- 去中间区域 -> {\"target_x\":2,\"target_y\":2}\n"
    "- 如果指令完全无法确定目标，输出 {\"target_x\":-1,\"target_y\":-1}。"
)
HELP_TEXT = (
    "可用指令：\n"
    "q 或 quit 或 exit 或 退出：退出程序\n"
    "help 或 帮助：查看帮助\n"
    "其他任意中文指令，例如：\n"
    "去迷宫右下角\n"
    "小车走到坐标(5,5)\n"
    "回到(0,0)起点\n"
    "坐标约定：6×6 栅格，左上角 (0,0)，x 向下，y 向右，范围 0 到 5。"
)

SCRIPTED_OUTPUTS: list[str] = []
MOCK_SCENARIO = "normal"


class InvalidTarget(Exception):
    pass


class UncertainTarget(Exception):
    pass


def is_inside(x: int, y: int) -> bool:
    return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE


def is_blocked(x: int, y: int) -> bool:
    return not is_inside(x, y) or (x, y) in OBSTACLES


def find_path(target_x: int, target_y: int) -> list[tuple[int, int]] | None:
    if is_blocked(START_X, START_Y) or is_blocked(target_x, target_y):
        return None
    start = (START_X, START_Y)
    goal = (target_x, target_y)
    if start == goal:
        return [start]
    parents: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    queue: deque[tuple[int, int]] = deque([start])
    while queue:
        current = queue.popleft()
        for delta_x, delta_y in DIRECTIONS:
            neighbor = (current[0] + delta_x, current[1] + delta_y)
            if neighbor in parents or is_blocked(neighbor[0], neighbor[1]):
                continue
            parents[neighbor] = current
            if neighbor == goal:
                nodes: list[tuple[int, int]] = []
                node: tuple[int, int] | None = goal
                while node is not None:
                    nodes.append(node)
                    node = parents[node]
                nodes.reverse()
                return nodes
            queue.append(neighbor)
    return None


def format_path(points: list[tuple[int, int]]) -> str:
    return "[" + ",".join(f"({x},{y})" for x, y in points) + "]"


def iter_json_objects(text: str):
    decoder = json.JSONDecoder()
    index = 0
    length = len(text)
    while index < length:
        start = text.find("{", index)
        if start < 0:
            return
        try:
            value, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            index = start + 1
            continue
        yield value
        index = start + end


def find_report_object(raw: str) -> dict | None:
    fallback = None
    for value in iter_json_objects(raw):
        if not isinstance(value, dict):
            continue
        if fallback is None:
            fallback = value
        if "status" in value and "path" in value:
            return value
    return fallback


def validate_target_object(value: dict) -> tuple[int, int]:
    if "target_x" not in value or "target_y" not in value:
        raise InvalidTarget("目标 JSON 缺字段")
    x = value["target_x"]
    y = value["target_y"]
    if type(x) is not int or type(y) is not int:
        raise InvalidTarget("目标坐标必须是整数")
    if x == -1 and y == -1:
        raise UncertainTarget("无法确定目标")
    if not (MIN_COORDINATE <= x <= MAX_COORDINATE and MIN_COORDINATE <= y <= MAX_COORDINATE):
        raise InvalidTarget(f"坐标超出范围: x={x}, y={y}")
    return x, y


def extract_bare_fields(text: str) -> tuple[int, int] | None:
    if not FIELD_PATTERN.search(text):
        return None
    remainder = FIELD_PATTERN.sub("", text)
    remainder = BARE_ALLOWED_PATTERN.sub("", remainder)
    if remainder:
        return None
    values: dict[str, int] = {}
    for match in FIELD_PATTERN.finditer(text):
        values[match.group(1).lower()] = int(match.group(2))
    if "x" not in values or "y" not in values:
        return None
    x = values["x"]
    y = values["y"]
    if x == -1 and y == -1:
        raise UncertainTarget("无法确定目标")
    if not (MIN_COORDINATE <= x <= MAX_COORDINATE and MIN_COORDINATE <= y <= MAX_COORDINATE):
        raise InvalidTarget(f"坐标超出范围: x={x}, y={y}")
    return x, y


def extract_target(raw: str) -> tuple[int, int]:
    if not isinstance(raw, str):
        raise InvalidTarget("输出不是字符串")
    text = raw.strip()
    if not text:
        raise InvalidTarget("输出为空")
    targets: list[tuple[int, int]] = []
    errors: list[Exception] = []
    for value in iter_json_objects(text):
        if not isinstance(value, dict):
            continue
        if "target_x" not in value and "target_y" not in value:
            continue
        try:
            target = validate_target_object(value)
        except (InvalidTarget, UncertainTarget) as exc:
            errors.append(exc)
            continue
        if target not in targets:
            targets.append(target)
    if len(targets) > 1:
        raise InvalidTarget("输出中出现多个不同的目标坐标")
    if targets:
        return targets[0]
    if errors:
        first_error = errors[0]
        if isinstance(first_error, UncertainTarget):
            raise first_error
        raise first_error
    if UNCERTAIN_PATTERN.search(text):
        raise UncertainTarget("无法确定目标")
    fallback = extract_bare_fields(text)
    if fallback is not None:
        return fallback
    raise InvalidTarget("输出中找不到合法目标 JSON")


def call_mock_llm(user_message: str) -> str:
    if SCRIPTED_OUTPUTS:
        return SCRIPTED_OUTPUTS.pop(0)
    match = INSTRUCTION_PATTERN.search(user_message)
    instruction = match.group(1).strip().splitlines()[0].strip() if match else user_message.strip()
    row_column = ROW_COLUMN_PATTERN.search(instruction)
    if row_column is not None:
        return json.dumps(
            {
                "target_x": int(row_column.group(1)) - 1,
                "target_y": int(row_column.group(2)) - 1,
            }
        )
    for pattern in COORDINATE_PATTERNS:
        coordinate = pattern.search(instruction)
        if coordinate is not None:
            return json.dumps(
                {
                    "target_x": int(coordinate.group(1)),
                    "target_y": int(coordinate.group(2)),
                }
            )
    for keyword, (x, y) in KEYWORD_TARGETS:
        if keyword in instruction:
            return json.dumps({"target_x": x, "target_y": y})
    if any(word in instruction for word in UNCERTAIN_WORDS):
        return '{"target_x": -1, "target_y": -1}'
    return "我不确定目标位置，请告诉我具体坐标或方位。"


def load_env_file(path: str | None) -> None:
    if not path or not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value


def call_real_llm(args: argparse.Namespace, system_prompt: str, user_message: str) -> str:
    if not args.api_key:
        raise RuntimeError("需要配置 BRAIN_LLM_API_KEY")
    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0.0,
        "max_tokens": 128,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            request = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(request, timeout=30.0) as response:
                body = response.read().decode("utf-8")
            parsed = json.loads(body)
            content = parsed["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise RuntimeError("大模型响应内容类型异常")
            return content
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"大模型接口返回 HTTP {exc.code}") from exc
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            KeyError,
            IndexError,
            TypeError,
        ) as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(1.0)
    raise RuntimeError(f"请求失败: {last_error}")


def call_llm(args: argparse.Namespace, system_prompt: str, user_message: str) -> str:
    if args.llm == "mock":
        return call_mock_llm(user_message)
    return call_real_llm(args, system_prompt, user_message)


def plan_target(args: argparse.Namespace, instruction: str) -> tuple[int, int]:
    text = instruction.strip()
    if not text:
        raise InvalidTarget("指令为空")
    user_message = f"用户指令：{text}"
    last_error: Exception | None = None
    for attempt in range(3):
        raw = call_llm(args, SYSTEM_PROMPT, user_message)
        try:
            return extract_target(raw)
        except UncertainTarget:
            raise
        except InvalidTarget as exc:
            last_error = exc
            if attempt < 2:
                user_message = (
                    f"用户指令：{text}\n"
                    f"上一次输出不可用，原因：{exc}\n"
                    f"上一次输出：{raw!r}\n"
                    '请严格只输出一行 JSON，例如：{"target_x": 3, "target_y": 2}\n'
                    "要求：target_x、target_y 均为 0~5 的整数，除 JSON 外不要输出任何字符。"
                )
    if last_error is not None:
        raise last_error
    raise InvalidTarget("输出解析失败")


def build_c_output(status: str, points: list[tuple[int, int]]) -> str:
    payload = {"path": [{"x": x, "y": y} for x, y in points], "status": status}
    return "===== 上报JSON =====\n" + json.dumps(payload, ensure_ascii=False, indent=4)


def send_mock(target: tuple[int, int]) -> str | None:
    if MOCK_SCENARIO == "send_error":
        raise RuntimeError("模拟发送失败")
    if MOCK_SCENARIO == "timeout":
        return None
    if MOCK_SCENARIO == "malformed":
        return "这不是合法 JSON"
    if MOCK_SCENARIO == "unknown_status":
        return '{"status":"paused","path":[]}'
    if MOCK_SCENARIO == "fail":
        return build_c_output(STATUS_FAIL, [])
    points = find_path(target[0], target[1])
    if points is None:
        return build_c_output(STATUS_FAIL, [])
    return build_c_output(STATUS_RUNNING, points)


def drain_socket(sock: socket.socket) -> None:
    sock.settimeout(0.05)
    while True:
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            return
        except OSError:
            return
        if not chunk:
            return


def receive_socket_report(sock: socket.socket, timeout: float) -> str | None:
    deadline = time.monotonic() + timeout
    buffer = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        sock.settimeout(remaining)
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            return None
        except OSError as exc:
            raise RuntimeError(f"TCP 接收失败: {exc}") from exc
        if not chunk:
            raise RuntimeError("TCP 连接已断开")
        buffer.extend(chunk)
        text = buffer.decode("utf-8", errors="replace")
        if find_report_object(text) is not None:
            return text


def send_tcp(args: argparse.Namespace, target: tuple[int, int]) -> str | None:
    try:
        sock = socket.create_connection((args.tcp_host, args.tcp_port), timeout=3.0)
    except OSError as exc:
        raise RuntimeError(f"TCP 连接失败: {exc}") from exc
    try:
        drain_socket(sock)
        payload = json.dumps({"target_x": target[0], "target_y": target[1]}, separators=(",", ":"))
        sock.sendall((payload + MESSAGE_END).encode("utf-8"))
        return receive_socket_report(sock, args.timeout)
    finally:
        sock.close()


def send_serial(args: argparse.Namespace, target: tuple[int, int]) -> str | None:
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError("串口功能需要先安装 pyserial") from exc
    try:
        port = serial.Serial(port=args.serial_port, baudrate=args.baudrate, timeout=0.05)
    except Exception as exc:
        raise RuntimeError(f"串口打开失败: {exc}") from exc
    try:
        payload = json.dumps({"target_x": target[0], "target_y": target[1]}, separators=(",", ":"))
        port.write((payload + MESSAGE_END).encode("utf-8"))
        port.flush()
        deadline = time.monotonic() + args.timeout
        buffer = bytearray()
        while time.monotonic() < deadline:
            chunk = port.read(1)
            if chunk:
                buffer.extend(chunk)
                text = buffer.decode("utf-8", errors="replace")
                if find_report_object(text) is not None:
                    return text
        return None
    except Exception as exc:
        raise RuntimeError(f"串口通信失败: {exc}") from exc
    finally:
        port.close()


def send_target(args: argparse.Namespace, target: tuple[int, int]) -> str | None:
    if args.transport == "mock":
        return send_mock(target)
    if args.transport == "tcp":
        return send_tcp(args, target)
    return send_serial(args, target)


def parse_report(raw: str) -> tuple[str, list[tuple[int, int]]]:
    report = find_report_object(raw)
    if report is None:
        raise ValueError("未找到 JSON 报文")
    status = report.get("status")
    if not isinstance(status, str) or status not in (STATUS_RUNNING, STATUS_FAIL):
        raise ValueError(f"未知状态: {status!r}")
    path = report.get("path")
    if not isinstance(path, list):
        raise ValueError("path 必须是数组")
    points: list[tuple[int, int]] = []
    for index, item in enumerate(path):
        if not isinstance(item, dict) or "x" not in item or "y" not in item:
            raise ValueError(f"path[{index}] 格式错误")
        x = item["x"]
        y = item["y"]
        if type(x) is not int or type(y) is not int:
            raise ValueError(f"path[{index}] 的 x 和 y 必须是整数")
        if not (MIN_COORDINATE <= x <= MAX_COORDINATE and MIN_COORDINATE <= y <= MAX_COORDINATE):
            raise ValueError(f"path[{index}] 坐标越界")
        points.append((x, y))
    if status == STATUS_FAIL and points:
        raise ValueError("fail 状态 path 必须为空")
    if status == STATUS_RUNNING and not points:
        raise ValueError("running 状态 path 不能为空")
    return status, points


def process_instruction(args: argparse.Namespace, instruction: str) -> tuple[str, str]:
    try:
        target = plan_target(args, instruction)
    except UncertainTarget:
        return "invalid", "无法确定目标位置，请给出具体坐标或方位。"
    except InvalidTarget as exc:
        return "invalid", f"无法理解这条指令：{exc}。请直接给出坐标或方位。"
    except RuntimeError as exc:
        return "llm_error", f"大模型调用失败：{exc}。请检查网络或 API 配置后重试。"
    try:
        raw_report = send_target(args, target)
    except RuntimeError as exc:
        return "transport_error", f"通信失败：{exc}。请检查连接后重试。"
    if raw_report is None:
        return "timeout", f"小车未在 {args.timeout:g} 秒内响应，请检查连接后重试。"
    try:
        status, points = parse_report(raw_report)
    except ValueError as exc:
        return "protocol_error", f"小车回传数据格式异常：{exc}。已记录原始报文。"
    if status == STATUS_RUNNING:
        if len(points) == 1:
            point = points[0]
            return "running", f"小车当前已在目标点 ({point[0]},{point[1]})，无需移动。"
        return (
            "running",
            f"目标解析完成，已规划路线，小车准备出发，"
            f"路径：{format_path(points)}（共 {len(points) - 1} 步）",
        )
    return "fail", "目标点被障碍物阻挡，无法规划可行路线，请更换目标。"


def run_interactive(args: argparse.Namespace) -> int:
    llm_text = "MockLLM 离线模式" if args.llm == "mock" else f"OpenAI 兼容接口 {args.base_url} 模型 {args.model}"
    transport_text = {
        "mock": "Mock 离线模拟",
        "tcp": f"TCP {args.tcp_host}:{args.tcp_port}",
        "serial": f"串口 {args.serial_port} {args.baudrate}bps",
    }.get(args.transport, args.transport)
    print("=" * 60)
    print("具身 Agent 小车 Python 大脑端（非解耦单文件版）")
    print(f"大模型: {llm_text}")
    print(f"通信: {transport_text}")
    print("坐标: 6×6 栅格，左上角 (0,0)，x 向下，y 向右，范围 0 到 5")
    print("输入 help 查看帮助，输入 q 退出")
    print("=" * 60)
    while True:
        try:
            text = input("请输入指令 > ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        text = text.strip()
        if not text:
            print("输入为空，请重新输入。")
            continue
        if text.lower() in QUIT_COMMANDS:
            break
        if text in HELP_COMMANDS:
            print(HELP_TEXT)
            continue
        try:
            kind, message = process_instruction(args, text)
        except KeyboardInterrupt:
            print()
            break
        except Exception as exc:
            print(f"[大脑] 内部错误：{exc}")
            continue
        print()
        print(f"[大脑] {message}")
        print()
    print("已退出，再见。")
    return 0


def run_once(args: argparse.Namespace, instruction: str) -> int:
    kind, message = process_instruction(args, instruction)
    print(message)
    return 0 if kind in ("running", "fail") else 1


def run_selftest() -> int:
    global MOCK_SCENARIO
    args = argparse.Namespace(
        llm="mock",
        base_url=DEFAULT_BASE_URL,
        model=DEFAULT_MODEL,
        api_key="",
        transport="mock",
        tcp_host=DEFAULT_TCP_HOST,
        tcp_port=DEFAULT_TCP_PORT,
        serial_port=DEFAULT_SERIAL_PORT,
        baudrate=DEFAULT_BAUDRATE,
        timeout=1.0,
    )
    cases = [
        ("正常寻路", "去迷宫右下角", None, "normal", "running", ("已规划路线",)),
        ("目标点是障碍物", "去(2,1)", None, "normal", "fail", ("阻挡",)),
        ("起点即终点", "回到(0,0)起点", None, "normal", "running", ("无需移动",)),
        (
            "坐标越界后重试成功",
            "去(9,9)",
            ['{"target_x": 9, "target_y": 9}', '{"target_x": 3, "target_y": 2}'],
            "normal",
            "running",
            ("已规划路线",),
        ),
        ("输出始终不合法", "去(3,2)", ["这是一段乱码"] * 3, "normal", "invalid", ("无法理解",)),
        ("无法确定目标", "随便走走吧", None, "normal", "invalid", ("无法确定目标",)),
        ("等待回包超时", "去(5,5)", None, "timeout", "timeout", ("响应",)),
        ("回包格式非法", "去(3,2)", None, "malformed", "protocol_error", ("格式异常",)),
        ("未知状态", "去(3,2)", None, "unknown_status", "protocol_error", ("未知状态",)),
        ("发送异常", "去(3,2)", None, "send_error", "transport_error", ("通信",)),
    ]
    print("=" * 60)
    print("内置自检（非解耦单文件版）")
    print("=" * 60)
    passed = 0
    for name, instruction, scripted, scenario, expected_kind, keywords in cases:
        SCRIPTED_OUTPUTS.clear()
        if scripted:
            SCRIPTED_OUTPUTS.extend(scripted)
        MOCK_SCENARIO = scenario
        print(f"\n[自检] {name}")
        print(f"用户指令: {instruction}")
        kind, message = process_instruction(args, instruction)
        print(f"结果类别: {kind}")
        print(f"反馈: {message}")
        ok = kind == expected_kind and all(keyword in message for keyword in keywords)
        print("结果: PASS" if ok else "结果: FAIL")
        if ok:
            passed += 1
    SCRIPTED_OUTPUTS.clear()
    MOCK_SCENARIO = "normal"
    print("\n" + "=" * 60)
    print(f"自检结果: {passed}/{len(cases)} 通过")
    print("=" * 60)
    return 0 if passed == len(cases) else 1


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="single_file_brain.py", description="具身 Agent 小车 Python 大脑端（非解耦单文件版）")
    parser.add_argument("--selftest", action="store_true", help="运行内置自检")
    parser.add_argument("--once", metavar="指令", help="执行一条指令后退出")
    parser.add_argument("--llm", choices=("mock", "openai"), help="大模型提供方")
    parser.add_argument("--base-url", help="OpenAI 兼容接口地址")
    parser.add_argument("--model", help="模型名称")
    parser.add_argument("--api-key", help="API Key")
    parser.add_argument("--transport", choices=("mock", "tcp", "serial"), help="通信方式")
    parser.add_argument("--tcp-host", help="TCP 主机")
    parser.add_argument("--tcp-port", type=int, help="TCP 端口")
    parser.add_argument("--serial-port", help="串口号")
    parser.add_argument("--baudrate", type=int, help="串口波特率")
    parser.add_argument("--timeout", type=float, help="等待回包超时秒数")
    parser.add_argument("--env-file", help="环境变量文件路径")
    parser.add_argument("--version", action="version", version="%(prog)s 1.0.0")
    return parser


def prepare_settings(args: argparse.Namespace) -> argparse.Namespace:
    env_file = args.env_file or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    load_env_file(env_file)
    if args.llm is None:
        provider = os.environ.get("BRAIN_LLM_PROVIDER", "").strip().lower()
        if not provider:
            has_key = bool(
                os.environ.get("BRAIN_LLM_API_KEY")
                or os.environ.get("DASHSCOPE_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
            )
            provider = "openai" if has_key else "mock"
        args.llm = provider
    if args.base_url is None:
        args.base_url = os.environ.get("BRAIN_LLM_BASE_URL", DEFAULT_BASE_URL)
    if args.model is None:
        args.model = os.environ.get("BRAIN_LLM_MODEL", DEFAULT_MODEL)
    if args.api_key is None:
        args.api_key = (
            os.environ.get("BRAIN_LLM_API_KEY")
            or os.environ.get("DASHSCOPE_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        )
    if args.transport is None:
        args.transport = os.environ.get("BRAIN_TRANSPORT", "mock").strip().lower()
    if args.tcp_host is None:
        args.tcp_host = os.environ.get("BRAIN_TCP_HOST", DEFAULT_TCP_HOST)
    if args.tcp_port is None:
        args.tcp_port = int(os.environ.get("BRAIN_TCP_PORT", str(DEFAULT_TCP_PORT)))
    if args.serial_port is None:
        args.serial_port = os.environ.get("BRAIN_SERIAL_PORT", DEFAULT_SERIAL_PORT)
    if args.baudrate is None:
        args.baudrate = int(os.environ.get("BRAIN_BAUDRATE", str(DEFAULT_BAUDRATE)))
    if args.timeout is None:
        args.timeout = float(os.environ.get("BRAIN_REPORT_TIMEOUT", "5"))
    return args


def main(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.selftest:
        return run_selftest()
    args = prepare_settings(args)
    if args.once is not None:
        return run_once(args, args.once)
    return run_interactive(args)


if __name__ == "__main__":
    raise SystemExit(main())
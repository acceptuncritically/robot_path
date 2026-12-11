"""具身 Agent 小车 —— Python 大脑端（非解耦 / 单文件版）· 逐函数、逐参数注释版。

===============================================================================
一、这个文件是干什么的
===============================================================================
它是「智能小车」系统的上位机“大脑”：

    用户一句中文指令
        → 大模型（或离线 Mock 规则）把它翻译成目标栅格坐标 (target_x, target_y)
        → BFS 规划路径（Mock 传输时）/ 或把坐标下发给 C 端小车
        → 接收小车回传的 JSON 报文 {status, path}
        → 校验报文并把结果翻译成中文反馈打印到控制台

解耦版把它拆成了 brain/ 包下的 20 多个模块（llm / planning / transport / grid …），
本文件是与之功能对应、但把全部逻辑塞进一个脚本的“非解耦”对照实现。

===============================================================================
二、坐标约定（全文件统一，务必先看懂）
===============================================================================
    - 迷宫是 6×6 栅格（GRID_SIZE = 6）；
    - 左上角是 (0, 0)，range 0 ~ 5；
    - x 轴向下：x 是“行号”，越往下越大；
    - y 轴向右：y 是“列号”，越往右越大；
    - 右下角是 (5, 5)；
    - DIRECTIONS 里的四个方向按此约定解释为：下、右、上、左。

===============================================================================
三、文件内部结构（按从上到下的 7 个分区）
===============================================================================
    0. 配置与常量区   —— 读 config.yml、定义全局常量 / 正则 / 提示词
    1. 异常与栅格工具 —— 坐标合法性、障碍判断、BFS 寻路、路径格式化
    2. JSON 文本工具  —— 从“脏文本”里抠出 JSON、校验目标坐标、兜底提取
    3. 大模型层       —— Mock 规则模型 / OpenAI 兼容接口真实调用 / 解析重试
    4. 传输层         —— Mock / TCP / 串口 三种把目标坐标送给小车的通道
    5. 协议与编排层   —— 解析小车回包、串起“理解→下发→反馈”主流程
    6. 入口层         —— 交互式 REPL、单次执行、内置自检、命令行参数、配置装载

===============================================================================
四、运行方式
===============================================================================
    python single_file_brain.py                  # 交互式连续对话
    python single_file_brain.py --selftest       # 跑 10 个内置自检场景
    python single_file_brain.py --once "去迷宫右下角"   # 执行一条指令后退出

注意：本文件在 import 阶段就会读取 “当前工作目录” 下的 config.yml，
      所以必须在 not decoupled/ 目录下运行，或先切换工作目录。

===============================================================================
五、全局可变状态（文件里只有两处，且只用于 mock 测试）
===============================================================================
    SCRIPTED_OUTPUTS —— 预置的大模型“剧本输出”队列，自检时模拟模型各种抽风；
    MOCK_SCENARIO    —— Mock 传输层的故障场景开关（超时 / 坏包 / 发送异常 …）。
    这两个变量在 run_selftest() 里会被反复改写并复位。
"""
import argparse
import os,re,yaml,json,time
import socket
import urllib.error
import urllib.request
from langchain_
# 双端队列 o(1)
from collections import deque

# 配置与常量区
# 程序启动时 CWD 必须是本文件所在目录（或同目录有 config.yml）。
with open("config.yml", "r") as f:
    config = yaml.safe_load(f)

#地图几何：控制地图的边界
GRID_SIZE = config["grid_size"]            # 格子边长：迷宫为 GRID_SIZE×GRID_SIZE，当前 6，即 0~5
MIN_COORDINATE = config["min_coordinate"]  # 合法坐标下界，当前 0（含）
MAX_COORDINATE = config["max_coordinate"]  # 合法坐标上界，当前 5（含）

#小车起点
START_X = config["start_x"]                # 起点行号（x），当前 0
START_Y = config["start_y"]                # 起点列号（y），当前 0

#将障碍物转成 frozenset:底层是哈希表  O(1) 且防止运行期被误改。
OBSTACLES = frozenset(config["obstacles"])

# 小车可以选择的偏移量
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))

#小车状态
STATUS_RUNNING = "running"
STATUS_FAIL = "fail"
MESSAGE_END = "\n"           # 一帧报文的结束符（TCP / 串口发送时会拼在 JSON 末尾）

#关于大模型的配置信息
# DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"  # OpenAI 兼容接口默认地址（阿里云百炼）
DEFAULT_MODEL = config["model"]  # 默认模型名

#传输层默认配置
DEFAULT_TCP_HOST = "127.0.0.1"   # TCP 模式默认连本机
DEFAULT_TCP_PORT = 9000          # TCP 模式默认端口（与 C 端对齐）
DEFAULT_SERIAL_PORT = "COM3"     # 串口模式默认串口号
DEFAULT_BAUDRATE = 115200        # 串口模式默认波特率

#交互命令词
QUIT_COMMANDS = ("q", "quit", "exit", "退出")   # 命中任意一个即退出
HELP_COMMANDS = ("help", "帮助", "?")           # 命中任意一个即打印帮助文本

# 指令解析用正则
INSTRUCTION_PATTERN = re.compile(r"用户指令[:：]\s*(.+)")

# 匹配带坐标的三种常见写法，简单捕获用户给出的行列信息
#   1括号形式：       (3,2)
#   2带“坐标”前缀：  坐标(3,2) 坐标 3,2
#   3裸坐标：         成对出现的3,2
COORDINATE_PATTERNS = (
    re.compile(r"[（(]\s*(\d+)\s*[，,]\s*(\d+)\s*[)）]"),
    re.compile(r"坐标\s*[（(]?\s*(\d+)\s*[，,]\s*(\d+)"),
    re.compile(r"(\d+)\s*[，,]\s*(\d+)"),
)
ROW_COLUMN_PATTERN = re.compile(r"第\s*(\d+)\s*行\s*第\s*(\d+)\s*列")

# Mock 模型的方位关键词表：键 = 中文说法，值 = 该说法对应的 (x, y) 坐标。
# 按顺序匹配，命中即返回；越靠前的词优先级越高（例如“右下角”必须先于“右边”之类）。
KEYWORD_TARGETS = (
    ("右下角", (5, 5)),
    ("右上角", (0, 5)),
    ("左下角", (5, 0)),
    ("左上角", (0, 0)),
    ("起点对面", (5, 5)),
    ("回到起点", (0, 0)),("回起点", (0, 0)),("原点", (0, 0)),("起点", (0, 0)),
    ("正中央", (2, 2)),("中心", (2, 2)),("中间", (2, 2)),
)
# 兜底提取：匹配模型漏写花括号时的裸字段写法 target_x: 3 / "target_y": 2（大小写不敏感、中英文冒号都认）。
FIELD_PATTERN = re.compile(r'"?target_([xy])"?\s*[:：]\s*(-?\d+)', re.IGNORECASE)
# 兜底提取时允许残留的“无害字符”（空白、标点、括号、引号等）。
# 做法：把 target_x/target_y 字段删掉后，再用该正则删掉这些字符；若还有剩余，说明是解释文字，判为非法。
BARE_ALLOWED_PATTERN = re.compile(r"[\s,，;；:：{}\[\]()（）\"'`。.!！?？、]")

#模型：出现这些词说明用户自己也没想好，直接判“目标不确定”。
UNCERTAIN_WORDS = ("随便", "不知道", "不确定", "无所谓")

# 解析模型输出时：如果模型没给 JSON、而是说无法确定目标之类的话，用这个正则识别并转成 UncertainTarget。
UNCERTAIN_PATTERN = re.compile(r"无法确定|不能确定|不确定|不知道|无法识别|无法判断|没有找到")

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

# 控制台 help 指令打印的帮助文本。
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

# SCRIPTED_OUTPUTS: 预置的模型输出队列。非空时 call_mock_llm 不再按规则推理，
#                   而是按顺序弹出这里的字符串，用来模拟“模型输出越界后再改对”等场景。
# MOCK_SCENARIO:    Mock 传输层故障开关，取值 normal / timeout / malformed /
#                   unknown_status / fail / send_error，见 send_mock()。
SCRIPTED_OUTPUTS: list[str] = []
MOCK_SCENARIO = "normal"


# 1. 异常类与栅格工具
class InvalidTarget(Exception):
    """
    “目标坐标不合法”异常。

    触发场景 输出格式不对：
        - 模型输出为空 / 不是字符串；
        - 缺少 target_x 或 target_y 字段；
        - 坐标不是 JSON 整数（比如 3.0、字符串 "3"）；
        - 坐标超出 0~5；
        - 一段文本里出现多个互相矛盾的合法目标；
        - 输出里根本找不到合法目标 JSON。

    处理方式：plan_target() 捕获它 → 带着错误原因重试大模型（最多 3 次）；
    process_instruction() 捕获它 → 给用户返回“无法理解这条指令”的中文反馈。
    """


class UncertainTarget(Exception):
    """“目标无法确定”异常。

        UncertainTarget = 模型的格式合法，但语义上明确表示“无法确定目标”
                          （例如模型输出 target_x=-1,target_y=-1，
                            或说“无法确定/不知道/无法识别”）。

    处理方式：plan_target() 会直接向上抛、不重试（重试也没用）；
    process_instruction() 捕获后提示用户“请给出具体坐标或方位”。
    """


def is_inside(x: int, y: int):
    """判断坐标 (x, y) 是否落在地图矩形内部（只做边界检查，不看障碍物）。
    x:行，y：列
    returns:当x,y都在地图范围内时返回True，否则返回False
    """
    return 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE


def is_blocked(x: int, y: int):
    """判断某个格子是否“不可通行”。
     x:行，y：列
    returns:当x,y都在地图范围内且不是障碍物时返回False，否则返回True
    """
    return not is_inside(x, y) or (x, y) in OBSTACLES


def find_path(target_x: int, target_y: int) -> list[tuple[int, int]] | None:
    """用 BFS（广度优先搜索）和二叉树广度优先类似，像一个水波散开寻找路径
    在 6×6 栅格上求一条从起点到目标的最短路径。

    parents 字典兼作已访问集合，避免重复入队。
        target_x: 目标行号（0~5）。
        target_y: 目标列号（0~5）。
    Returns:
        list[tuple[int, int]] | None:
            成功时返回按行走顺序排列的完整路径（含起点和终点），
            例如 [(0,0), (1,0), (2,0), (2,1)]，长度 = 步数 + 1；
            起点或目标本身不可通行（越界 / 障碍物），或根本搜不到目标时返回 None。

    Notes:
        - 起点 = 终点 时直接返回单点路径 [start]；
        - 邻居扩展顺序由 DIRECTIONS 决定，多条等长最短路时选择哪条是确定的，
          但依赖 DIRECTIONS 的顺序（当前为 下→右→上→左）。
    """
    if is_blocked(START_X, START_Y) or is_blocked(target_x, target_y):
        return None
    start = (START_X, START_Y)
    goal = (target_x, target_y)
    if start == goal:
        return [start]
    # parents[节点] = 它是从哪个节点走过来的；起点的父节点记为 None。
    # 该字典同时充当 visited 集合，只要节点在里面就说明已入队/已访问。
    parents= {start: None}
    queue= deque([start])
    while queue:
        current = queue.popleft()
        for delta_x, delta_y in DIRECTIONS:
            neighbor = (current[0] + delta_x, current[1] + delta_y)
            # 已访问过 或 不可通行 → 跳过
            if neighbor in parents or is_blocked(neighbor[0], neighbor[1]):
                continue
            parents[neighbor] = current
            if neighbor == goal:
                # 一旦扩展到终点就立即回溯：从终点沿 parents 一路走回起点，再反转成正向路径。
                nodes = []
                node= goal
                while node is not None:
                    nodes.append(node)
                    node = parents[node]
                nodes.reverse()
                return nodes
            queue.append(neighbor)
    return None


def format_path(points: list[tuple[int, int]]):
    """把路径点列表格式化成便于人眼阅读的字符串，只用于控制台展示。
    points: 路径点列表，元素为 (x, y) 元组，按行走顺序排列。
    Returns:
        str: 形如 "[(0,0),(1,0),(2,0)]" 的字符串。
    """
    return "[" + ",".join(f"({x},{y})" for x, y in points) + "]"


# 2. JSON 文本工具：从脏输出里提取 JSON 对象、校验并兜底提取目标坐标
def iter_json_objects(text):
    """遍历一段文本里出现的所有“可独立解析”的 JSON 对象（生成器）。

    大模型常把 JSON 包在 Markdown 代码块、解释文字或横幅里，json.loads 整体解析会失败；
    这里用 JSONDecoder.raw_decode 从每个 “{” 处尝试解析一个对象，解析成功就产出，
    失败就把指针往后挪一个字符继续找，因此能兼容“JSON 前后带噪声”的输出。
        text: 待扫描的任意文本（模型输出 / 小车回包）。

    Yields:
        object: 每个成功解析出来的 JSON 值（可能是 dict/list/str/number 等，
                调用方通常只关心 dict，用 isinstance 过滤）。
    """
    decoder = json.JSONDecoder()
    index = 0
    length = len(text)
    while index < length:
        start = text.find("{", index)   # 从当前位置找下一个对象起点
        if start < 0:
            return
        try:
            value, end = decoder.raw_decode(text[start:])  # 从 “{” 开始尝试解析一个完整对象
        except json.JSONDecodeError:
            index = start + 1          # 解析失败：说明这个 “{” 不是对象开头，往后挪一位再试
            continue
        yield value
        index = start + end            # 解析成功：跳过已消费的字符，继续找下一个


def find_report_object(raw):
    """在小车回包的原始文本里找出“真正的报文对象”。
    车端回包可能带横幅、日志、多段 JSON；判定规则：
        1. 优先返回同时包含 "status" 和 "path" 两个键的 dict（这是协议规定的报文）；
        2. 如果没有完全匹配的，就退而求其次返回第一个 dict（便于后续校验给出具体错误）；
        3. 整段文本里一个 dict 都没有，返回 None。
        raw: 小车回传的原始文本（可能混有多行 JSON 和噪声）。
    Returns:
        dict | None: 找到的报文对象；None 表示文本里没有 JSON 对象。
    """
    fallback = None
    for value in iter_json_objects(raw):
        if not isinstance(value, dict):
            continue
        if fallback is None:
            fallback = value           # 记录第一个 dict 作为兜底
        if "status" in value and "path" in value:
            return value               # 严格匹配协议字段，立即返回
    return fallback


def validate_target_object(value):
    """校验一个“目标坐标 JSON 对象”是否合法，并返回坐标元组。

    校验顺序及对应的异常：
        1. 必须同时有 target_x / target_y 字段         → 缺字段      → InvalidTarget
        2. 两个值必须是 JSON 整数（type(x) is int，布尔值会被排除）→ 非整数 → InvalidTarget
        3. 特例：(-1, -1) 是模型约定的“无法确定目标”哨兵值 → UncertainTarget
        4. 必须在 MIN_COORDINATE ~ MAX_COORDINATE 内     → 越界        → InvalidTarget
    value: 已从文本里解析出来的 dict，例如 {"target_x": 3, "target_y": 2}。

    Returns:
        tuple[int, int]: 合法时返回 (x, y) 两个整数。

    Raises:
        InvalidTarget: 字段缺失 / 类型不对 / 数值越界。
        UncertainTarget: 坐标是 (-1, -1)，即模型明确表示无法确定目标。
    """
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


def extract_bare_fields(text):
    """兜底解析：模型漏写花括号、只写了 target_x: 3 / target_y: 2 字段时，强行提取坐标。

    两步保证“宁可判非法，也不误提取”：
        1. 先把所有 target_x / target_y 字段从文本里删掉；
        2. 再把无害字符（空白、标点、括号、引号）删掉；
        3. 若还有剩余字符，说明是解释文字，返回 None（不冒险）；
           若清空后恰好凑齐 x、y 两个字段，则按与 validate_target_object 相同的规则校验。
    Args:
        text: 大模型输出的原始文本。
    Returns:
        tuple[int, int] | None: 成功提取时返回 (x, y)；文本里没有裸字段、字段不全、
        或残留解释文字时返回 None。

    Raises:
        UncertainTarget: 裸字段拼出的坐标是 (-1, -1)。
        InvalidTarget: 裸字段坐标越界。
    """
    if not FIELD_PATTERN.search(text):
        return None
    remainder = FIELD_PATTERN.sub("", text)
    remainder = BARE_ALLOWED_PATTERN.sub("", remainder)
    if remainder:
        return None
    values = {}
    for match in FIELD_PATTERN.finditer(text):
        values[match.group(1).lower()] = int(match.group(2))   # group(1) 是 x 或 y，group(2) 是数字
    if "x" not in values or "y" not in values:
        return None
    x = values["x"]
    y = values["y"]
    if x == -1 and y == -1:
        raise UncertainTarget("无法确定目标")
    if not (MIN_COORDINATE <= x <= MAX_COORDINATE and MIN_COORDINATE <= y <= MAX_COORDINATE):
        raise InvalidTarget(f"坐标超出范围: x={x}, y={y}")
    return x, y


def extract_target(raw):
    """从大模型的一次原始输出中，解析出唯一合法的目标坐标。

    解析策略（按优先级）：
        1. 扫描文本里所有 JSON 对象，挑出含 target_x/target_y 的做校验；
           - 出现多个“不同”的合法目标 → 判为非法（避免模型前后矛盾）；
           - 只有一个合法目标 → 直接返回；
        2. 没有合法目标但有错误记录 → 抛出第一条错误（UncertainTarget 优先保留语义）；
        3. 文本里出现“无法确定 / 不知道 / 无法识别”等说法 → UncertainTarget；
        4. 尝试裸字段兜底 extract_bare_fields；
        5. 都不行 → InvalidTarget。
    raw: 大模型返回的原始字符串（可能带 Markdown、解释文字、多个 JSON）。

    Returns:
        tuple[int, int]: 解析成功的目标坐标 (x, y)，已保证在 0~5 内。

    Raises:
        InvalidTarget: 输出不是字符串 / 为空 / 格式错误 / 多个矛盾目标 / 找不到合法目标。
        UncertainTarget: 模型明确表示无法确定目标。
    """
    if not isinstance(raw, str):
        raise InvalidTarget("输出不是字符串")
    text = raw.strip()
    if not text:
        raise InvalidTarget("输出为空")
    targets= []
    errors= []
    for value in iter_json_objects(text):
        if not isinstance(value, dict):
            continue
        # 只关心“长得像目标”的对象，其它 JSON（例如回显的示例）直接跳过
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


# 3. 大模型层
def call_mock_llm(user_message):
    """

    处理优先级：
        0. 若 SCRIPTED_OUTPUTS 非空 → 直接弹出剧本里的下一条输出（模拟模型抽风）；
        1. 从 "用户指令：xxx" 里取出真正的指令文本；
        2. “第 N 行第 M 列” → (N-1, M-1)（人类 1 基 → 程序 0 基）；
        3. 括号 / “坐标”前缀 / 裸坐标 三种带坐标写法；
        4. 方位关键词表 KEYWORD_TARGETS；
        5. 含糊词（随便 / 不知道 …）→ 输出 (-1,-1) 哨兵，交给上层判“无法确定”；
        6. 以上都不命中 → 返回一句自然语言“不确定”，上层解析后同样判为无法确定。
    user_message: 完整的用户消息，形如 "用户指令：去迷宫右下角"（由 plan_target 拼好）。

    Returns:
        str: 一个 JSON 字符串（如 '{"target_x": 5, "target_y": 5}'），
             或一句自然语言兜底话术（会被 extract_target 判为无法确定目标）。
    """
    if SCRIPTED_OUTPUTS:
        return SCRIPTED_OUTPUTS.pop(0)   # 自检用：按剧本顺序返回，模拟模型的各种输出
    match = INSTRUCTION_PATTERN.search(user_message)
    # 有“用户指令：”前缀就取冒号后的部分，并只保留第一行（重试时后面会附错误说明）
    instruction = match.group(1).strip().splitlines()[0].strip() if match else user_message.strip()
    row_column = ROW_COLUMN_PATTERN.search(instruction)
    if row_column is not None:
        return json.dumps(
            {
                "target_x": int(row_column.group(1)) - 1,   # “第 1 行” → x = 0
                "target_y": int(row_column.group(2)) - 1,   # “第 1 列” → y = 0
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
        return '{"target_x": -1, "target_y": -1}'   # 约定：(-1,-1) = 无法确定目标
    return "我不确定目标位置，请告诉我具体坐标或方位。"


def load_env_file(path):
    """把 .env 文件里的 KEY=VALUE 逐行载入 os.environ（简易 dotenv 实现）。

    规则：
        - 文件不存在或路径为 None → 静默跳过（不报错）；
        - 空行、# 注释行 → 跳过；
        - 允许行首 "export "（shell 风格）；
        - 只有含 "=" 的行才处理，按第一个 "=" 切分（值里可以再含 "="）；
        - 成对的单/双引号会被去掉；
        - 已存在的环境变量不会被覆盖（环境变量优先级高于 .env 文件）。
    path: .env 文件的路径；None 表示不加载任何文件。

    Returns:
        None: 只产生副作用（修改 os.environ），没有返回值。
    """
    if not path or not os.path.exists(path):
        return
    # utf-8-sig：兼容 Windows 记事本保存时可能带上的 BOM 头
    with open(path, "r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)   # 只按第一个 "=" 切，值里允许出现 "="
            key = key.strip()
            value = value.strip()
            # 去掉成对的引号（例如 BRAIN_LLM_API_KEY="sk-xxx"）
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key and key not in os.environ:   # 不覆盖已存在的环境变量
                os.environ[key] = value

# ----------------------------------------------------------------
def call_real_llm(args: argparse.Namespace, system_prompt: str, user_message: str) -> str:
    """调用真实的 OpenAI 兼容 /chat/completions 接口，返回模型输出的文本内容。

    请求构造：
        POST {base_url}/chat/completions
        Authorization: Bearer {api_key}
        messages = [system_prompt, user_message]，temperature=0（尽量确定性输出）。

    重试策略：
        - 网络类错误（URLError / 超时 / OSError）和响应解析错误
          （JSONDecodeError / KeyError / IndexError / TypeError）→ 共尝试 2 次，中间 sleep 1 秒；
        - HTTPError（4xx/5xx，如 Key 无效、限流）→ 不重试，直接抛 RuntimeError。

    Args:
        args: 命令行参数对象，这里用到 args.api_key（密钥）、
              args.base_url（兼容接口根地址）、args.model（模型名）。
        system_prompt: 系统提示词，负责约定坐标语义与严格 JSON 输出格式（本文件传 SYSTEM_PROMPT）。
        user_message: 用户消息，形如 "用户指令：去迷宫右下角"；重试时还会附加上一次的错误原因。

    Returns:
        str: 模型回复的 content 文本，例如 '{"target_x":5,"target_y":5}'。

    Raises:
        RuntimeError: 缺少 API Key、HTTP 错误、重试后仍请求失败、响应结构异常。
    """
    if not args.api_key:
        raise RuntimeError("需要配置 BRAIN_LLM_API_KEY")
    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": args.model,                       # 模型名，例如 qwen-plus / deepseek-flash
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0.0,                        # 温度 0：让模型输出尽量稳定、可复现
        "max_tokens": 128,                         # 输出上限：目标只是一行短 JSON，128 足够且省时
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    last_error: Exception | None = None
    for attempt in range(2):                       # 最多尝试 2 次（1 次正常 + 1 次重试）
        try:
            request = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(request, timeout=30.0) as response:   # 30 秒连接/读取超时
                body = response.read().decode("utf-8")
            parsed = json.loads(body)
            content = parsed["choices"][0]["message"]["content"]   # OpenAI 兼容响应结构
            if not isinstance(content, str):
                raise RuntimeError("大模型响应内容类型异常")
            return content
        except urllib.error.HTTPError as exc:
            # 4xx/5xx 通常是配置或额度问题，重试无意义，直接失败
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
                time.sleep(1.0)                   # 第一次失败：等 1 秒再重试一次
    raise RuntimeError(f"请求失败: {last_error}")


def call_llm(args: argparse.Namespace, system_prompt: str, user_message: str) -> str:
    """大模型调用的统一入口

    Args:
        args: 命令行参数对象；关键字段是 args.llm，取值 "mock" 或 "openai"。
        system_prompt: 系统提示词（真实接口会用到，Mock 模型不看它）。
        user_message: 用户消息 / 指令文本。

    Returns:
        str: 模型（或 Mock 规则）输出的原始文本。
    """
    if args.llm == "mock":
        return call_mock_llm(user_message)
    return call_real_llm(args, system_prompt, user_message)


def plan_target(args: argparse.Namespace, instruction: str) -> tuple[int, int]:
    """把一句中文指令“规划”成合法目标坐标：调用大模型 + 解析 + 失败重试。

    重试机制（最多 3 轮）：
        - 第 1 轮失败（InvalidTarget：格式/越界/多目标…）后，
          把“上一次的错误原因 + 上一次的原始输出”回写给模型，要求它改正；
        - 第 2 轮再失败，同样带错误信息再试第 3 轮；
        - UncertainTarget（语义上无法确定目标）不重试，直接抛给上层。

    Args:
        args: 命令行参数对象（透传给 call_llm 决定用 Mock 还是真实模型）。
        instruction: 用户原始中文指令，例如 "去迷宫右下角" / "小车走到坐标(5,5)"。

    Returns:
        tuple[int, int]: 解析成功的目标坐标 (x, y)，范围保证在 0~5。

    Raises:
        InvalidTarget: 指令为空、3 轮都解析失败。
        UncertainTarget: 模型明确表示无法确定目标（不重试）。
        RuntimeError: 大模型调用/网络失败（由 call_real_llm 抛出）。
    """
    text = instruction.strip()
    if not text:
        raise InvalidTarget("指令为空")
    # 统一给用户指令加上“用户指令：”前缀，便于 Mock 正则提取，也让模型更明确这是待转换的指令
    user_message = f"用户指令：{text}"
    last_error: Exception | None = None
    for attempt in range(3):                       # 最多 3 轮：首次 + 两次纠错重试
        raw = call_llm(args, SYSTEM_PROMPT, user_message)
        try:
            return extract_target(raw)
        except UncertainTarget:
            raise                              # 语义上无法确定，重试没意义
        except InvalidTarget as exc:
            last_error = exc
            if attempt < 2:
                # 纠错重试：把错误原因和上次输出告诉模型，要求严格只输出 JSON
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


# 4. 传输层：把目标坐标送给小车（Mock / TCP / 串口），并取回 JSON 回包
def build_c_output(status: str, points: list[tuple[int, int]]) -> str:
    """按 C 端（小车）的上报协议，拼出一段“上报 JSON”文本（Mock 传输层专用）。

    生成格式（带横幅 + 缩进 4 的 JSON，模拟真实车端 stdout 的样子）：
        ===== 上报JSON =====
        {
            "path": [{"x": 0, "y": 0}, ...],
            "status": "running"
        }

    Args:
        status: 状态字，只能是 STATUS_RUNNING("running") 或 STATUS_FAIL("fail")。
        points: 路径点列表 [(x, y), ...]；fail 时传空列表 []。

    Returns:
        str: 可直接被 parse_report() 解析的上报文本。
    """
    payload = {"path": [{"x": x, "y": y} for x, y in points], "status": status}
    return "===== 上报JSON =====\n" + json.dumps(payload, ensure_ascii=False, indent=4)


def send_mock(target: tuple[int, int]) -> str | None:
    """Mock 传输层：不连任何硬件，直接在本进程内用 BFS 模拟 C 端的行为并返回回包。

    这是没有小车硬件/联调服务器时的“假 C 端”，行为尽量贴近真实协议：
        - 能规划出路径 → 返回 {"status":"running","path":[...]}；
        - 目标被障碍物挡死 → 返回 {"status":"fail","path":[]}；
        - 还可通过全局 MOCK_SCENARIO 模拟各种故障，用于测试上层容错。

    Args:
        target: 目标坐标元组 (x, y)，由 plan_target 解析得到。

    Returns:
        str | None: 模拟的上报文本；MOCK_SCENARIO == "timeout" 时返回 None（模拟车端不回包）。

    Raises:
        RuntimeError: MOCK_SCENARIO == "send_error" 时抛出，模拟“下发失败/连接异常”。
    """
    if MOCK_SCENARIO == "send_error":
        raise RuntimeError("模拟发送失败")
    if MOCK_SCENARIO == "timeout":
        return None                                    # 模拟超时：不回包
    if MOCK_SCENARIO == "malformed":
        return "这不是合法 JSON"                        # 模拟回包不是 JSON
    if MOCK_SCENARIO == "unknown_status":
        return '{"status":"paused","path":[]}'         # 模拟协议里没有的状态字
    if MOCK_SCENARIO == "fail":
        return build_c_output(STATUS_FAIL, [])         # 模拟目标不可达
    points = find_path(target[0], target[1])           # 正常场景：真的用 BFS 算一条路径
    if points is None:
        return build_c_output(STATUS_FAIL, [])
    return build_c_output(STATUS_RUNNING, points)


def drain_socket(sock: socket.socket) -> None:
    """把 TCP 缓冲区里“上一次残留 / 开机横幅”之类的脏数据读空丢弃。

    做法：把超时设得很短（0.05 秒），循环 recv 直到超时或对端关闭。
    之所以要清空：TCP 是字节流，不复用连接时也可能残留 Banner；先清掉可避免
    它和本次真正的 JSON 回包粘在一起，导致协议解析被干扰。

    Args:
        sock: 已建立的 socket 连接对象（会被修改 timeout 设置）。

    Returns:
        None: 只产生副作用（读空缓冲区）。
    """
    sock.settimeout(0.05)
    while True:
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            return                           # 没数据了 → 缓冲区已空
        except OSError:
            return                           # 套接字已关闭/异常 → 直接返回，交给后续逻辑处理
        if not chunk:
            return                           # 对端关闭连接（空包）→ 返回


def receive_socket_report(sock: socket.socket, timeout: float) -> str | None:
    """在一条 TCP 连接上持续接收，直到拼出一个完整的 JSON 报文或超时。

    为什么不能“recv 一次就返回”：TCP 是字节流，原样不保留消息边界，
    一条 JSON 报文可能被拆成多个 TCP 分段（例如多行格式化 JSON），也可能一次收到多段。
    因此这里的策略是：边收边往 buffer 里追加，每收到一块就用 find_report_object 探测
    是否已经能解析出 JSON 对象；能解析就认为“一帧到齐”，返回累计文本。
    若一直收不齐，则到达 deadline 后返回 None（上层判为超时）。

    Args:
        sock: 已建立的 socket 连接对象。
        timeout: 本次等待回包的总时长（秒），从函数进入时开始计时。

    Returns:
        str | None: 已收齐的原始文本（可能含横幅等噪声，交由 parse_report 再解析）；
                    None 表示超时仍未收到可直接解析的报文。

    Raises:
        RuntimeError: socket 接收出错（OSError）或对端断开连接（收到空包）。
    """
    deadline = time.monotonic() + timeout          # 用单调时钟算截止时间，避免系统校时影响
    buffer = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None                            # 超时
        sock.settimeout(remaining)                 # 每次 recv 只等到总截止时间
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            return None
        except OSError as exc:
            raise RuntimeError(f"TCP 接收失败: {exc}") from exc
        if not chunk:
            raise RuntimeError("TCP 连接已断开")
        buffer.extend(chunk)
        text = buffer.decode("utf-8", errors="replace")   # 容错解码，避免半截中文报错
        if find_report_object(text) is not None:          # 能解析出 JSON 对象 → 视为一帧完整
            return text


def send_tcp(args: argparse.Namespace, target: tuple[int, int]) -> str | None:
    """TCP 传输层：每次任务建立一条短连接，发送目标坐标，再等待 JSON 回包。

    下发格式：{"target_x":5,"target_y":5} + "\\n"（MESSAGE_END），紧凑 JSON 减少字节数。
    流程：连接（3 秒超时） → 清空残留数据 → 发送 → 接收一帧 → finally 关连接。

    Args:
        args: 命令行参数对象，用到：
              - args.tcp_host: 小车/联调服务器 IP；
              - args.tcp_port: 端口；
              - args.timeout : 等待回包的秒数。
        target: 目标坐标元组 (x, y)。

    Returns:
        str | None: 小车回包原始文本；None 表示等包超时（上层判为 timeout）。

    Raises:
        RuntimeError: 建立 TCP 连接失败、发送/接收过程中底层 socket 出错、对端断连。
    """
    try:
        sock = socket.create_connection((args.tcp_host, args.tcp_port), timeout=3.0)
    except OSError as exc:
        raise RuntimeError(f"TCP 连接失败: {exc}") from exc
    try:
        drain_socket(sock)                         # 先清空可能存在的横幅/残留数据
        # separators=(",", ":") → 去掉 JSON 里的空格，让报文更紧凑
        payload = json.dumps({"target_x": target[0], "target_y": target[1]}, separators=(",", ":"))
        sock.sendall((payload + MESSAGE_END).encode("utf-8"))   # 末尾补换行作为分帧结束符
        return receive_socket_report(sock, args.timeout)
    finally:
        sock.close()                               # 无论成功失败都关闭连接（短连接模型）


def send_serial(args: argparse.Namespace, target: tuple[int, int]) -> str | None:
    """串口传输层：通过 pyserial 打开串口，发送目标坐标，再逐字节读回 JSON。

    与 TCP 版的区别：
        - pyserial 是可选依赖，只有选 serial 模式才 import，缺库时给出明确提示；
        - 串口读取用 read(1) 逐字节 + 0.05 秒读超时，累积到能解析出 JSON 对象为止；
        - 同样在 finally 里关闭串口，保证异常时释放硬件资源。

    Args:
        args: 命令行参数对象，用到：
              - args.serial_port: 串口号（如 COM3）；
              - args.baudrate   : 波特率（如 115200）；
              - args.timeout    : 等待回包的秒数。
        target: 目标坐标元组 (x, y)。

    Returns:
        str | None: 小车回包原始文本；None 表示超时没收到完整报文。

    Raises:
        RuntimeError: 未安装 pyserial、串口打不开、或读写过程出错。
    """
    try:
        import serial                              # 延迟导入：不用串口模式时无需安装 pyserial
    except ImportError as exc:
        raise RuntimeError("串口功能需要先安装 pyserial") from exc
    try:
        port = serial.Serial(port=args.serial_port, baudrate=args.baudrate, timeout=0.05)
    except Exception as exc:
        raise RuntimeError(f"串口打开失败: {exc}") from exc
    try:
        payload = json.dumps({"target_x": target[0], "target_y": target[1]}, separators=(",", ":"))
        port.write((payload + MESSAGE_END).encode("utf-8"))   # 下发目标坐标（换行结尾）
        port.flush()                                          # 确保数据真正写出
        deadline = time.monotonic() + args.timeout
        buffer = bytearray()
        while time.monotonic() < deadline:
            chunk = port.read(1)                 # 逐字节读：最稳，缺点是一一读取较慢
            if chunk:
                buffer.extend(chunk)
                text = buffer.decode("utf-8", errors="replace")
                if find_report_object(text) is not None:   # 凑齐一个 JSON 对象 → 返回
                    return text
        return None                              # 超时
    except Exception as exc:
        raise RuntimeError(f"串口通信失败: {exc}") from exc
    finally:
        port.close()                             # 兜底关闭串口


def send_target(args: argparse.Namespace, target: tuple[int, int]) -> str | None:
    """传输层统一入口：按 args.transport 把目标坐标分发到 Mock / TCP / 串口。

    Args:
        args: 命令行参数对象；这里只用 args.transport，
              取值 "mock"、"tcp"、"serial"（其它值一律按串口处理）。
        target: 目标坐标元组 (x, y)。

    Returns:
        str | None: 对应传输通道返回的原始回包文本；None 表示超时。

    Raises:
        RuntimeError: 对应通道的连接/收发/配置错误（由具体 send_* 函数抛出）。
    """
    if args.transport == "mock":
        return send_mock(target)
    if args.transport == "tcp":
        return send_tcp(args, target)
    return send_serial(args, target)


# =============================================================================
# 5. 协议解析与主流程编排：理解 → 下发 → 解析回包 → 中文反馈
# =============================================================================
def parse_report(raw: str) -> tuple[str, list[tuple[int, int]]]:
    """解析并严格校验小车回传的报文，返回 (状态, 路径点列表)。

    校验规则（任一不满足都抛 ValueError，由上层翻译成“回传格式异常”反馈）：
        1. 必须能在文本里找到一个 JSON 对象（find_report_object）；
        2. status 必须是字符串且只能是 "running" / "fail"；
        3. path 必须是数组；数组每个元素必须是含整数 x/y 的 dict；
        4. path 中每个坐标都必须在 0~5 范围内；
        5. 语义一致性：fail 的 path 必须为空；running 的 path 不能为空。

    Args:
        raw: 小车回传的原始文本（可能含横幅噪声、格式化 JSON）。

    Returns:
        tuple[str, list[tuple[int, int]]]:
            第 1 项是状态字（"running" 或 "fail"）；
            第 2 项是路径点列表 [(x, y), ...]，fail 时为空列表。

    Raises:
        ValueError: 找不到 JSON / 状态未知 / path 结构或类型不对 / 坐标越界 / 状态与路径矛盾。
    """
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
    """一条用户指令的完整处理流水线，也是所有交互入口共用的核心函数。

    流水线：
        1. plan_target()  ：调大模型把中文指令解析成目标坐标 (target_x, target_y)；
        2. send_target()  ：按传输方式把坐标下发给小车，拿到原始回包；
        3. parse_report() ：校验并解析回包，得到 (status, path)；
        4. 根据 status 生成给用户看的中文反馈。

    返回的“结果类别”是给调用方判断成败用的机器码：
        "running"        小车已有路径/已在目标点（正常）
        "fail"           目标不可达（业务上的失败，但流程正常）
        "invalid"        指令无法理解 / 无法确定目标
        "llm_error"      大模型调用失败（网络、Key、接口）
        "transport_error" 与小车通信失败（连不上、串口打不开、发送异常）
        "timeout"        等小车回包超时
        "protocol_error" 小车回包格式/协议不符合约定

    Args:
        args: 命令行参数对象，透传给 plan_target / send_target（含模型与传输配置、timeout）。
        instruction: 用户输入的一条中文指令，例如 "去迷宫右下角"。

    Returns:
        tuple[str, str]: (结果类别, 中文反馈文本)。中文反馈直接打印给用户。
    """
    # —— 第 1 步：自然语言 → 目标坐标 ——
    try:
        target = plan_target(args, instruction)
    except UncertainTarget:
        return "invalid", "无法确定目标位置，请给出具体坐标或方位。"
    except InvalidTarget as exc:
        return "invalid", f"无法理解这条指令：{exc}。请直接给出坐标或方位。"
    except RuntimeError as exc:
        return "llm_error", f"大模型调用失败：{exc}。请检查网络或 API 配置后重试。"
    # —— 第 2 步：把坐标下发给小车（Mock/TCP/串口）——
    try:
        raw_report = send_target(args, target)
    except RuntimeError as exc:
        return "transport_error", f"通信失败：{exc}。请检查连接后重试。"
    if raw_report is None:
        return "timeout", f"小车未在 {args.timeout:g} 秒内响应，请检查连接后重试。"
    # —— 第 3 步：校验并解析回包 ——
    try:
        status, points = parse_report(raw_report)
    except ValueError as exc:
        return "protocol_error", f"小车回传数据格式异常：{exc}。已记录原始报文。"
    # —— 第 4 步：把业务结果翻译成中文反馈 ——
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
    """交互式 REPL 主循环：打印横幅 → 反复读指令 → 处理 → 打印反馈，直到退出。

    支持的交互命令：
        - 空行        → 提示后继续；
        - q/quit/exit/退出 → 退出循环；
        - help/帮助/?      → 打印 HELP_TEXT；
        - 其它文本    → 走 process_instruction 完整流水线。

    Args:
        args: 已由 prepare_settings 补全的完整参数对象。

    Returns:
        int: 进程退出码，正常退出返回 0。

    Notes:
        读输入被 Ctrl+C / Ctrl+D（EOFError / KeyboardInterrupt）中断时按正常退出处理。
    """
    llm_text = "MockLLM 离线模式" if args.llm == "mock" else f"OpenAI 兼容接口 {args.base_url} 模型 {args.model}"
    # 把传输方式翻译成人能看懂的一行描述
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
        if text.lower() in QUIT_COMMANDS:      # 退出词（大小写不敏感，兼容 Q/QUIT）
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
            # 兜底：任何没预料到的异常都不让整个 REPL 崩掉
            print(f"[大脑] 内部错误：{exc}")
            continue
        print()
        print(f"[大脑] {message}")
        print()
    print("已退出，再见。")
    return 0


def run_once(args: argparse.Namespace, instruction: str) -> int:
    """单次执行模式（--once）：处理一条指令、打印反馈后立即退出，适合脚本/CI 调用。

    Args:
        args: 已补全的命令行参数对象。
        instruction: 要执行的那条中文指令（来自 --once 参数值）。

    Returns:
        int: 退出码。结果为 "running" 或 "fail"（业务正常）返回 0，其它错误类别返回 1。
    """
    kind, message = process_instruction(args, instruction)
    print(message)
    return 0 if kind in ("running", "fail") else 1


def run_selftest() -> int:
    """内置自检：不联网、不接触硬件，用 Mock 模型 + Mock 传输跑 10 个典型场景。

    每个用例 = (用例名, 用户指令, 预置模型输出剧本, Mock 传输场景, 期望结果类别, 期望反馈关键词)。
    通过条件：结果类别完全一致，且反馈文本里包含所有期望关键词。
    自检前后会清理 SCRIPTED_OUTPUTS 并把 MOCK_SCENARIO 复位为 "normal"。

    Returns:
        int: 全部用例通过返回 0，否则返回 1（便于 CI / 命令行判断）。
    """
    global MOCK_SCENARIO                       # 自检要改写全局故障开关
    # 手工构造一个 Namespace，等价于命令行参数的默认值集合；llm/transport 都锁成 mock
    args = argparse.Namespace(
        llm=model=ChatDeepseek(),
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
    # 用例表字段含义依次为：
    #   名称、用户指令、SCRIPTED_OUTPUTS 剧本（None=按 Mock 规则正常推理）、
    #   MOCK_SCENARIO 故障场景、期望结果类别、反馈中必须出现的关键词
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
            SCRIPTED_OUTPUTS.extend(scripted)   # 装入本用例的“模型剧本”
        MOCK_SCENARIO = scenario                # 装本次传输层故障场景
        print(f"\n[自检] {name}")
        print(f"用户指令: {instruction}")
        kind, message = process_instruction(args, instruction)
        print(f"结果类别: {kind}")
        print(f"反馈: {message}")
        ok = kind == expected_kind and all(keyword in message for keyword in keywords)
        print("结果: PASS" if ok else "结果: FAIL")
        if ok:
            passed += 1
    SCRIPTED_OUTPUTS.clear()                    # 复位全局状态，避免污染后续真实运行
    MOCK_SCENARIO = "normal"
    print("\n" + "=" * 60)
    print(f"自检结果: {passed}/{len(cases)} 通过")
    print("=" * 60)
    return 0 if passed == len(cases) else 1


# =============================================================================
# 6. 入口层：命令行参数 → 环境变量/配置文件 → 分发到自检 / 单次 / 交互模式
# =============================================================================
def build_argument_parser() -> argparse.ArgumentParser:
    """定义并返回命令行参数解析器。

    所有参数的默认值都是 None（--selftest 除外），表示“用户没在命令行指定”，
    真正的默认值在 prepare_settings() 里按“环境变量 → 内置默认值”的顺序补全。

    参数一览（括号内为对应环境变量）：
        --selftest            运行内置自检后退出（不需要其它配置）
        --once 指令            执行一条指令后退出
        --llm                 大模型提供方 mock/openai（BRAIN_LLM_PROVIDER）
        --base-url            OpenAI 兼容接口地址（BRAIN_LLM_BASE_URL）
        --model               模型名称（BRAIN_LLM_MODEL）
        --api-key             API Key（BRAIN_LLM_API_KEY / DASHSCOPE_API_KEY / OPENAI_API_KEY）
        --transport           通信方式 mock/tcp/serial（BRAIN_TRANSPORT）
        --tcp-host / --tcp-port    TCP 主机与端口（BRAIN_TCP_HOST / BRAIN_TCP_PORT）
        --serial-port / --baudrate 串口号与波特率（BRAIN_SERIAL_PORT / BRAIN_BAUDRATE）
        --timeout             等待小车回包的超时秒数（BRAIN_REPORT_TIMEOUT）
        --env-file            指定 .env 文件路径（默认脚本同目录下的 .env）
        --version             打印版本号后退出

    Returns:
        argparse.ArgumentParser: 解析器对象，调用其 parse_args() 即得 Namespace。
    """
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
    """补齐配置：先加载 .env，再把命令行没指定的参数按优先级填上默认值。

    优先级：命令行参数 > 环境变量（含 .env 文件载入的）> 内置默认值。
    另外有一处“智能推断”：若用户既没给 --llm 也没设 BRAIN_LLM_PROVIDER，
    则检查环境里有没有任意一个 API Key —— 有就自动用 openai，没有就自动用 mock，
    这样“复制个 .env 填 Key”就能直接用真实模型，不填也能离线跑。

    Args:
        args: parse_args() 得到的参数对象；其中未指定的字段值为 None。

    Returns:
        argparse.Namespace: 同一个对象（原地补全后返回），保证后续代码拿到的字段都有值。
    """
    # 确定 .env 路径：命令行 --env-file 优先，否则用脚本所在目录下的 .env
    env_file = args.env_file or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    load_env_file(env_file)
    if args.llm is None:
        provider = os.environ.get("BRAIN_LLM_PROVIDER", "").strip().lower()
        if not provider:
            # 没显式指定提供方：有任意 Key 就用真实模型，否则退回 Mock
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
        # 支持三种常见的 Key 环境变量名，按顺序取第一个非空的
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
    """程序主入口：解析参数 → 按模式分发（自检 / 单次 / 交互）。

    分发规则：
        1. 带 --selftest → run_selftest()（不需要读模型/传输配置，直接跑）；
        2. 否则先 prepare_settings() 补全配置；
        3. 带 --once → run_once() 执行一条后退出；
        4. 都没有 → run_interactive() 进入 REPL。

        argv: 命令行参数列表（不含程序名）。None 表示使用 sys.argv[1:]，
              显式传入时便于单元测试模拟命令行。

    Returns:
        int: 进程退出码（0 成功，非 0 失败），由文件末尾的 SystemExit 返回给操作系统。
    """
    parser = build_argument_parser()
    args = parser.parse_args(argv)
    if args.selftest:
        return run_selftest()
    args = prepare_settings(args)
    if args.once is not None:
        return run_once(args, args.once)
    return run_interactive(args)


if __name__ == "__main__":
    # 作为脚本运行时才执行；被 import 时不会启动交互循环（但 import 本身仍会读 config.yml）
    raise SystemExit(main())
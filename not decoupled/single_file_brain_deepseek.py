"""小车大脑端（DeepSeek 版）。

用户说一句中文指令，交给 DeepSeek 解析成 6x6 迷宫里的目标坐标，
再通过本地模拟或 TCP 发给小车，最后把结果用中文提示出来。

坐标约定：左上角 (0,0)，x 向下表示行，y 向右表示列，范围 0~5，右下角是 (5,5)。

运行：
    python single_file_brain_deepseek.py
    python single_file_brain_deepseek.py --once "去迷宫右下角"
    python single_file_brain_deepseek.py --transport tcp --port 9000
    python single_file_brain_deepseek.py --selftest
"""
import argparse
import json
import os
import re
import socket
import time
from collections import deque

import yaml
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_deepseek import ChatDeepSeek

# 读取地图配置。config.yml 里现在是大写键名，这里大写小写都认一下
with open("config.yml", "r", encoding="utf-8") as f:
    conf = yaml.safe_load(f)

GRID_SIZE = int(conf.get("grid_size", conf.get("GRID_SIZE", 6)))
MIN_COORD = int(conf.get("min_coordinate", conf.get("MIN_COORDINATE", 0)))
MAX_COORD = int(conf.get("max_coordinate", conf.get("MAX_COORDINATE", 5)))
START = (
    int(conf.get("start_x", conf.get("START_X", 0))),
    int(conf.get("start_y", conf.get("START_Y", 0))),
)
# 障碍物统一转成 (x, y) 元组，后面直接判断在不在里面
OBSTACLES = set(tuple(point) for point in conf.get("obstacles", conf.get("OBSTACLES", [])))

# 四个邻居方向，依次是下、右、上、左
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))

# DeepSeek 模型名。config.yml 里的 model 字段是旧版离线实现用的，这里不用
MODEL_NAME = "deepseek-chat"

SYSTEM_PROMPT = (
    "你是小车的大脑，负责把用户的中文指令解析成 6x6 迷宫里的目标坐标。\n"
    "坐标约定：左上角是 (0,0)，x 向下表示行，y 向右表示列，范围 0~5，右下角是 (5,5)。\n"
    '只输出一行 JSON，格式像 {"target_x": 3, "target_y": 2}，不要输出别的文字。\n'
    '如果实在无法确定目标，就输出 {"target_x": -1, "target_y": -1}。'
)

HELP_TEXT = (
    "直接输入中文指令就行，比如：\n"
    "    去迷宫右下角\n"
    "    走到坐标(3,2)\n"
    "    回起点\n"
    "输入 help 看帮助，输入 q 退出。"
)

# 从模型输出里找 target_x、target_y 字段，允许前面带 Markdown、花括号之类的包装
TARGET_PATTERN = re.compile(r'"?target_x"?\s*[:：]\s*(-?\d+).*?"?target_y"?\s*[:：]\s*(-?\d+)', re.S)

# 从 C 端回包文本里截出 JSON 对象，兼容回包前面带横幅的情况
REPORT_PATTERN = re.compile(r"\{.*\}", re.S)


def is_inside(x, y):
    """判断坐标是否在地图范围内。"""
    return MIN_COORD <= x <= MAX_COORD and MIN_COORD <= y <= MAX_COORD


def is_blocked(x, y):
    """越界或者是障碍物就返回 True，表示不能走。"""
    return not is_inside(x, y) or (x, y) in OBSTACLES


def find_path(target_x, target_y):
    """用 BFS 找起点到目标的最短路径，走不到就返回 None。"""
    if is_blocked(START[0], START[1]) or is_blocked(target_x, target_y):
        return None
    start = (START[0], START[1])
    goal = (target_x, target_y)
    if start == goal:
        return [start]

    # parents 记下每个格子是从哪走过来的，同时也当已访问集合用
    parents = {start: None}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for dx, dy in DIRECTIONS:
            neighbor = (current[0] + dx, current[1] + dy)
            if neighbor in parents or is_blocked(neighbor[0], neighbor[1]):
                continue
            parents[neighbor] = current
            if neighbor == goal:
                path = []
                node = goal
                while node is not None:
                    path.append(node)
                    node = parents[node]
                path.reverse()
                return path
            queue.append(neighbor)
    return None


def format_path(points):
    """把路径转成 (0,0)->(1,0) 这种字符串，方便打印。"""
    return "->".join("(%d,%d)" % point for point in points)


def ask_deepseek(instruction):
    """把指令交给 DeepSeek，返回模型输出的原始文本。"""
    if not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("环境变量 DEEPSEEK_API_KEY 还没有设置")
    model = ChatDeepSeek(model=MODEL_NAME, temperature=0)
    reply = model.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content="用户指令：" + instruction),
        ]
    )
    return str(reply.content)


def parse_target(raw):
    """从模型输出里解析目标坐标，解析不出来就返回 None。"""
    match = TARGET_PATTERN.search(raw)
    if match is None:
        return None
    x = int(match.group(1))
    y = int(match.group(2))
    if x == -1 and y == -1:
        return None
    if is_inside(x, y):
        return (x, y)
    return None


def plan_target(instruction):
    """让 DeepSeek 解析目标坐标，最多问两次，还是不行就返回 None。"""
    for _ in range(2):
        target = parse_target(ask_deepseek(instruction))
        if target is not None:
            return target
    return None


def mock_report(target):
    """本地模拟 C 端，直接用 BFS 算出来的路径当回包。"""
    path = find_path(target[0], target[1])
    if path is None:
        return {"status": "fail", "path": []}
    return {"status": "running", "path": [{"x": x, "y": y} for x, y in path]}


def tcp_report(target, host, port, timeout):
    """把目标坐标发给 C 端，等它回一个 JSON 报文。"""
    with socket.create_connection((host, port), timeout=3.0) as sock:
        payload = json.dumps({"target_x": target[0], "target_y": target[1]}) + "\n"
        sock.sendall(payload.encode("utf-8"))
        deadline = time.time() + timeout
        buffer = ""
        while time.time() < deadline:
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                break
            if not chunk:
                break
            buffer += chunk.decode("utf-8", "replace")
            match = REPORT_PATTERN.search(buffer)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    continue  # 可能还没收完整，继续等
        raise RuntimeError("等待小车回包超时")


def read_report(report):
    """检查 C 端回包，返回 (状态, 路径点列表)。"""
    status = report.get("status")
    path = report.get("path")
    if status not in ("running", "fail"):
        raise ValueError("未知状态 " + repr(status))
    if not isinstance(path, list):
        raise ValueError("path 不是数组")
    points = [(int(point["x"]), int(point["y"])) for point in path]
    if status == "fail" and points:
        raise ValueError("fail 状态不应该有路径")
    if status == "running" and not points:
        raise ValueError("running 状态没有路径")
    return status, points


def format_result(status, points):
    """把回包结果翻译成中文提示。"""
    if status == "fail":
        return "目标点走不到，换一个目标试试。"
    if len(points) == 1:
        return "小车已经在目标点 (%d,%d) 了。" % points[0]
    return "已规划路线：%s，共 %d 步。" % (format_path(points), len(points) - 1)


def handle_instruction(instruction, transport, host, port, timeout):
    """处理一条指令：理解指令、下发给小车、解析回包、返回中文提示。"""
    try:
        target = plan_target(instruction)
    except RuntimeError as exc:
        return "调用 DeepSeek 失败：" + str(exc) + "，检查一下网络或者 API Key。"
    if target is None:
        return "没听懂要去哪里，换个说法，或者直接说坐标，比如 (3, 2)。"
    if target in OBSTACLES:
        return "目标点 (%d,%d) 是障碍物，请换一个。" % target

    try:
        if transport == "tcp":
            report = tcp_report(target, host, port, timeout)
        else:
            report = mock_report(target)
    except OSError as exc:
        return "连不上小车：" + str(exc)
    except RuntimeError as exc:
        return "通信失败：" + str(exc)

    try:
        status, points = read_report(report)
    except (KeyError, TypeError, ValueError) as exc:
        return "小车回包格式不对：" + str(exc)
    return format_result(status, points)


def run_selftest():
    """离线自检：只检查寻路、坐标解析和回包，不调用大模型。"""
    results = []

    def check(name, ok):
        results.append(ok)
        print(("通过 " if ok else "失败 ") + name)

    check("地图尺寸是 6x6", GRID_SIZE == 6 and MIN_COORD == 0 and MAX_COORD == 5)
    check("起点可以通行", not is_blocked(START[0], START[1]))
    check("能规划到右下角", find_path(5, 5) is not None)
    path = find_path(5, 5)
    check("路径首尾正确", bool(path) and path[0] == START and path[-1] == (5, 5))
    check("障碍物都不可走", all(is_blocked(x, y) for x, y in OBSTACLES))
    check("能解析目标坐标", parse_target('{"target_x": 3, "target_y": 2}') == (3, 2))
    check("能解析带 Markdown 的输出", parse_target('```json\n{"target_x": 5, "target_y": 5}\n```') == (5, 5))
    check("越界坐标会被拒绝", parse_target('{"target_x": 9, "target_y": 9}') is None)
    check("本地模拟回包可用", mock_report((5, 5))["status"] == "running")
    check("fail 回包能解析", read_report({"status": "fail", "path": []})[0] == "fail")
    print("自检结果：%d/%d 通过" % (sum(results), len(results)))
    return 0 if all(results) else 1


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="小车大脑端（DeepSeek 版）")
    parser.add_argument("--once", help="只执行一条指令，然后退出")
    parser.add_argument("--selftest", action="store_true", help="运行离线自检，不调用大模型")
    parser.add_argument("--transport", choices=("mock", "tcp"), default="mock", help="发送方式，默认本地模拟")
    parser.add_argument("--host", default="127.0.0.1", help="TCP 主机")
    parser.add_argument("--port", type=int, default=9000, help="TCP 端口")
    parser.add_argument("--timeout", type=float, default=5.0, help="等待回包的秒数")
    return parser.parse_args()


def main():
    """程序入口。"""
    args = parse_args()
    if args.selftest:
        return run_selftest()
    if args.once:
        print(handle_instruction(args.once, args.transport, args.host, args.port, args.timeout))
        return 0
    print("小车大脑端（DeepSeek 版），输入 help 看帮助，输入 q 退出。")
    while True:
        try:
            instruction = input("请输入指令 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not instruction:
            continue
        if instruction.lower() in ("q", "quit", "exit", "退出"):
            break
        if instruction in ("help", "帮助", "?"):
            print(HELP_TEXT)
            continue
        print(handle_instruction(instruction, args.transport, args.host, args.port, args.timeout))
    print("已退出。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
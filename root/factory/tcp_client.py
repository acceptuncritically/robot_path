"""
发出去：{"target_x":5,"target_y":5}   （紧凑单行 JSON，末尾加换行）
收回来：{"path":[{"x":0,"y":0},...],"status":"running"}
          或者 {"path":[],"status":"fail"}

约定：
- 坐标是 6x6 栅格，左上角 (0,0)，x 向下、y 向右，范围 0~5；
- C 端回包可能是多行格式化 JSON（cJSON_Print 的结果），前后还可能带
  “===== 上报JSON =====” 之类的横幅/日志，也可能分几次 recv 才收完，
  所以这里不断累加收到的文本，再从里面提取第一个完整 JSON 对象，
  不要求单行、不要求一次收完、也不依赖字段顺序。
"""
import json
import socket
import time

GRID_SIZE = 6
STATUS_RUNNING = "running"
STATUS_FAIL = "fail"


def check_report(data):
    """检查 C 端回包格式，不对就抛 RuntimeError """
    status = data.get("status")
    if status not in (STATUS_RUNNING, STATUS_FAIL):
        raise RuntimeError(f"路径 JSON 格式不对：status 不合法：{status}")

    path = data.get("path")
    if not isinstance(path, list):
        raise RuntimeError(f"路径 JSON 格式不对：path 不是数组")

    for point in path:
        if not isinstance(point, dict):
            raise RuntimeError(f"路径 JSON 格式不对：path 里的点不是对象")
        x, y = point.get("x"), point.get("y")
        if type(x) is not int or type(y) is not int:
            raise RuntimeError(f"路径 JSON 格式不对：坐标不是整数")
        if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
            raise RuntimeError(f"路径 JSON 格式不对：坐标越界")

    if status == STATUS_RUNNING and not path:
        raise RuntimeError(f"路径 JSON 格式不对：running 状态但 path 为空")
    if status == STATUS_FAIL and path:
        raise RuntimeError(f"路径 JSON 格式不对：fail 状态但 path 不为空")


def _extract_json_object(buffer):
    """从已经收到的文本里提取第一个完整的 JSON 对象。

    返回 (data, complete)：
    - (dict, True)：找到并解析成功；
    - (None, True)：大括号已配对完整，但不是合法 JSON（由调用方报格式错误）；
    - (None, False)：JSON 还没收完整（继续 recv）。
    解析时忽略 JSON 前后的横幅、日志等噪声；字符串里的花括号不会算错。
    """
    start = buffer.find("{")
    if start < 0:
        return None, False

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(buffer)):
        char = buffer[index]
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
                # 找到一段括号配对的文本，整段交给 json 解析
                fragment = buffer[start:index + 1]
                try:
                    data = json.loads(fragment)
                except ValueError:
                    return None, True
                if not isinstance(data, dict):
                    return None, True
                return data, True
    return None, False


def send_target(host, port, target_x, target_y, connect_timeout=3.0, response_timeout=8.0, logger=None):
    """连接 C 端 -> 发目标 -> 等回包 -> 返回字典；失败抛 RuntimeError

    注意：C 端必须有一个 TCP 服务在 host:port 上监听。新版 C 工程的 planner.exe
    已经内置 TCP 服务（直接启动即可）；如果是旧版 C 代码，才需要先启动
    tcp_server.py 桥接（收目标 -> 写 vision/cmd.json -> 等 planner.exe 写
    data/path.json -> 回发 path.json）。
    """
    # 0. 先校验目标坐标，避免把非法数据发给 C 端
    if type(target_x) is not int or type(target_y) is not int:
        raise RuntimeError(f"目标坐标不是整数，不发送：({target_x!r}, {target_y!r})")
    if not (0 <= target_x < GRID_SIZE and 0 <= target_y < GRID_SIZE):
        raise RuntimeError(f"目标坐标越界，不发送：({target_x}, {target_y})")

    # 1. 连接 C 端
    try:
        connection = socket.create_connection((host, port), timeout=connect_timeout)
    except ConnectionRefusedError as e:
        raise RuntimeError(
            f"连不上 C 端寻路服务（{host}:{port}）：该端口没有在监听，"
            f"请先在 C 端启动寻路服务（新版 planner.exe，或旧版的 tcp_server.py），"
            f"并确认 host/port 与 config.yml 一致。原始错误：{e}"
        ) from e
    except OSError as e:
        raise RuntimeError(f"连不上 C 端寻路服务（{host}:{port}）：{e}") from e

    try:
        # 2. 发送：C 端要求紧凑单行 JSON + 换行
        message = json.dumps(
            {"target_x": target_x, "target_y": target_y}, separators=(",", ":")
        ) + "\n"
        if logger:
            logger.debug(f"发给 C 端：{message.strip()}")

        try:
            connection.settimeout(connect_timeout)
            connection.sendall(message.encode("utf-8"))
        except socket.timeout as e:
            raise RuntimeError(f"向 C 端发送目标超时（{connect_timeout:.1f} 秒）") from e
        except OSError as e:
            raise RuntimeError(f"和 C 端通信中断：{e}") from e

        # 3. 接收：用总截止时间控制，C 端分几次发、中间停顿都不会无限等
        deadline = time.monotonic() + response_timeout
        buffer = ""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"等待 C 端寻路结果超时（{response_timeout:.1f} 秒）")

            connection.settimeout(remaining)
            try:
                chunk = connection.recv(4096)
            except socket.timeout as e:
                raise RuntimeError(f"等待 C 端寻路结果超时（{response_timeout:.1f} 秒）") from e
            except OSError as e:
                raise RuntimeError(f"和 C 端通信中断：{e}") from e

            if not chunk:
                raise RuntimeError("C 端没有返回结果就断开连接")

            buffer += chunk.decode("utf-8", "replace")

            data, complete = _extract_json_object(buffer)
            if data is not None:
                check_report(data)
                if logger:
                    logger.debug(f"收到 C 端回包：{data}")
                return data
            if complete:
                # 大括号收齐了但不是合法 JSON，不用再等了
                raise RuntimeError("路径 JSON 格式不对：C 端回包不是合法 JSON")
            # JSON 还没收完整，继续收
    finally:
        try:
            connection.close()
        except OSError:
            pass
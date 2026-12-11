import argparse
import json
import os
import socket
import time

# 脚本就在工程根目录，data/ 和 vision/ 都在它下面
ROOT = os.path.dirname(os.path.abspath(__file__))
GRID_FILE = os.path.join(ROOT, "data", "grid.txt")
CMD_FILE = os.path.join(ROOT, "vision", "cmd.json")
PATH_FILE = os.path.join(ROOT, "data", "path.json")

ROW = COL = 6
START = (0, 0)
# 四个方向：下、右、上、左
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))


# 读 grid.txt，6x6 空格分隔
def load_grid():
    grid = []
    with open(GRID_FILE, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                grid.append([int(value) for value in line.split()])
    return grid


# 目标点是不是能走
def walkable(grid, x, y):
    return 0 <= x < ROW and 0 <= y < COL and grid[x][y] == 0


# 跟 C 端 main.c 一样的前置检查，失败返回原因
def check_target(grid, ex, ey):
    if not (0 <= ex < ROW and 0 <= ey < COL):
        return "目标越界"
    if grid[ex][ey] == 1:
        return "目标点是障碍物"
    if grid[START[0]][START[1]] == 1:
        return "起点是障碍物"
    return None


# BFS 四方向从 (0,0) 找路，路径带起点和终点，找不到返回 None
def find_path(grid, ex, ey):
    parents = {START: None}
    queue = [START]
    while queue:
        cur = queue.pop(0)
        if cur == (ex, ey):
            path = []
            while cur is not None:
                path.append({"x": cur[0], "y": cur[1]})
                cur = parents[cur]
            path.reverse()
            return path
        for dx, dy in DIRS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt not in parents and walkable(grid, nxt[0], nxt[1]):
                parents[nxt] = cur
                queue.append(nxt)
    return None


# 写 data/path.json，格式跟 cJSON 一样是多行
def save_path(path):
    data = {"path": path if path else [], "status": "running" if path else "fail"}
    with open(PATH_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
    return data


# 清空 cmd.json，跟真实 C 端处理完一样
def clear_cmd():
    with open(CMD_FILE, "w", encoding="utf-8") as file:
        file.write("")


# 解析目标 JSON，解析不出来返回 None
def parse_target(text):
    try:
        cmd = json.loads(text)
        return int(cmd["target_x"]), int(cmd["target_y"])
    except (ValueError, KeyError):
        return None


# 找路并写 path.json、清空 cmd.json，返回结果说明
def plan(ex, ey, grid):
    reason = check_target(grid, ex, ey)
    path = None if reason else find_path(grid, ex, ey)
    save_path(path)
    clear_cmd()
    if reason:
        return reason
    if path:
        return "寻路成功，%d 个点" % len(path)
    return "找不到路径"


# 文件模式：每 0.3 秒看一次 cmd.json，有目标就寻路
def run_file_mode():
    print("[假C端] 文件模式，每 0.3 秒看一次 vision/cmd.json")
    while True:
        try:
            with open(CMD_FILE, encoding="utf-8") as file:
                text = file.read().strip()
        except OSError:
            text = ""
        target = parse_target(text) if text else None
        if target:
            grid = load_grid()
            ex, ey = target
            print("[假C端] 收到目标 (%d,%d)：%s" % (ex, ey, plan(ex, ey, grid)))
        time.sleep(0.3)


# 一条 TCP 连接：收一行目标、寻路、把 path.json 内容发回去
def handle_client(conn):
    buffer = b""
    while b"\n" not in buffer:
        chunk = conn.recv(4096)
        if not chunk:
            break
        buffer += chunk
    line = buffer.split(b"\n", 1)[0].decode("utf-8", "ignore").strip()
    if not line:
        return
    # 目标先写到 cmd.json，跟文件模式一样
    with open(CMD_FILE, "w", encoding="utf-8") as file:
        file.write(line)
    print("[假C端] 收到目标 " + line)
    target = parse_target(line)
    if target is None:
        save_path(None)
        clear_cmd()
        print("[假C端] 目标格式不对，返回 fail")
    else:
        grid = load_grid()
        ex, ey = target
        print("[假C端] 目标 (%d,%d)：%s" % (ex, ey, plan(ex, ey, grid)))
    with open(PATH_FILE, "rb") as file:
        reply = file.read()
    # 回包就是 path.json 的内容，多行 JSON，末尾一个换行
    conn.sendall(reply + b"\n")


# TCP 模式：起服务端，一条连接处理一个目标
def run_tcp_mode(host, port):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((host, port))
    server.listen(1)
    print("[假C端] TCP 模式，监听 %s:%d" % (host, port))
    while True:
        conn, address = server.accept()
        print("[假C端] 客户端已连接 " + str(address))
        handle_client(conn)
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python mock_c_planner.py", description="本地假 C 端")
    parser.add_argument("--tcp", action="store_true", help="用 TCP 模式，默认是文件模式")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=9000, help="监听端口")
    args = parser.parse_args()
    try:
        if args.tcp:
            run_tcp_mode(args.host, args.port)
        else:
            run_file_mode()
    except KeyboardInterrupt:
        print("\n[假C端] 已停止")
"""日志模块：默认 DEBUG（最低级别），同时输出到控制台、文件和 TCP 日志服务。

三种输出：
1. 控制台：程序运行时直接打印，方便现场看；
2. 文件：easy/logs/brain_YYYY-MM-DD.log，单个文件 5MB 轮转、保留 5 份；
3. TCP：每条日志序列化成一行 JSON，通过 socket 发给独立的日志收集端
   （默认 127.0.0.1:9100）。收集端没启动时静默降级，只影响 TCP 这一路，
   不影响主流程；每隔 10 秒会再尝试重连。

单独启动 TCP 日志接收端（另开一个终端窗口）：
    python logger_setup.py --serve --port 9100
"""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import socket
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"
DEFAULT_LOG_HOST = "127.0.0.1"
DEFAULT_LOG_PORT = 9100
LOGGER_NAME = "easy_brain"
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(filename)s:%(lineno)d | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

TCP_EXTRA_KEYS = ("task_id", "status", "event", "target", "path", "duration_ms", "attempt")


class TcpLogHandler(logging.Handler):
    """把日志以一行 JSON 的形式发到 TCP 日志收集端。

    发送失败不会抛异常：关闭当前连接、标记一段时间不再尝试，避免拖慢主流程。
    """

    def __init__(
        self,
        host: str = DEFAULT_LOG_HOST,
        port: int = DEFAULT_LOG_PORT,
        connect_timeout: float = 0.5,
        reconnect_interval: float = 10.0,
    ) -> None:
        super().__init__(logging.DEBUG)
        self.host = host
        self.port = port
        self.connect_timeout = connect_timeout
        self.reconnect_interval = reconnect_interval
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._broken_until = 0.0
        self._last_error: str | None = None
        self._sent_count = 0
        self._dropped_count = 0

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def stats(self) -> dict[str, int]:
        return {"sent": self._sent_count, "dropped": self._dropped_count}

    def ensure_connected(self) -> bool:
        with self._lock:
            return self._connect_locked()

    def _connect_locked(self) -> bool:
        if self._sock is not None:
            return True
        now = time.monotonic()
        if now < self._broken_until:
            return False
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
            sock.settimeout(self.connect_timeout)
            self._sock = sock
            self._broken_until = 0.0
            return True
        except OSError as exc:
            self._last_error = "%s: %s" % (type(exc).__name__, exc)
            self._broken_until = now + self.reconnect_interval
            return False

    def _close_socket_locked(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def emit(self, record: logging.LogRecord) -> None:
        try:
            payload = self._record_to_payload(record)
            line = json.dumps(payload, ensure_ascii=False) + "\n"
            with self._lock:
                if not self._connect_locked():
                    self._dropped_count += 1
                    return
                assert self._sock is not None
                try:
                    self._sock.sendall(line.encode("utf-8"))
                except OSError as exc:
                    self._last_error = "%s: %s" % (type(exc).__name__, exc)
                    self._broken_until = time.monotonic() + self.reconnect_interval
                    self._close_socket_locked()
                    self._dropped_count += 1
                    return
                self._sent_count += 1
        except Exception:
            self._dropped_count += 1

    def close(self) -> None:
        with self._lock:
            self._close_socket_locked()
        super().close()

    def _record_to_payload(self, record: logging.LogRecord) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "file": record.filename,
            "line": record.lineno,
            "func": record.funcName,
            "message": record.getMessage(),
        }
        for key in TCP_EXTRA_KEYS:
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return payload


def setup_logging(
    log_dir: str | Path | None = None,
    level: int = logging.DEBUG,
    log_file: str | Path | None = None,
    console: bool = True,
    file: bool = True,
    tcp_enabled: bool = False,
    tcp_host: str = DEFAULT_LOG_HOST,
    tcp_port: int = DEFAULT_LOG_PORT,
    logger_name: str = LOGGER_NAME,
    console_level: int | None = None,
    file_level: int | None = None,
    tcp_level: int | None = None,
) -> tuple[logging.Logger, TcpLogHandler | None]:
    """创建（或重建）日志器，返回 (logger, tcp_handler)。

    日志级别默认 DEBUG，即最低级别；文件、控制台、TCP 三路默认都用这个级别。
    """
    log_dir_path = Path(log_dir) if log_dir else DEFAULT_LOG_DIR
    log_dir_path.mkdir(parents=True, exist_ok=True)
    if log_file is None:
        log_file = log_dir_path / ("brain_%s.log" % datetime.now().strftime("%Y-%m-%d"))

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)

    effective_console_level = level if console_level is None else console_level
    effective_file_level = level if file_level is None else file_level
    effective_tcp_level = level if tcp_level is None else tcp_level

    if console and sys.stdout is not None:
        try:
            sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(effective_console_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if file:
        try:
            file_handler = logging.handlers.RotatingFileHandler(
                log_file,
                maxBytes=5 * 1024 * 1024,
                backupCount=5,
                encoding="utf-8",
                delay=True,
            )
            file_handler.setLevel(effective_file_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError:
            if sys.stderr is not None:
                print("警告：日志文件无法创建，已跳过硬日志：%s" % log_file, file=sys.stderr)

    tcp_handler: TcpLogHandler | None = None
    if tcp_enabled:
        tcp_handler = TcpLogHandler(host=tcp_host, port=tcp_port)
        tcp_handler.setLevel(effective_tcp_level)
        tcp_handler.setFormatter(formatter)
        logger.addHandler(tcp_handler)

    return logger, tcp_handler


def get_quiet_logger(name: str = LOGGER_NAME + ".selftest") -> logging.Logger:
    """自检/测试用的安静日志器：照常记录，但不输出到任何地方。"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    return logger


class TcpLogServer:
    """TCP 日志接收端：接收 TcpLogHandler 发来的一行行 JSON 日志并打印。"""

    def __init__(
        self,
        host: str = DEFAULT_LOG_HOST,
        port: int = DEFAULT_LOG_PORT,
        quiet: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.quiet = quiet
        self._server: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._clients: set[socket.socket] = set()
        self._print_lock = threading.Lock()

    def start(self) -> int:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.host, self.port))
        server.listen(8)
        server.settimeout(0.2)
        self._server = server
        self.port = server.getsockname()[1]
        self._stop.clear()
        self._thread = threading.Thread(target=self._accept_loop, name="tcp-log-accept", daemon=True)
        self._thread.start()
        return self.port

    def stop(self) -> None:
        self._stop.set()
        server = self._server
        self._server = None
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        with self._print_lock:
            clients = list(self._clients)
            self._clients.clear()
        for client in clients:
            try:
                client.close()
            except OSError:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def __enter__(self) -> "TcpLogServer":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        self.stop()
        return False

    def _print(self, text: str) -> None:
        if self.quiet:
            return
        with self._print_lock:
            print(text, flush=True)

    def _accept_loop(self) -> None:
        server = self._server
        if server is None:
            return
        while not self._stop.is_set():
            try:
                client, address = server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._print_lock:
                self._clients.add(client)
            self._print("[TCP日志] 客户端已连接 %s" % (address,))
            thread = threading.Thread(
                target=self._client_loop,
                args=(client, address),
                name="tcp-log-client",
                daemon=True,
            )
            thread.start()

    def _client_loop(self, client: socket.socket, address: tuple[str, int]) -> None:
        client.settimeout(0.5)
        buffer = b""
        try:
            while not self._stop.is_set():
                try:
                    chunk = client.recv(8192)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    self._handle_line(line.decode("utf-8", "replace"))
            if buffer.strip():
                self._handle_line(buffer.decode("utf-8", "replace"))
        finally:
            try:
                client.close()
            except OSError:
                pass
            with self._print_lock:
                self._clients.discard(client)
            self._print("[TCP日志] 客户端断开 %s" % (address,))

    def _handle_line(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            payload = json.loads(line)
        except ValueError:
            self._print("[TCP日志] " + line)
            return
        if not isinstance(payload, dict):
            self._print("[TCP日志] " + line)
            return
        location = "%s:%s" % (payload.get("file", "?"), payload.get("line", "?"))
        message = payload.get("message", "")
        self._print(
            "[TCP日志] %s %-7s %s | %s"
            % (payload.get("ts", ""), payload.get("level", ""), location, message)
        )


def serve_forever(host: str = DEFAULT_LOG_HOST, port: int = DEFAULT_LOG_PORT, quiet: bool = False) -> int:
    server = TcpLogServer(host=host, port=port, quiet=quiet)
    actual_port = server.start()
    print("=" * 64)
    print("TCP 日志服务已启动，监听 %s:%d" % (host, actual_port))
    print("主程序加 --log-tcp --log-tcp-port %d 即可把日志发到这里" % actual_port)
    print("按 Ctrl+C 停止")
    print("=" * 64)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n正在停止 TCP 日志服务")
    finally:
        server.stop()
    print("已停止")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python logger_setup.py",
        description="TCP 日志接收端",
    )
    parser.add_argument("--serve", action="store_true", help="启动 TCP 日志接收服务")
    parser.add_argument("--host", default=DEFAULT_LOG_HOST, help="监听地址")
    parser.add_argument("--port", type=int, default=DEFAULT_LOG_PORT, help="监听端口，0 表示随机端口")
    parser.add_argument("--quiet", action="store_true", help="不打印接收到的日志")
    args = parser.parse_args(argv)
    if not args.serve:
        parser.print_help()
        return 2
    return serve_forever(host=args.host, port=args.port, quiet=args.quiet)


if __name__ == "__main__":
    raise SystemExit(main())
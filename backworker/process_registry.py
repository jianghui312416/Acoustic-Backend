"""跟踪并终止当前声场计算启动的求解器子进程。

声场任务运行在 ``ProcessPoolExecutor`` 的 spawn 子进程里，子进程与 API 主进程
不共享内存。因此除进程内集合外，还把求解器 PID 写入共享临时目录，让
``/cancel_compute`` 可以跨进程终止 Bellhop/Kraken/RAM 等可执行文件。
"""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import tempfile
import threading
import uuid

_ACTIVE: dict[subprocess.Popen, str] = {}
_LOCK = threading.Lock()
_CANCEL_BASELINE = os.environ.get("ACOUSTIC_CANCEL_BASELINE", "")


class ComputeCancelled(RuntimeError):
    """用户请求停止当前声场计算。"""


def _registry_dir() -> str:
    override = os.environ.get("ACOUSTIC_SOLVER_PID_DIR")
    if override:
        return override
    digest = hashlib.sha1(
        os.path.dirname(os.path.abspath(__file__)).encode("utf-8")
    ).hexdigest()[:10]
    return os.path.join(tempfile.gettempdir(), f"acoustic-solver-processes-{digest}")


def _ensure_registry_dir() -> str:
    directory = _registry_dir()
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError:
        pass
    return directory


def _cancel_marker_path() -> str:
    return os.path.join(_registry_dir(), "cancel.request")


def _read_cancel_marker() -> str:
    try:
        with open(_cancel_marker_path(), "r", encoding="ascii") as handle:
            return handle.read().strip()
    except OSError:
        return ""


def set_cancel_baseline() -> None:
    """在每个新任务开始时记录当前取消标记，旧标记不会误伤新任务。"""
    global _CANCEL_BASELINE
    _CANCEL_BASELINE = _read_cancel_marker()
    os.environ["ACOUSTIC_CANCEL_BASELINE"] = _CANCEL_BASELINE


def is_cancel_requested() -> bool:
    marker = _read_cancel_marker()
    return bool(marker) and marker != _CANCEL_BASELINE


def request_cancel() -> None:
    directory = _ensure_registry_dir()
    path = os.path.join(directory, "cancel.request")
    temporary = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temporary, "w", encoding="ascii") as handle:
            handle.write(f"{uuid.uuid4().hex}\n")
        os.replace(temporary, path)
    except OSError:
        try:
            os.remove(temporary)
        except OSError:
            pass


def _pid_file_path(pid: int) -> str:
    return os.path.join(_ensure_registry_dir(), f"{pid}-{uuid.uuid4().hex}.pid")


def _write_pid_file(pid: int) -> str:
    path = _pid_file_path(pid)
    try:
        with open(path, "w", encoding="ascii") as handle:
            handle.write(str(pid))
        return path
    except OSError:
        return ""


def _remove_file(path: str) -> None:
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass


def _terminate_pid(pid: int) -> bool:
    if pid <= 0 or pid == os.getpid():
        return False
    try:
        if os.name == "nt":
            completed = subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            return completed.returncode == 0
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except ProcessLookupError:
            return False
        except Exception:
            os.kill(pid, signal.SIGKILL)
        return True
    except Exception:
        return False


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if _terminate_pid(process.pid):
        return
    try:
        process.kill()
    except Exception:
        pass


def run(command, **kwargs):
    """与 subprocess.run 兼容地执行程序，并把进程登记到可取消列表。"""
    if is_cancel_requested():
        raise ComputeCancelled("计算已停止")
    kwargs.pop("check", None)
    timeout = kwargs.pop("timeout", None)
    if os.name == "nt":
        kwargs.setdefault("creationflags", subprocess.CREATE_NEW_PROCESS_GROUP)
    else:
        kwargs.setdefault("start_new_session", True)
    process = subprocess.Popen(command, **kwargs)
    pid_file = _write_pid_file(process.pid)
    with _LOCK:
        _ACTIVE[process] = pid_file
    try:
        if is_cancel_requested():
            _terminate(process)
            process.communicate()
            raise ComputeCancelled("计算已停止")
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _terminate(process)
            stdout, stderr = process.communicate()
            raise subprocess.TimeoutExpired(
                command, timeout, output=stdout, stderr=stderr
            )
    finally:
        with _LOCK:
            _ACTIVE.pop(process, None)
        _remove_file(pid_file)
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def terminate_all() -> int:
    """终止当前正在运行的全部求解器进程，返回终止数量。"""
    terminated = 0
    with _LOCK:
        local = list(_ACTIVE.items())
    for process, pid_file in local:
        _terminate(process)
        _remove_file(pid_file)
        terminated += 1

    directory = _registry_dir()
    try:
        names = os.listdir(directory)
    except OSError:
        return terminated
    for name in names:
        if not name.endswith(".pid"):
            continue
        path = os.path.join(directory, name)
        try:
            with open(path, "r", encoding="ascii") as handle:
                pid = int(handle.read().strip())
        except (OSError, ValueError):
            _remove_file(path)
            continue
        if _terminate_pid(pid):
            terminated += 1
        _remove_file(path)
    return terminated


def cancel_all() -> int:
    """通知所有 worker 停止，并终止已经启动的求解器。"""
    request_cancel()
    return terminate_all()


def active_count() -> int:
    with _LOCK:
        return len(_ACTIVE)

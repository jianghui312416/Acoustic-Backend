"""声场计算的进程/线程并行配置。

统一从 ``config/data_config.json`` 的 ``COMPUTE_PARALLEL`` 段读取，避免把进程数、
线程数散落在各个模块和 Bellhop 的声学参数文件里。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

DATA_CONFIG_FILE = Path(__file__).resolve().parent.parent / "config" / "data_config.json"

DEFAULTS: dict[str, Any] = {
    "ACOUSTIC_PROCESS_COUNT": 4,
    "ACOUSTIC_BEARING_THREADS_PER_PROCESS": 4,
    "SIGNAL_EXCESS_SLICE_PROCESS_COUNT": 8,
    "SIGNAL_EXCESS_SLICE_THREADS_PER_PROCESS": 2,
    "BELLHOP_PARALLEL_MODE": "outer",
    "MAX_2D_WORKERS": 12,
    "MAX_SOURCE_PROCESSES": 4,
    "BEARING_THREADS_PER_SOURCE": 4,
    "WAYPOINT_WORKER_COUNT": 4,
    "WAYPOINT_THREADS_PER_PROCESS": 4,
}

_POSITIVE_INT_KEYS = (
    "ACOUSTIC_PROCESS_COUNT",
    "ACOUSTIC_BEARING_THREADS_PER_PROCESS",
    "SIGNAL_EXCESS_SLICE_PROCESS_COUNT",
    "SIGNAL_EXCESS_SLICE_THREADS_PER_PROCESS",
    "MAX_2D_WORKERS",
    "MAX_SOURCE_PROCESSES",
    "BEARING_THREADS_PER_SOURCE",
    "WAYPOINT_WORKER_COUNT",
    "WAYPOINT_THREADS_PER_PROCESS",
)

_BELLHOP_KEYS = (
    "BELLHOP_PARALLEL_MODE",
    "MAX_2D_WORKERS",
    "MAX_SOURCE_PROCESSES",
    "BEARING_THREADS_PER_SOURCE",
)


def _positive_int(value: Any, fallback: int) -> int:
    try:
        number = int(round(float(value)))
    except (TypeError, ValueError):
        return fallback
    return number if number > 0 else fallback


def _read_data_config(path: Path | None = None) -> Mapping[str, Any]:
    target = Path(path) if path else DATA_CONFIG_FILE
    try:
        with target.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, Mapping) else {}


def load_compute_parallel_config(path: Path | None = None) -> dict[str, Any]:
    """返回归一化后的并行配置；缺项使用内置默认值。"""
    data = _read_data_config(path)
    section = data.get("COMPUTE_PARALLEL")
    if not isinstance(section, Mapping):
        section = {}
    result = dict(DEFAULTS)
    for key in _POSITIVE_INT_KEYS:
        if key in section:
            result[key] = _positive_int(section.get(key), int(DEFAULTS[key]))
    mode = str(section.get("BELLHOP_PARALLEL_MODE", DEFAULTS["BELLHOP_PARALLEL_MODE"])).strip().lower()
    result["BELLHOP_PARALLEL_MODE"] = mode if mode in {"internal", "outer", "hybrid"} else "outer"
    return result


def bellhop_parallel_overrides(path: Path | None = None) -> dict[str, Any]:
    """提供给 Bellhop 配置加载器的并行字段覆盖值。"""
    parallel = load_compute_parallel_config(path)
    return {key: parallel[key] for key in _BELLHOP_KEYS}

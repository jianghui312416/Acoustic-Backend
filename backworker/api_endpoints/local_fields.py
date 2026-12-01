"""公开只读的本机环境数据接口。

- GET /api/gebco
- GET /api/era5/wind
- GET /api/hycom/current

这些接口只读取本机 NetCDF，不依赖登录；在 AuthMiddleware 的 PUBLIC_PREFIXES 中放行。
读取是阻塞 IO，统一放到线程池执行，并带 30 分钟 TTL 缓存。
"""

from __future__ import annotations

import math
import threading
import time as _time
from typing import Any, Callable

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from backworker import local_field_readers as readers

router = APIRouter(tags=["Local Fields"])

_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_TTL_SECONDS = 30 * 60
_CACHE_MAX = 16


def _cached(key: str, factory: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    now = _time.time()
    with _CACHE_LOCK:
        item = _CACHE.get(key)
        if item is not None and now - item[0] < _CACHE_TTL_SECONDS:
            return item[1]
    value = factory()
    with _CACHE_LOCK:
        _CACHE[key] = (now, value)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
    return value


def _parse_bbox(value: str):
    text = str(value or "").strip()
    if not text:
        return None
    parts = [float(item) for item in text.split(",")]
    if len(parts) != 4 or not all(math.isfinite(item) for item in parts):
        raise ValueError("bbox 必须是 west,south,east,north")
    return tuple(parts)


async def _json_payload(key: str, factory: Callable[[], dict[str, Any]]) -> JSONResponse:
    try:
        payload = await run_in_threadpool(_cached, key, factory)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(
            status_code=503,
            detail=f"{type(error).__name__}: {error}",
        ) from error
    return JSONResponse(payload)


@router.get("/api/gebco")
async def local_gebco(
    west: float = Query(...),
    east: float = Query(...),
    south: float = Query(...),
    north: float = Query(...),
    resolution: int = Query(96),
):
    if not all(math.isfinite(value) for value in (west, east, south, north)):
        raise HTTPException(status_code=400, detail="经纬度范围必须是有限数值")
    if west >= east or south >= north:
        raise HTTPException(status_code=400, detail="无效的 GEBCO 选区参数")
    count = max(2, min(512, int(resolution)))
    key = f"gebco|{west:.6f}|{east:.6f}|{south:.6f}|{north:.6f}|{count}"
    return await _json_payload(
        key,
        lambda: readers.gebco_payload(west, east, south, north, count),
    )


@router.get("/api/era5/wind")
async def local_era5_wind(
    time_value: str = Query("", alias="time"),
    bbox: str = Query(""),
    resolution: float = Query(2.0),
):
    try:
        box = _parse_bbox(bbox)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    resolution = max(0.25, min(2.0, float(resolution or 2.0)))
    key = f"era5|{time_value}|{bbox}|{resolution}"
    return await _json_payload(
        key,
        lambda: readers.era5_payload(time_value, resolution, box),
    )


@router.get("/api/hycom/current")
async def local_hycom_current(
    time_value: str = Query("", alias="time"),
    bbox: str = Query(""),
    resolution: float = Query(2.0),
):
    try:
        box = _parse_bbox(bbox)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    resolution = max(0.25, min(2.0, float(resolution or 2.0)))
    key = f"hycom|{time_value}|{bbox}|{resolution}"
    return await _json_payload(
        key,
        lambda: readers.hycom_payload(time_value, resolution, box),
    )

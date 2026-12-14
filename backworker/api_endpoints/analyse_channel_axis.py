"""AnalyseChannelAxis 门户协议适配：单点声速剖面与区域声道轴深度。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from ..services import sound_speed_profile_emd_vmd as service
from .common import create_portal_router, handle_portal_payload
from .registry import PORTAL_PLUGIN_SN_MAP


PLUGIN_NAME = "AnalyseChannelAxis"
ROUTE_PATH = "/AnalyseChannelAxis"
SN = PORTAL_PLUGIN_SN_MAP[PLUGIN_NAME]
COMMON_FIELDS = {"dataSource", "time", "srcDepth"}
POINT_FIELDS = {"coordX", "coordY"}
REGION_FIELDS = {"bottomLeftX", "bottomLeftY", "topRightX", "topRightY"}
REQUEST_FIELDS = COMMON_FIELDS | POINT_FIELDS | REGION_FIELDS
REGION_NOMINAL_STEP_DEG = 0.25
REGION_MAX_CELLS = 400
REGION_WORKERS = 4


def _openapi_extra() -> dict[str, Any]:
    point_request = {
        "coordX": 116.0, "coordY": 16.0, "dataSource": "HYCOM",
        "time": "2025-01-02 12:00:00", "srcDepth": 150.0,
    }
    region_request = {
        "bottomLeftX": 115.0, "bottomLeftY": 15.0,
        "topRightX": 116.0, "topRightY": 16.0,
        "dataSource": "HYCOM", "time": "2025-01-02 12:00:00",
        "srcDepth": 150.0,
    }
    point_response = {"profiles": [{
        "axisDepthM": 1000.0,
        "axisSoundSpeedMS": 1484.8,
        "axisStrengthMS": 61.0,
        "depthM": [0.0, 1000.0, 5000.0],
        "soundSpeedMS": [1545.8, 1484.8, 1541.0],
    }]}
    region_response = {
        "rows": 2, "cols": 3,
        "longitude": [115.0, 115.5, 116.0],
        "latitude": [15.0, 16.0],
        "axisDepthM": [980.0, 1000.0, 1020.0, 0.0, 960.0, 940.0],
    }
    wrap = lambda request: {
        "Data": {"SN": SN, "Units": [{"Plugin": PLUGIN_NAME, "Request": request}]}
    }
    return {
        "requestBody": {"required": True, "content": {"application/json": {
            "schema": {"type": "object"}, "examples": {
                "pointFlat": {"summary": "单点平铺请求", "value": point_request},
                "pointWrapped": {"summary": "单点统一门户请求", "value": wrap(point_request)},
                "regionFlat": {"summary": "区域平铺请求", "value": region_request},
                "regionWrapped": {"summary": "区域统一门户请求", "value": wrap(region_request)},
            }
        }}},
        "responses": {"200": {"description": "声速剖面与声道轴深度",
            "content": {"application/json": {"examples": {
                "point": {"summary": "单点结果", "value": {**point_response, "ResultCode": 0}},
                "region": {"summary": "区域结果", "value": {**region_response, "ResultCode": 0}},
            }}}}},
    }


OPENAPI_EXTRA = _openapi_extra()


def _normalise_request(
    data: Mapping[str, Any], core: Any, plugin_name: str = PLUGIN_NAME,
) -> dict[str, Any]:
    core._reject_unsupported_request_fields(data, REQUEST_FIELDS, plugin_name)
    has_point = any(name in data for name in POINT_FIELDS)
    has_region = any(name in data for name in REGION_FIELDS)
    if has_point == has_region:
        raise core.PortalRequestError(
            "请求必须且只能选择一种提取方式：coordX/coordY 单点，或四个区域边界字段。"
        )
    required = COMMON_FIELDS | (POINT_FIELDS if has_point else REGION_FIELDS)
    missing = [
        name for name in sorted(required)
        if name not in data or data.get(name) is None
        or (isinstance(data.get(name), str) and not data.get(name).strip())
    ]
    if missing:
        raise core.PortalRequestError(
            f"{plugin_name}.Request 缺少必填字段：{', '.join(missing)}。"
        )
    data_source = str(data["dataSource"]).strip()
    if data_source.upper() != "HYCOM":
        raise core.PortalRequestError("dataSource 当前仅支持固定值 HYCOM。")
    source_depth = core._api_float(data, ("srcDepth",), None, "参考深度 srcDepth")
    if source_depth < 0:
        raise core.PortalRequestError("srcDepth 不能小于 0 米。")
    result = {
        "mode": "point" if has_point else "region",
        "dataSource": "HYCOM",
        "time": str(data["time"]).strip(),
        "srcDepth": source_depth,
    }
    if has_point:
        lon, lat = core._env_lon_lat(data, ("coordX",), ("coordY",), "查询点")
        result.update({"coordX": lon, "coordY": lat})
        return result
    bottom_left_x, bottom_left_y = core._env_region_lon_lat(
        data, ("bottomLeftX",), ("bottomLeftY",), "左下角"
    )
    top_right_x, top_right_y = core._env_region_lon_lat(
        data, ("topRightX",), ("topRightY",), "右上角"
    )
    bottom_left_x, top_right_x = core._env_region_west_east(bottom_left_x, top_right_x)
    if top_right_y <= bottom_left_y:
        raise core.PortalRequestError("区域纬度必须满足 bottomLeftY < topRightY。")
    result.update({
        "bottomLeftX": bottom_left_x, "bottomLeftY": bottom_left_y,
        "topRightX": top_right_x, "topRightY": top_right_y,
    })
    return result


def _region_shape(request: Mapping[str, Any]) -> tuple[int, int]:
    rows = max(2, int(math.ceil(
        (request["topRightY"] - request["bottomLeftY"]) / REGION_NOMINAL_STEP_DEG
    )) + 1)
    cols = max(2, int(math.ceil(
        (request["topRightX"] - request["bottomLeftX"]) / REGION_NOMINAL_STEP_DEG
    )) + 1)
    if rows * cols <= REGION_MAX_CELLS:
        return rows, cols
    scale = math.sqrt((rows * cols) / REGION_MAX_CELLS)
    rows = max(2, int(math.floor(rows / scale)))
    cols = max(2, int(math.floor(cols / scale)))
    while rows * cols > REGION_MAX_CELLS:
        if rows >= cols and rows > 2:
            rows -= 1
        elif cols > 2:
            cols -= 1
        else:
            break
    return rows, cols


def _calculate_point(data: Mapping[str, Any], core: Any) -> dict[str, Any]:
    lon = np.asarray([data["coordX"]], dtype=np.float64)
    lat = np.asarray([data["coordY"]], dtype=np.float64)
    bottom = float(core._env_bottom_depths(
        lon, lat, data_source=data["dataSource"], time_value=data["time"]
    )[0])
    if not np.isfinite(bottom) or bottom <= 0:
        raise core.PortalRequestError("查询位置位于陆地或缺少有效水深数据。")
    depth, temperature_values = core._env_read_profiles(
        lon, lat, "DT_ENV_TEMP", data["time"], data_source=data["dataSource"]
    )
    _, salinity_values = core._env_read_profiles(
        lon, lat, "DT_ENV_SALT", data["time"], target_depth=depth,
        data_source=data["dataSource"],
    )
    temperature = np.asarray(temperature_values, dtype=np.float64).reshape(len(depth), -1)[:, 0]
    salinity = np.asarray(salinity_values, dtype=np.float64).reshape(len(depth), -1)[:, 0]
    try:
        return service.analyse_channel_axis(
            depth, temperature, salinity, bottom, data["srcDepth"]
        )
    except ValueError as exc:
        raise core.PortalRequestError(str(exc)) from exc


def _calculate_region(data: Mapping[str, Any], core: Any) -> dict[str, Any]:
    rows, cols = _region_shape(data)
    longitude = np.linspace(data["bottomLeftX"], data["topRightX"], cols)
    latitude = np.linspace(data["bottomLeftY"], data["topRightY"], rows)
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    flat_lon = lon_grid.ravel()
    flat_lat = lat_grid.ravel()
    bottoms = np.asarray(core._env_bottom_depths(
        flat_lon, flat_lat, data_source=data["dataSource"], time_value=data["time"]
    ), dtype=np.float64).ravel()
    depth, temperature_values = core._env_read_profiles(
        flat_lon, flat_lat, "DT_ENV_TEMP", data["time"], data_source=data["dataSource"]
    )
    _, salinity_values = core._env_read_profiles(
        flat_lon, flat_lat, "DT_ENV_SALT", data["time"], target_depth=depth,
        data_source=data["dataSource"],
    )
    temperature = np.asarray(temperature_values, dtype=np.float64).reshape(len(depth), -1)
    salinity = np.asarray(salinity_values, dtype=np.float64).reshape(len(depth), -1)

    def axis_depth(index: int) -> float:
        bottom = float(bottoms[index])
        if not np.isfinite(bottom) or bottom <= 0.0:
            return 0.0
        try:
            profile = service.analyse_channel_axis(
                depth, temperature[:, index], salinity[:, index],
                bottom, data["srcDepth"],
            )["profiles"][0]
            return float(profile["axisDepthM"])
        except ValueError:
            return 0.0

    with ThreadPoolExecutor(max_workers=min(REGION_WORKERS, rows * cols)) as executor:
        axis_depths = list(executor.map(axis_depth, range(rows * cols)))
    return {
        "rows": int(rows), "cols": int(cols),
        "longitude": longitude.tolist(), "latitude": latitude.tolist(),
        "axisDepthM": axis_depths,
    }


def calculate(
    request_payload: Mapping[str, Any], core: Any, plugin_name: str = PLUGIN_NAME,
) -> dict[str, Any]:
    data = _normalise_request(request_payload, core, plugin_name)
    return _calculate_point(data, core) if data["mode"] == "point" else _calculate_region(data, core)


def handle(payload: Any):
    def build_response(request_payload, core, meta):
        return calculate(request_payload, core, meta.get("plugin", PLUGIN_NAME)), None

    return handle_portal_payload(payload, PLUGIN_NAME, build_response)


def create_router():
    return create_portal_router(ROUTE_PATH, handle, OPENAPI_EXTRA)

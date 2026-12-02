"""Portal adapter for the ``AnalyseArcticMixedLayer`` endpoint."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..services import arctic_mixed_layer as service
from .common import create_portal_router, handle_portal_payload
from .registry import PORTAL_PLUGIN_SN_MAP


PLUGIN_NAME = "AnalyseArcticMixedLayer"
ROUTE_PATH = "/AnalyseArcticMixedLayer"
SN = PORTAL_PLUGIN_SN_MAP[PLUGIN_NAME]
COMMON_FIELDS = {"dataSource", "time", "analysisDepth", "densityThreshold"}
POINT_FIELDS = {"coordX", "coordY"}
REGION_FIELDS = {"bottomLeftX", "bottomLeftY", "topRightX", "topRightY"}
REQUEST_FIELDS = COMMON_FIELDS | POINT_FIELDS | REGION_FIELDS
REQUIRED_COMMON_FIELDS = {"dataSource", "time"}
DEFAULTS = {"analysisDepth": 200.0, "densityThreshold": 0.10}
REGION_NOMINAL_STEP_DEG = 0.25
REGION_MAX_CELLS = 400


def _openapi_extra() -> dict[str, Any]:
    point_request = {
        "coordX": 150.0, "coordY": 75.0, "dataSource": "HYCOM",
        "time": "2025-01-02 12:00:00", **DEFAULTS,
    }
    region_request = {
        "bottomLeftX": 149.5, "bottomLeftY": 74.5,
        "topRightX": 150.5, "topRightY": 75.5,
        "dataSource": "HYCOM", "time": "2025-01-02 12:00:00",
        **DEFAULTS,
    }
    point_response = {
        "mldM": 38.4, "meanSoundSpeedMS": 1441.2,
        "depthM": [0.0, 1.0, 2.0], "soundSpeedMS": [1440.1, 1440.2, 1440.3],
    }
    region_response = {
        "rows": 2, "cols": 3,
        "longitude": [149.5, 150.0, 150.5], "latitude": [74.5, 75.5],
        "regionMldM": [30.0, 31.0, 32.0, 33.0, 34.0, 35.0],
        "regionMeanTemperatureC": [-1.2] * 6,
        "regionMeanSalinityPSU": [32.1] * 6,
        "regionMeanPotentialDensityKgm3": [1025.8] * 6,
        "regionMeanSoundSpeedMS": [1441.2] * 6,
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
        "responses": {"200": {"description": "单点或区域海表混合层提取结果",
            "content": {"application/json": {"examples": {
                "point": {"summary": "单点结果", "value": {**point_response, "ResultCode": 0}},
                "region": {"summary": "区域结果", "value": {**region_response, "ResultCode": 0}},
            }}}}},
    }


OPENAPI_EXTRA = _openapi_extra()


def _normalise_request(data: Mapping[str, Any], core: Any,
                       plugin_name: str = PLUGIN_NAME) -> dict[str, Any]:
    core._reject_unsupported_request_fields(data, REQUEST_FIELDS, plugin_name)
    has_point = any(name in data for name in POINT_FIELDS)
    has_region = any(name in data for name in REGION_FIELDS)
    if has_point == has_region:
        raise core.PortalRequestError(
            "请求必须且只能选择一种提取方式：coordX/coordY 单点，或四个区域边界字段。"
        )
    required = REQUIRED_COMMON_FIELDS | (POINT_FIELDS if has_point else REGION_FIELDS)
    missing = [name for name in sorted(required)
               if name not in data or data.get(name) is None
               or (isinstance(data.get(name), str) and not data.get(name).strip())]
    if missing:
        raise core.PortalRequestError(
            f"{plugin_name}.Request 缺少必填字段：{', '.join(missing)}。"
        )
    data_source = str(data["dataSource"]).strip()
    if data_source.upper() != "HYCOM":
        raise core.PortalRequestError("dataSource 当前仅支持固定值 HYCOM。")
    data_source = "HYCOM"
    analysis_depth = core._api_float(
        data, ("analysisDepth",), DEFAULTS["analysisDepth"], "分析深度 analysisDepth"
    )
    density_threshold = core._api_float(
        data, ("densityThreshold",), DEFAULTS["densityThreshold"],
        "密度阈值 densityThreshold",
    )
    if not np.isfinite(analysis_depth) or analysis_depth <= 0.0:
        raise core.PortalRequestError("analysisDepth 必须大于 0 米。")
    if not np.isfinite(density_threshold) or density_threshold <= 0.0:
        raise core.PortalRequestError("densityThreshold 必须大于 0。")
    result = {"mode": "point" if has_point else "region", "dataSource": data_source,
              "time": str(data["time"]).strip(), "analysisDepth": analysis_depth,
              "densityThreshold": density_threshold}
    if has_point:
        lon, lat = core._env_lon_lat(data, ("coordX",), ("coordY",), "声源")
        result.update({"coordX": lon, "coordY": lat})
        return result
    bottom_left_x, bottom_left_y = core._env_lon_lat(
        data, ("bottomLeftX",), ("bottomLeftY",), "左下角"
    )
    top_right_x, top_right_y = core._env_lon_lat(
        data, ("topRightX",), ("topRightY",), "右上角"
    )
    if top_right_x <= bottom_left_x:
        raise core.PortalRequestError(
            "区域经度必须满足 bottomLeftX < topRightX，暂不支持跨日期变更线。"
        )
    if top_right_y <= bottom_left_y:
        raise core.PortalRequestError("区域纬度必须满足 bottomLeftY < topRightY。")
    result.update({"bottomLeftX": bottom_left_x, "bottomLeftY": bottom_left_y,
                   "topRightX": top_right_x, "topRightY": top_right_y})
    return result


def _region_shape(data: Mapping[str, Any]) -> tuple[int, int]:
    rows = max(2, int(math.ceil(
        (data["topRightY"] - data["bottomLeftY"]) / REGION_NOMINAL_STEP_DEG
    )) + 1)
    cols = max(2, int(math.ceil(
        (data["topRightX"] - data["bottomLeftX"]) / REGION_NOMINAL_STEP_DEG
    )) + 1)
    if rows * cols <= REGION_MAX_CELLS:
        return rows, cols
    scale = math.sqrt(rows * cols / REGION_MAX_CELLS)
    rows, cols = max(2, int(rows / scale)), max(2, int(cols / scale))
    while rows * cols > REGION_MAX_CELLS:
        if rows >= cols and rows > 2:
            rows -= 1
        elif cols > 2:
            cols -= 1
        else:
            break
    return rows, cols


def _read_profiles(data: Mapping[str, Any], core: Any, lon: np.ndarray, lat: np.ndarray):
    bottoms = np.asarray(core._env_bottom_depths(
        lon, lat, data_source=data["dataSource"], time_value=data["time"]
    ), dtype=np.float64).ravel()
    depth, temperature_values = core._env_read_profiles(
        lon, lat, "DT_ENV_TEMP", data["time"], data_source=data["dataSource"]
    )
    _salt_depth, salinity_values = core._env_read_profiles(
        lon, lat, "DT_ENV_SALT", data["time"], target_depth=depth,
        data_source=data["dataSource"],
    )
    temperature = np.asarray(temperature_values, dtype=np.float64).reshape(len(depth), -1)
    salinity = np.asarray(salinity_values, dtype=np.float64).reshape(len(depth), -1)
    return np.asarray(depth, dtype=np.float64), temperature, salinity, bottoms


def _calculate_point(data: Mapping[str, Any], core: Any) -> dict[str, Any]:
    lon = np.asarray([data["coordX"]], dtype=np.float64)
    lat = np.asarray([data["coordY"]], dtype=np.float64)
    depth, temperature, salinity, bottoms = _read_profiles(data, core, lon, lat)
    bottom = float(bottoms[0])
    if not np.isfinite(bottom) or bottom <= 0.0:
        raise core.PortalRequestError("查询位置位于陆地或缺少有效水深数据。")
    try:
        result = service.analyse_profile(
            depth, temperature[:, 0], salinity[:, 0],
            min(data["analysisDepth"], bottom), data["densityThreshold"],
        )
        return service.point_response(result)
    except ValueError as exc:
        raise core.PortalRequestError(str(exc)) from exc


def _calculate_region(data: Mapping[str, Any], core: Any) -> dict[str, Any]:
    rows, cols = _region_shape(data)
    longitude = np.linspace(data["bottomLeftX"], data["topRightX"], cols)
    latitude = np.linspace(data["bottomLeftY"], data["topRightY"], rows)
    lon_grid, lat_grid = np.meshgrid(longitude, latitude)
    depth, temperature, salinity, bottoms = _read_profiles(
        data, core, lon_grid.ravel(), lat_grid.ravel()
    )
    fields = {name: [] for name in (
        "regionMldM", "regionMeanTemperatureC", "regionMeanSalinityPSU",
        "regionMeanPotentialDensityKgm3", "regionMeanSoundSpeedMS",
    )}
    for index in range(rows * cols):
        bottom = float(bottoms[index])
        try:
            if not np.isfinite(bottom) or bottom <= 0.0:
                raise ValueError("invalid bottom")
            result = service.analyse_profile(
                depth, temperature[:, index], salinity[:, index],
                min(data["analysisDepth"], bottom), data["densityThreshold"],
            )
            values = (result["mldM"], result["_meanTemperatureC"],
                      result["_meanSalinityPSU"], result["_meanPotentialDensityKgm3"],
                      result["meanSoundSpeedMS"])
        except (ValueError, IndexError):
            values = (0.0,) * 5
        for name, value in zip(fields, values):
            fields[name].append(round(float(value), 6))
    return {"rows": rows, "cols": cols, "longitude": longitude.tolist(),
            "latitude": latitude.tolist(), **fields}


def calculate(request_payload: Mapping[str, Any], core: Any,
              plugin_name: str = PLUGIN_NAME) -> dict[str, Any]:
    data = _normalise_request(request_payload, core, plugin_name)
    if data["mode"] == "point":
        return _calculate_point(data, core)
    return _calculate_region(data, core)


def handle(payload: Any):
    def build_response(request_payload, core, meta):
        return calculate(request_payload, core, meta.get("plugin", PLUGIN_NAME)), None
    return handle_portal_payload(payload, PLUGIN_NAME, build_response)


def create_router():
    return create_portal_router(ROUTE_PATH, handle, OPENAPI_EXTRA)

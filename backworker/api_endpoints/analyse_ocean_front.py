"""``AnalyseOceanFront`` SWTA surface-front extraction endpoint."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from ..services import ocean_front as service
from .common import create_portal_router, handle_portal_payload
from .registry import PORTAL_PLUGIN_SN_MAP


PLUGIN_NAME = "AnalyseOceanFront"
ROUTE_PATH = "/AnalyseOceanFront"
SN = PORTAL_PLUGIN_SN_MAP[PLUGIN_NAME]

REQUEST_FIELDS = {
    "bottomLeftX", "bottomLeftY", "topRightX", "topRightY",
    "dataSource", "time", "dataType",
}
REQUIRED_FIELDS = REQUEST_FIELDS
MAX_GRID_CELLS = 2_000_000

DATA_TYPE_ALIASES = {
    "dt_env_temp": "temperature",
    "temperature": "temperature",
    "temp": "temperature",
    "温度": "temperature",
    "dt_env_salt": "salinity",
    "salinity": "salinity",
    "salt": "salinity",
    "盐度": "salinity",
    "dt_env_dens": "density",
    "density": "density",
    "sigma0": "density",
    "密度": "density",
}


def _openapi_extra() -> dict[str, Any]:
    request = {
        "bottomLeftX": 136.0,
        "bottomLeftY": 28.0,
        "topRightX": 176.0,
        "topRightY": 48.0,
        "dataSource": "HYCOM",
        "time": "2025-01-02 12:00:00",
        "dataType": "DT_ENV_TEMP",
    }
    response = {
        "rows": 251,
        "cols": 501,
        "longitude": [136.0, 136.08, 136.16],
        "latitude": [28.0, 28.08, 28.16],
        "size": 125751,
        "strengthPerKm": [0.012345, 0.018765, 0.010204],
        "frontAxes": [{
            "lineId": 1,
            "size": 3,
            "longitude": [141.2, 141.28, 141.36],
            "latitude": [35.6, 35.68, 35.76],
            "strengthPerKm": [0.0312, 0.0351, 0.0298],
            "lengthKm": 11.48,
            "orientationDeg": 38.7,
        }],
    }
    wrapped = {
        "Data": {"SN": SN, "Units": [{"Plugin": PLUGIN_NAME, "Request": request}]}
    }
    return {
        "requestBody": {
            "required": True,
            "content": {"application/json": {
                "schema": {"type": "object"},
                "examples": {
                    "flat": {"summary": "平铺请求", "value": request},
                    "wrapped": {"summary": "统一门户请求（SN=145）", "value": wrapped},
                },
            }},
        },
        "responses": {"200": {
            "description": "SWTA 海洋表层锋强网格与有序锋轴线",
            "content": {"application/json": {"example": {**response, "ResultCode": 0}}},
        }},
    }


OPENAPI_EXTRA = _openapi_extra()


def _normalise_request(
    data: Mapping[str, Any],
    core: Any,
    plugin_name: str = PLUGIN_NAME,
) -> dict[str, Any]:
    core._reject_unsupported_request_fields(data, REQUEST_FIELDS, plugin_name)
    missing = [
        name for name in sorted(REQUIRED_FIELDS)
        if name not in data or data.get(name) is None
        or (isinstance(data.get(name), str) and not data.get(name).strip())
    ]
    if missing:
        raise core.PortalRequestError(
            f"{plugin_name}.Request 缺少必填字段：{', '.join(missing)}。"
        )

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
    if top_right_x - bottom_left_x < 0.5 or top_right_y - bottom_left_y < 0.5:
        raise core.PortalRequestError("SWTA 查询区域的经度和纬度跨度均须不小于 0.5°。")

    data_source = str(data["dataSource"]).strip()
    if data_source.upper() != "HYCOM":
        raise core.PortalRequestError("dataSource 当前仅支持固定值 HYCOM。")
    data_source = "HYCOM"
    time_value = str(data["time"]).strip()
    data_type_text = str(data["dataType"]).strip()
    data_type = DATA_TYPE_ALIASES.get(data_type_text.lower())
    if data_type is None:
        raise core.PortalRequestError(
            "dataType 仅支持温度、盐度、密度（DT_ENV_TEMP、DT_ENV_SALT、"
            "DT_ENV_DENS）。"
        )
    return {
        "bottomLeftX": bottom_left_x,
        "bottomLeftY": bottom_left_y,
        "topRightX": top_right_x,
        "topRightY": top_right_y,
        "dataSource": data_source,
        "time": time_value,
        "dataType": data_type,
    }


def _read_native_cube(core: Any, request: Mapping[str, Any], kind: str) -> dict[str, Any]:
    query_lon = np.asarray([request["bottomLeftX"], request["topRightX"]], dtype=np.float64)
    query_lat = np.asarray([request["bottomLeftY"], request["topRightY"]], dtype=np.float64)
    mode = core.database_source.data_source_mode(core.CONFIG, kind, "api1")
    names = (
        ["water_temp", "temperature", "thetao"]
        if kind == "temperature"
        else ["salinity", "so", "salt"]
    )
    if mode == "file":
        path = core._project_path(core.database_source.data_source_file(core.CONFIG, kind))
        return core.bellhop_runner._read_hycom_cube(path, names, query_lon, query_lat)

    reader = core.database_source.create_data_reader(
        core.CONFIG,
        mode,
        data_source=request["dataSource"],
        time_value=request["time"],
    )
    try:
        tag = reader.temperature_tag if kind == "temperature" else reader.salinity_tag
        read_region = getattr(reader, "read_profile_region", None)
        cube = (
            read_region(
                tag,
                request["bottomLeftX"], request["bottomLeftY"],
                request["topRightX"], request["topRightY"],
            )
            if callable(read_region)
            else reader.read_profile_cube(tag, query_lon, query_lat)
        )
        return {
            "depth": np.array(cube["depth"], dtype=np.float64, copy=True),
            "lat": np.array(cube["lat"], dtype=np.float64, copy=True),
            "lon": np.array(cube["lon"], dtype=np.float64, copy=True),
            "values": np.array(cube["values"], dtype=np.float64, copy=True),
        }
    finally:
        reader.close()


def _surface_layer(cube: Mapping[str, Any], request: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    depth = np.asarray(cube["depth"], dtype=np.float64).ravel()
    latitude = np.asarray(cube["lat"], dtype=np.float64).ravel()
    longitude = np.asarray(cube["lon"], dtype=np.float64).ravel()
    values = np.asarray(cube["values"], dtype=np.float64)
    if not depth.size or values.ndim != 3:
        raise ValueError("环境数据缺少深度×纬度×经度三维场。")
    depth_index = int(np.nanargmin(np.abs(depth)))
    if not np.isfinite(depth[depth_index]) or abs(float(depth[depth_index])) > 0.51:
        raise ValueError("环境数据缺少 0 米表层。")
    lat_mask = (latitude >= request["bottomLeftY"]) & (latitude <= request["topRightY"])
    lon_mask = (longitude >= request["bottomLeftX"]) & (longitude <= request["topRightX"])
    if np.count_nonzero(lat_mask) < 3 or np.count_nonzero(lon_mask) < 3:
        raise ValueError("查询区域内的环境数据网格点不足。")
    surface = values[depth_index][np.ix_(lat_mask, lon_mask)]
    return (
        np.array(surface, dtype=np.float64, copy=True),
        np.array(longitude[lon_mask], dtype=np.float64, copy=True),
        np.array(latitude[lat_mask], dtype=np.float64, copy=True),
    )


def _load_surface_field(
    core: Any,
    request: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    requested_type = request["dataType"]
    try:
        if requested_type == "temperature":
            field, longitude, latitude = _surface_layer(
                _read_native_cube(core, request, "temperature"), request
            )
            finite = np.isfinite(field)
            if np.any(finite) and float(np.nanmedian(field)) > 100.0:
                field[finite] -= 273.15
        elif requested_type == "salinity":
            field, longitude, latitude = _surface_layer(
                _read_native_cube(core, request, "salinity"), request
            )
        else:
            temperature, longitude, latitude = _surface_layer(
                _read_native_cube(core, request, "temperature"), request
            )
            salinity, salt_lon, salt_lat = _surface_layer(
                _read_native_cube(core, request, "salinity"), request
            )
            if (
                temperature.shape != salinity.shape
                or not np.allclose(longitude, salt_lon, rtol=0.0, atol=1e-8)
                or not np.allclose(latitude, salt_lat, rtol=0.0, atol=1e-8)
            ):
                raise ValueError("温度和盐度表层网格不一致，无法计算密度锋。")
            finite = np.isfinite(temperature)
            if np.any(finite) and float(np.nanmedian(temperature)) > 100.0:
                temperature[finite] -= 273.15
            field = service.sigma0(temperature, salinity, longitude, latitude)
    except (FileNotFoundError, KeyError, OSError, ValueError) as exc:
        raise core.PortalRequestError(f"海洋表层数据读取失败：{exc}") from exc

    if field.size > MAX_GRID_CELLS:
        # 大范围框选不拒绝；只降低分析网格密度，避免 SWTA 中间数组占用过多内存。
        scale = math.sqrt(MAX_GRID_CELLS / float(field.size))
        target_rows = max(3, int(field.shape[0] * scale))
        target_cols = max(3, int(field.shape[1] * scale))
        row_index = np.unique(np.rint(np.linspace(0, field.shape[0] - 1, target_rows)).astype(np.int64))
        col_index = np.unique(np.rint(np.linspace(0, field.shape[1] - 1, target_cols)).astype(np.int64))
        field = field[np.ix_(row_index, col_index)]
        latitude = latitude[row_index]
        longitude = longitude[col_index]
    if np.count_nonzero(np.isfinite(field)) < 9:
        raise core.PortalRequestError("查询区域没有足够的有效海洋表层数据。")
    return field, longitude, latitude


def calculate(
    request_payload: Mapping[str, Any],
    core: Any,
    plugin_name: str = PLUGIN_NAME,
) -> dict[str, Any]:
    request = _normalise_request(request_payload, core, plugin_name)
    field, longitude, latitude = _load_surface_field(core, request)
    try:
        return service.build_response(field, longitude, latitude)
    except ValueError as exc:
        raise core.PortalRequestError(str(exc)) from exc


def handle(payload: Any):
    def build_response(request_payload, core, meta):
        return calculate(request_payload, core, meta.get("plugin", PLUGIN_NAME)), None

    return handle_portal_payload(payload, PLUGIN_NAME, build_response)


def create_router():
    return create_portal_router(ROUTE_PATH, handle, OPENAPI_EXTRA)

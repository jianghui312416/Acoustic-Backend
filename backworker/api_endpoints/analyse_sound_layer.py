
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..services import sound_layer as service
from .common import create_portal_router, handle_portal_payload
from .registry import PORTAL_PLUGIN_SN_MAP


PLUGIN_NAME = "AnalyseSoundLayer"
ROUTE_PATH = "/AnalyseSoundLayer"
SN = PORTAL_PLUGIN_SN_MAP[PLUGIN_NAME]

REQUEST_FIELDS = {
    "coordX", "coordY", "dataSource", "time",
}
REQUIRED_FIELDS = {"coordX", "coordY", "dataSource", "time"}


def _openapi_extra() -> dict[str, Any]:
    request = {
        "coordX": 116.0,
        "coordY": 16.0,
        "dataSource": "HYCOM",
        "time": "2025-01-04 12:00:00",
    }
    response = {
        "depthM": [0.0, 1.0, 2.0],
        "soundSpeedMS": [1510.2, 1510.15, 1510.1],
        "layers": [{
            "layerIndex": 1,
            "topDepthM": 35.5,
            "topSoundSpeedMS": 1508.2,
            "bottomDepthM": 72.5,
            "bottomSoundSpeedMS": 1505.9,
            "deltaDepthM": 37.0,
            "deltaSoundSpeedMS": 2.3,
            "strengthSoundSpeedMpspm": 0.062162,
            "maxGradientSoundSpeedMpspm": 0.0731,
            "maxGradientDepthSoundSpeedM": 51.0,
        }],
    }
    wrapped = {
        "Data": {
            "SN": SN,
            "Units": [{"Plugin": PLUGIN_NAME, "Request": request}],
        }
    }
    return {
        "requestBody": {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object"}, "examples": {
                "flat": {"summary": "平铺请求", "value": request},
                "wrapped": {"summary": "统一门户请求", "value": wrapped},
            }}},
        },
        "responses": {
            "200": {
                "description": "指定经纬度的声跃层分析结果",
                "content": {"application/json": {"example": {**response, "ResultCode": 0}}},
            }
        },
    }


OPENAPI_EXTRA = _openapi_extra()


def _normalise_request(
    data: Mapping[str, Any], core: Any, plugin_name: str = PLUGIN_NAME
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

    data_source = str(data.get("dataSource") or "").strip()
    if data_source.upper() != "HYCOM":
        raise core.PortalRequestError("dataSource 当前仅支持固定值 HYCOM。")
    data_source = "HYCOM"

    lon, lat = core._env_lon_lat(data, ("coordX",), ("coordY",), "声源")
    result = {
        "coordX": lon,
        "coordY": lat,
        "dataSource": data_source,
        "time": str(data.get("time") or "").strip(),
    }
    return result


def calculate(
    request_payload: Mapping[str, Any],
    core: Any,
    plugin_name: str = PLUGIN_NAME,
) -> dict[str, Any]:
    data = _normalise_request(request_payload, core, plugin_name)
    lon = np.asarray([data["coordX"]], dtype=np.float64)
    lat = np.asarray([data["coordY"]], dtype=np.float64)

    depth, values = core._env_read_profiles(
        lon,
        lat,
        "DT_ENV_SOUND",
        data["time"],
        data_source=data["dataSource"],
    )
    profile = np.asarray(values, dtype=np.float64).reshape(len(depth), -1)[:, 0]

    bottom_depth = float(core._env_bottom_depths(
        lon, lat, data_source=data["dataSource"], time_value=data["time"]
    )[0])
    max_depth = float(np.nanmax(depth))
    if np.isfinite(bottom_depth) and bottom_depth > 0.0:
        max_depth = min(max_depth, bottom_depth)
    if max_depth <= float(np.nanmin(depth)):
        raise core.PortalRequestError("该经纬度没有有效海水剖面。")

    try:
        return service.analyse_profile(
            depth,
            profile,
            0.0,
            max_depth,
        )
    except ValueError as exc:
        raise core.PortalRequestError(str(exc)) from exc


def handle(payload: Any):
    def build_response(request_payload, core, meta):
        return calculate(
            request_payload, core, meta.get("plugin", PLUGIN_NAME)
        ), None

    return handle_portal_payload(payload, PLUGIN_NAME, build_response)


def create_router():
    return create_portal_router(ROUTE_PATH, handle, OPENAPI_EXTRA)

"""``AnalysePetEddy`` OW mesoscale-eddy feature product endpoint."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..services import mesoscale_eddy as service
from .common import create_portal_router, handle_portal_payload
from .registry import PORTAL_PLUGIN_SN_MAP


PLUGIN_NAME = "AnalysePetEddy"
ROUTE_PATH = "/AnalysePetEddy"
SN = PORTAL_PLUGIN_SN_MAP[PLUGIN_NAME]
REQUEST_FIELDS = {
    "bottomLeftX", "bottomLeftY", "topRightX", "topRightY",
    "dataSource", "time", "dayCount",
}
REQUIRED_FIELDS = REQUEST_FIELDS
MAX_DAY_COUNT = 366


def _positive_integer(value: Any, field: str, core: Any) -> int:
    if isinstance(value, bool):
        raise core.PortalRequestError(f"{field} 必须是正整数。")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise core.PortalRequestError(f"{field} 必须是正整数。") from exc
    if not math.isfinite(number) or not number.is_integer() or number <= 0:
        raise core.PortalRequestError(f"{field} 必须是正整数。")
    return int(number)


def _normalise_request(data: Mapping[str, Any], core: Any) -> dict[str, Any]:
    core._reject_unsupported_request_fields(data, REQUEST_FIELDS, PLUGIN_NAME)
    missing = [
        field for field in sorted(REQUIRED_FIELDS)
        if field not in data or data.get(field) is None
        or (isinstance(data.get(field), str) and not data.get(field).strip())
    ]
    if missing:
        raise core.PortalRequestError(
            f"{PLUGIN_NAME}.Request 缺少必填字段：{', '.join(missing)}。"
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
    if top_right_x - bottom_left_x < 1.0 or top_right_y - bottom_left_y < 1.0:
        raise core.PortalRequestError("中尺度涡查询区域的经纬度跨度均须不小于 1°。")

    data_source = str(data["dataSource"]).strip()
    if data_source.upper() != "HYCOM":
        raise core.PortalRequestError("dataSource 当前仅支持固定值 HYCOM。")
    data_source = "HYCOM"
    try:
        parsed_time = datetime.fromisoformat(str(data["time"]).strip().replace("Z", "+00:00"))
        parsed_time = parsed_time.replace(tzinfo=None)
    except ValueError as exc:
        raise core.PortalRequestError(
            "time 必须是有效日期时间，例如 2025-01-02 12:00:00。"
        ) from exc
    day_count = _positive_integer(data["dayCount"], "dayCount", core)
    if day_count > MAX_DAY_COUNT:
        raise core.PortalRequestError(f"dayCount 不能大于 {MAX_DAY_COUNT}。")
    return {
        "bbox": (bottom_left_x, bottom_left_y, top_right_x, top_right_y),
        "dataSource": data_source,
        "time": parsed_time,
        "dayCount": day_count,
    }


def calculate(request_payload: Mapping[str, Any], core: Any) -> dict[str, Any]:
    request = _normalise_request(request_payload, core)
    try:
        records = []
        kinds = {
            "ssh": "ssh",
            "current_u": "current_u",
            "current_v": "current_v",
        }
        for config_kind, record_kind in kinds.items():
            mode = core.database_source.data_source_mode(core.CONFIG, config_kind, "api1")
            if mode == "file":
                paths = core.database_source.data_source_files(core.CONFIG, config_kind)
                records.extend(service.configured_file_records(paths, record_kind))
                continue
            if mode != "api1":
                raise ValueError(
                    f"DATA_SOURCES.{config_kind}.mode 仅支持 api1 或 file，"
                    f"当前为 {mode}。"
                )
            for offset in range(request["dayCount"]):
                valid_time = request["time"] + timedelta(days=offset)
                time_value = valid_time.isoformat(sep=" ", timespec="seconds")
                path = Path(core.database_source.resolve_data_file(
                    core.CONFIG,
                    "api1",
                    config_kind,
                    data_source=request["dataSource"],
                    time_value=time_value,
                ))
                safe_path = service.netcdf_safe_data_directory(path.parent) / path.name
                records.append(service.HycomRecord(
                    valid_time=valid_time,
                    kind=record_kind,
                    path=safe_path,
                    source="catalog",
                ))
        return service.run_ow_product(
            records, request["bbox"], request["time"], request["dayCount"]
        )
    except (FileNotFoundError, KeyError, OSError, ValueError) as exc:
        raise core.PortalRequestError(f"中尺度涡产品计算失败：{exc}") from exc


def handle(payload: Any):
    def build_response(request_payload, core, meta):
        return calculate(request_payload, core), None

    return handle_portal_payload(payload, PLUGIN_NAME, build_response)


def _openapi_extra() -> dict[str, Any]:
    request = {
        "bottomLeftX": 105.0,
        "bottomLeftY": 5.0,
        "topRightX": 122.0,
        "topRightY": 23.0,
        "dataSource": "HYCOM",
        "time": "2025-01-02 12:00:00",
        "dayCount": 1,
    }
    response = {
        "eddies": {
            "cyclonic": {"size": 1, "contour": [{
                "equivalentRadiusM": 61200.0,
                "longitude": [151.1, 151.2, 151.1],
                "latitude": [31.0, 31.1, 31.0],
            }], "equivalentRadiusM": 61200.0,
                "longitude": [151.15], "latitude": [31.05]},
            "anticyclonic": {"size": 0, "contour": [],
                "equivalentRadiusM": 0.0, "longitude": [], "latitude": []},
        },
        "tracks": {
            "cyclonic": {"size": 0, "track": []},
            "anticyclonic": {"size": 0, "track": []},
        },
        "seaLevelAnomaly": {
            "rows": 2,
            "cols": 3,
            "longitude": [105.0, 113.5, 122.0],
            "latitude": [5.0, 23.0],
            "valuesM": [-0.08, -0.02, 0.0, 0.03, 0.07, None],
            "unit": "m",
            "time": "2025-01-02 12:00:00",
        },
    }
    wrapped = {"Data": {"SN": SN, "Units": [{
        "Plugin": PLUGIN_NAME, "Request": request,
    }]}}
    return {
        "requestBody": {"required": True, "content": {"application/json": {
            "schema": {"type": "object"}, "examples": {
                "flat": {"summary": "平铺请求", "value": request},
                "wrapped": {"summary": "统一门户请求（SN=145）", "value": wrapped},
            },
        }}},
        "responses": {"200": {"description": "OW 中尺度涡特征与轨迹产品",
            "content": {"application/json": {"example": {**response, "ResultCode": 0}}}}},
    }


OPENAPI_EXTRA = _openapi_extra()


def create_router():
    return create_portal_router(ROUTE_PATH, handle, OPENAPI_EXTRA)


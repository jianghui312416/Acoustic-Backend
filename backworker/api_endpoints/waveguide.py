"""门户波导分析接口的协议适配。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..services import waveguide as service
from .common import create_portal_router, handle_portal_payload


ROUTE_PATH = "/AnalyseWaveguide"
PLUGIN_NAME = "AnalyseWaveguide"
SN = 24

REQUEST_FIELDS = {
    "coordX", "coordY", "dataSource", "time", "srcDepth",
    "maxFreq", "minFreq", "minDegree", "maxDegree",
    "minScanFreq", "maxScanFreq",
}
REQUIRED_FIELDS = {"coordX", "coordY", "dataSource", "time", "srcDepth"}

DEFAULTS = {
    "maxFreq": 100,
    "minFreq": 100,
    "minDegree": -20.0,
    "maxDegree": 20.0,
    "minScanFreq": 5.0,
    "maxScanFreq": 150.0,
}

# 兼容原有内部导入；实际计算实现位于服务层。
ice_reflection_trc = service.ice_reflection_trc
_ice_boundary_parameters = service.ice_boundary_parameters
_kraken_modes_at_frequency = service.kraken_modes_at_frequency
find_effective_cutoff_frequency = service.find_effective_cutoff_frequency


def _request_example() -> dict[str, Any]:
    return {
        "coordX": 116.0,
        "coordY": 16.0,
        "dataSource": "HYCOM",
        "time": "2025-01-04 12:00:00",
        "srcDepth": 150,
        **DEFAULTS,
    }


def openapi_extra(
    plugin_name: str = PLUGIN_NAME,
    sn: int = SN,
    request: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    request_example = dict(request or _request_example())
    wrapped = {
        "Data": {
            "SN": sn,
            "Units": [{"Plugin": plugin_name, "Request": request_example}],
        }
    }
    response = {
        "speedChannelAxis": 850.0,
        "speedProfile": {
            "size": 5,
            "depths": [0.0, 250.0, 500.0, 750.0, 1000.0],
            "speeds": [1502.0, 1495.0, 1488.0, 1493.0, 1501.0],
        },
        "waveguideCutoffFreq": 6.25,
        "effectiveCutoffFreq": 7.12,
        "channelList": [{"models": [1, 2], "cutoffFreq": [6.25, 18.75]}],
        "turningList": [{
            "models": [1, 2],
            "turnDownDepth": [970.0, 910.0],
            "turnUpDepth": [120.0, 260.0],
        }],
    }
    return {
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {"type": "object"},
                    "examples": {
                        "flat": {"summary": "平铺请求", "value": request_example},
                        "wrapped": {"summary": "统一门户请求", "value": wrapped},
                    },
                }
            },
        },
        "responses": {
            "200": {
                "description": "声道、截止频率和模态反转深度计算成功",
                "content": {"application/json": {"example": {**response, "ResultCode": 0}}},
            }
        },
    }


OPENAPI_EXTRA = openapi_extra()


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
        "srcDepth": core._api_int(data, ("srcDepth",), None, "发射深度 srcDepth"),
        "minFreq": core._api_int(
            data, ("minFreq",), DEFAULTS["minFreq"], "最小频率 minFreq"
        ),
        "maxFreq": core._api_int(
            data, ("maxFreq",), DEFAULTS["maxFreq"], "最大频率 maxFreq"
        ),
        "minDegree": core._api_float(
            data, ("minDegree",), DEFAULTS["minDegree"], "最小发射角 minDegree"
        ),
        "maxDegree": core._api_float(
            data, ("maxDegree",), DEFAULTS["maxDegree"], "最大发射角 maxDegree"
        ),
        "minScanFreq": core._api_float(
            data, ("minScanFreq",), DEFAULTS["minScanFreq"], "扫描频率下界 minScanFreq"
        ),
        "maxScanFreq": core._api_float(
            data, ("maxScanFreq",), DEFAULTS["maxScanFreq"], "扫描频率上界 maxScanFreq"
        ),
    }
    if result["srcDepth"] <= 0:
        raise core.PortalRequestError("srcDepth 必须为正整数。")
    if result["minFreq"] <= 0 or result["maxFreq"] <= 0:
        raise core.PortalRequestError("minFreq 和 maxFreq 必须为正整数。")
    if result["minFreq"] > result["maxFreq"]:
        raise core.PortalRequestError("minFreq 不能大于 maxFreq。")
    if not -90.0 <= result["minDegree"] <= result["maxDegree"] <= 90.0:
        raise core.PortalRequestError(
            "发射角必须位于 -90 到 90°，且 minDegree 不能大于 maxDegree。"
        )
    if result["minScanFreq"] <= 0 or result["maxScanFreq"] <= 0:
        raise core.PortalRequestError("扫描频率上下界必须大于 0 Hz。")
    if result["minScanFreq"] > result["maxScanFreq"]:
        raise core.PortalRequestError("minScanFreq 不能大于 maxScanFreq。")
    return result


def calculate(
    request_payload: Mapping[str, Any],
    core: Any,
    plugin_name: str = PLUGIN_NAME,
    mode_solver: Callable[[float], Sequence[Mapping[str, Any]]] | None = None,
    ice_boundary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    data = _normalise_request(request_payload, core, plugin_name)
    return service.calculate(
        data,
        core,
        mode_solver=mode_solver,
        ice_boundary=ice_boundary,
    )


def handle(payload: Any):
    def build_response(request_payload, core, meta):
        response = calculate(
            request_payload,
            core,
            meta.get("plugin", PLUGIN_NAME),
        )
        return response, None

    return handle_portal_payload(payload, PLUGIN_NAME, build_response)


def create_router():
    return create_portal_router(ROUTE_PATH, handle, OPENAPI_EXTRA)

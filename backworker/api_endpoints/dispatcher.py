"""当前前端使用的统一门户入口。"""

from __future__ import annotations

import asyncio
import atexit
import multiprocessing
import threading
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable

from fastapi import APIRouter, Request

from .. import auth_context
from .. import netcdf_access_lock
from ..compute_parallel import load_compute_parallel_config
from .analyse_2d_rt_rd import handle as handle_analyse_2d_rt
from .analyse_2d_rt_rd_dynamic import handle as handle_analyse_2d_rt_dynamic
from .analyse_2d_tl_rd import handle as handle_analyse_2d_tl
from .analyse_2d_tl_rd_dynamic import handle as handle_analyse_2d_tl_dynamic
from .analyse_3d_rt_rd_dynamic import handle as handle_analyse_3d_rt_dynamic
from .analyse_3d_tl_rd import handle as handle_analyse_3d_tl
from .analyse_3d_tl_rd_dynamic import handle as handle_analyse_3d_tl_dynamic
from .analyse_env_noise import handle as handle_environment_noise
from .analyse_arctic_mixed_layer import handle as handle_arctic_mixed_layer
from .analyse_mesoscale_eddy import handle as handle_mesoscale_eddy
from .analyse_ocean_front import handle as handle_ocean_front
from .analyse_sound_layer import handle as handle_sound_layer
from .waveguide import handle as handle_waveguide
from .analyse_forecast_environment_noise import handle as handle_forecast_environment_noise
from .analyse_regional_forecast_environment_noise import handle as handle_regional_forecast_environment_noise
from .get_dataset_list import handle as handle_dataset_list
from .get_dataset_time_list import handle as handle_dataset_time_list
from .get_env_data_region import handle as handle_env_data_region
from .get_env_data_route import handle as handle_env_data_route
from .get_env_data_station import handle as handle_env_data_station
from .get_realtime_ais import handle as handle_realtime_ais
from .get_regional_weather_forecast import handle as handle_regional_weather_forecast
from .get_regional_ocean_current import handle as handle_regional_ocean_current
from .get_seafloor_features import handle as handle_seafloor_features
from .get_weather_forecast import handle as handle_weather_forecast
from .ice_2d_rt import handle as handle_ice_2d_rt
from .ice_2d_rt_dynamic import handle as handle_ice_2d_rt_dynamic
from .ice_2d_tl import handle as handle_ice_2d_tl
from .ice_3d_rt_rd_dynamic import handle as handle_ice_3d_rt_dynamic
from .ice_3d_tl import handle as handle_ice_3d_tl
from .ice_kraken_2d_tl import handle as handle_ice_kraken_2d_tl
from .ice_kraken_3d_tl import handle as handle_ice_kraken_3d_tl
from .ice_ram_2d_tl import handle as handle_ice_ram_2d_tl
from .ice_ram_3d_tl import handle as handle_ice_ram_3d_tl
from .kraken_2d_tl import handle as handle_kraken_2d_tl
from .kraken_3d_tl import handle as handle_kraken_3d_tl
from .ram_2d_tl import handle as handle_ram_2d_tl
from .ram_3d_tl import handle as handle_ram_3d_tl
from .registry import PORTAL_PLUGIN_SN_MAP


PortalHandler = Callable[[Any], Any]

# 普通声场沿用 4 进程 × 4 方位线程；只有信号余量 1 海里加密切面进入专用
# 8 进程 × 2 方位线程池。两个池共享同一把 NetCDF/HDF5 读取锁。
_COMPUTE_PARALLEL = load_compute_parallel_config()
ACOUSTIC_PROCESS_COUNT = _COMPUTE_PARALLEL["ACOUSTIC_PROCESS_COUNT"]
ACOUSTIC_BEARING_THREADS_PER_PROCESS = _COMPUTE_PARALLEL["ACOUSTIC_BEARING_THREADS_PER_PROCESS"]
ACOUSTIC_GLOBAL_BEARING_LIMIT = (
    ACOUSTIC_PROCESS_COUNT * ACOUSTIC_BEARING_THREADS_PER_PROCESS
)
SIGNAL_EXCESS_SLICE_PROCESS_COUNT = _COMPUTE_PARALLEL["SIGNAL_EXCESS_SLICE_PROCESS_COUNT"]
SIGNAL_EXCESS_SLICE_THREADS_PER_PROCESS = _COMPUTE_PARALLEL["SIGNAL_EXCESS_SLICE_THREADS_PER_PROCESS"]
SIGNAL_EXCESS_SLICE_EXECUTION_PROFILE = "signal-excess-slice"
_ACOUSTIC_PLUGIN_MARKERS = ("TLRD", "RTRD", "ImpulseResponse")
# 编排型接口自身负责把子任务提交到声学进程池，不能再被放进进程池 worker
# 里执行（否则会从 worker 内嵌套使用同一进程池）。它们在主进程线程中运行，
# 由 dispatcher 的进程池并发执行其子任务。
_ORCHESTRATOR_PLUGINS = frozenset({
    "Analyse3DTLRDDynamic",
    "Analyse2DTLRDDynamic",
})
# These handlers only read configuration or remote metadata.  They must not
# queue behind a long-running NetCDF/HDF5 operation.
_NETCDF_FREE_PLUGINS = frozenset({"GetEnvDataSourceList", "FetchTimeToList"})
_ACOUSTIC_PROCESS_POOL: ProcessPoolExecutor | None = None
_SIGNAL_EXCESS_SLICE_PROCESS_POOL: ProcessPoolExecutor | None = None
# 主进程线程也可能并发创建/淘汰进程池（普通声场入口与编排型接口共同触发），
# 用一把线程锁保护全局池引用，避免重复创建多个进程池。
_POOL_LOCK = threading.Lock()
_ACOUSTIC_MP_CONTEXT = multiprocessing.get_context("spawn")
# 由父进程创建，再通过 initializer 注入所有声场 worker。不要在 worker
# 模块导入时各自创建，否则 Windows spawn 下不会得到同一把进程锁。
_NETCDF_READ_LOCK = _ACOUSTIC_MP_CONTEXT.RLock()
# 主 Uvicorn 进程中的普通门户请求同样会在线程池里读取 NetCDF。
# 安装同一把跨进程锁，使主进程和两组声场 worker 的原生库访问互斥。
netcdf_access_lock.install_process_lock(_NETCDF_READ_LOCK)


def _requires_acoustic_process(plugin_name: str) -> bool:
    return any(marker in plugin_name for marker in _ACOUSTIC_PLUGIN_MARKERS)


def _payload_plugin_name(payload: Any) -> str:
    if not isinstance(payload, Mapping):
        return ""
    data = payload.get("Data")
    if not isinstance(data, Mapping):
        return ""
    units = data.get("Units")
    if not isinstance(units, list) or not units or not isinstance(units[0], Mapping):
        return ""
    return str(units[0].get("Plugin") or "").strip()


def _payload_execution_profile(payload: Any) -> str:
    if not isinstance(payload, Mapping):
        return ""
    data = payload.get("Data")
    if not isinstance(data, Mapping):
        return ""
    return str(data.get("ExecutionProfile") or "").strip().lower()


def _requires_signal_excess_slice_pool(payload: Any) -> bool:
    return (
        _payload_execution_profile(payload) == SIGNAL_EXCESS_SLICE_EXECUTION_PROFILE
        and "3DTLRD" in _payload_plugin_name(payload)
    )


def _init_acoustic_worker(netcdf_read_lock) -> None:
    from ..netcdf_access_lock import install_process_lock

    install_process_lock(netcdf_read_lock)


def _get_acoustic_process_pool() -> ProcessPoolExecutor:
    global _ACOUSTIC_PROCESS_POOL
    with _POOL_LOCK:
        if _ACOUSTIC_PROCESS_POOL is None:
            _ACOUSTIC_PROCESS_POOL = ProcessPoolExecutor(
                max_workers=ACOUSTIC_PROCESS_COUNT,
                mp_context=_ACOUSTIC_MP_CONTEXT,
                initializer=_init_acoustic_worker,
                initargs=(_NETCDF_READ_LOCK,),
            )
        return _ACOUSTIC_PROCESS_POOL


def _get_signal_excess_slice_process_pool() -> ProcessPoolExecutor:
    global _SIGNAL_EXCESS_SLICE_PROCESS_POOL
    with _POOL_LOCK:
        if _SIGNAL_EXCESS_SLICE_PROCESS_POOL is None:
            _SIGNAL_EXCESS_SLICE_PROCESS_POOL = ProcessPoolExecutor(
                max_workers=SIGNAL_EXCESS_SLICE_PROCESS_COUNT,
                mp_context=_ACOUSTIC_MP_CONTEXT,
                initializer=_init_acoustic_worker,
                initargs=(_NETCDF_READ_LOCK,),
            )
        return _SIGNAL_EXCESS_SLICE_PROCESS_POOL


def _discard_acoustic_process_pool(pool: ProcessPoolExecutor | None = None) -> None:
    global _ACOUSTIC_PROCESS_POOL
    with _POOL_LOCK:
        current = _ACOUSTIC_PROCESS_POOL
        if current is None or (pool is not None and current is not pool):
            return
        _ACOUSTIC_PROCESS_POOL = None
    current.shutdown(wait=False, cancel_futures=True)


def _discard_signal_excess_slice_process_pool(pool: ProcessPoolExecutor | None = None) -> None:
    global _SIGNAL_EXCESS_SLICE_PROCESS_POOL
    with _POOL_LOCK:
        current = _SIGNAL_EXCESS_SLICE_PROCESS_POOL
        if current is None or (pool is not None and current is not pool):
            return
        _SIGNAL_EXCESS_SLICE_PROCESS_POOL = None
    current.shutdown(wait=False, cancel_futures=True)


atexit.register(_discard_acoustic_process_pool)
atexit.register(_discard_signal_excess_slice_process_pool)

PORTAL_HANDLERS: dict[str, PortalHandler] = {
    "Analyse2DTLRD": handle_analyse_2d_tl,
    "Analyse3DTLRD": handle_analyse_3d_tl,
    "Analyse3DTLRDDynamic": handle_analyse_3d_tl_dynamic,
    "Analyse2DTLRDDynamic": handle_analyse_2d_tl_dynamic,
    "Analyse2DRTRD": handle_analyse_2d_rt,
    "Analyse2DRTRDDynamic": handle_analyse_2d_rt_dynamic,
    "Analyse3DRTRDDynamic": handle_analyse_3d_rt_dynamic,
    "AnalyseIce2DTLRD": handle_ice_2d_tl,
    "AnalyseIce3DTLRD": handle_ice_3d_tl,
    "AnalyseIce2DRTRD": handle_ice_2d_rt,
    "AnalyseIce2DRTRDDynamic": handle_ice_2d_rt_dynamic,
    "AnalyseIce3DRTRDDynamic": handle_ice_3d_rt_dynamic,
    "AnalyseKraken2DTLRD": handle_kraken_2d_tl,
    "AnalyseKraken3DTLRD": handle_kraken_3d_tl,
    "AnalyseIceKraken2DTLRD": handle_ice_kraken_2d_tl,
    "AnalyseIceKraken3DTLRD": handle_ice_kraken_3d_tl,
    "Analyse2DTLRDPE": handle_ram_2d_tl,
    "AnalyseRam3DTLRD": handle_ram_3d_tl,
    "AnalyseIce2DTLRDPE": handle_ice_ram_2d_tl,
    "AnalyseIceRam3DTLRD": handle_ice_ram_3d_tl,
    "GetEnvDataRoute": handle_env_data_route,
    "GetEnvDataRegion": handle_env_data_region,
    "GetEnvDataStation": handle_env_data_station,
    "AnalyseOceanFront": handle_ocean_front,
    "AnalysePetEddy": handle_mesoscale_eddy,
    "GetEnvDataSourceList": handle_dataset_list,
    "FetchTimeToList": handle_dataset_time_list,
    "AnalyseEnvironmentNoise": handle_environment_noise,
    "AnalyseArcticMixedLayer": handle_arctic_mixed_layer,
    "AnalyseSoundLayer": handle_sound_layer,
    "AnalyseWaveguide": handle_waveguide,
    "GetWeatherForecast": handle_weather_forecast,
    "GetRealtimeAIS": handle_realtime_ais,
    "AnalyseForecastEnvironmentNoise": handle_forecast_environment_noise,
    "GetRegionalWeatherForecast": handle_regional_weather_forecast,
    "AnalyseRegionalForecastEnvironmentNoise": handle_regional_forecast_environment_noise,
    "GetRegionalOceanCurrent": handle_regional_ocean_current,
    "GetSeafloorFeatures": handle_seafloor_features,
}

PORTAL_ENDPOINTS = {
    name: (PORTAL_PLUGIN_SN_MAP[name], handler)
    for name, handler in PORTAL_HANDLERS.items()
}


def _error_meta(payload: Any, plugin_name: str = "") -> dict[str, Any] | None:
    if not isinstance(payload, Mapping) or not isinstance(payload.get("Data"), Mapping):
        return None
    data = payload["Data"]
    if not plugin_name:
        units = data.get("Units")
        if isinstance(units, list) and units and isinstance(units[0], Mapping):
            plugin_name = str(units[0].get("Plugin") or "").strip()
    return {
        "wrapped": True,
        "technical_support": str(payload.get("Technical Support") or payload.get("TechnicalSupport") or "XWOcean"),
        "sn": data.get("SN", ""),
        "task_id": data.get("TaskId", ""),
        "self_order": data.get("SelfOrder", 0),
        "plugin": plugin_name,
    }


def _parse_sn(value: Any) -> int:
    if isinstance(value, bool) or value is None or value == "":
        raise ValueError
    number = int(value)
    if isinstance(value, float) and not value.is_integer():
        raise ValueError
    if isinstance(value, str) and value.strip() != str(number):
        raise ValueError
    return number


def resolve_portal_handler(payload: Any) -> tuple[int, str, PortalHandler]:
    from .. import backend_worker as core

    if not isinstance(payload, Mapping):
        raise core.PortalRequestError("请求体必须是 JSON 对象。")
    data = payload.get("Data")
    if not isinstance(data, Mapping):
        raise core.PortalRequestError("统一入口请求体缺少 Data 对象。")
    try:
        sn = _parse_sn(data.get("SN"))
    except (TypeError, ValueError) as exc:
        raise core.PortalRequestError("Data.SN 必须是已登记的整数接口编号。") from exc
    units = data.get("Units")
    if not isinstance(units, list) or len(units) != 1 or not isinstance(units[0], Mapping):
        raise core.PortalRequestError("Data.Units 必须且只能包含一个对象。")
    plugin_name = str(units[0].get("Plugin") or "").strip()
    endpoint = PORTAL_ENDPOINTS.get(plugin_name)
    if endpoint is None:
        raise core.PortalRequestError(f"Plugin='{plugin_name}' 不属于当前前端后端接口。")
    expected_sn, handler = endpoint
    if sn != expected_sn:
        raise core.PortalRequestError(f"Plugin='{plugin_name}' 必须对应 SN={expected_sn}，当前 SN={sn}。")
    return sn, plugin_name, handler


def dispatch(payload: Any, user_id: int | None = None):
    from .. import backend_worker as core

    context_token = auth_context.set_current_user_id(user_id)
    plugin_name = ""
    try:
        _sn, plugin_name, handler = resolve_portal_handler(payload)
        # 声场任务只在 acoustic_environment.acquire() 的 NetCDF 预加载阶段
        # 持锁，后续 4 线程方位计算不受影响。普通门户请求没有统一的预加载
        # 边界，因此在业务入口串行化，避免 Uvicorn 线程池并发进入 netCDF C DLL。
        if _requires_acoustic_process(plugin_name) or plugin_name in _NETCDF_FREE_PLUGINS:
            return handler(payload)
        with netcdf_access_lock.locked():
            return handler(payload)
    except core.PortalRequestError as exc:
        meta = _error_meta(payload, plugin_name)
        error_plugin = str(meta.get("plugin") or "") if meta else ""
        return core._portal_failure(exc, 400, meta, error_plugin)
    finally:
        auth_context.reset_current_user_id(context_token)


def _dispatch_signal_excess_slice(payload: Any, user_id: int | None = None):
    """专用池 worker 入口：仅把当前余量切面任务的方位线程数限制为 2。"""
    from .. import backend_worker as core

    # 先吸收磁盘配置更新，再施加本次专用覆盖，避免 common.handle 的热更新把 2 线程覆盖掉。
    core._reload_config_if_changed()
    previous = core.CONFIG.get("BEARING_THREADS_PER_SOURCE", 4)
    core.CONFIG["BEARING_THREADS_PER_SOURCE"] = SIGNAL_EXCESS_SLICE_THREADS_PER_PROCESS
    try:
        return dispatch(payload, user_id)
    finally:
        core.CONFIG["BEARING_THREADS_PER_SOURCE"] = previous


async def dispatch_async(payload: Any, user_id: int | None = None):
    """普通声场走 4×4；余量加密切面走专用 8×2；其他请求走轻量线程。"""
    plugin_name = _payload_plugin_name(payload)
    # 编排型接口在主进程线程运行，再由其把子任务并发提交到声学进程池。
    if plugin_name in _ORCHESTRATOR_PLUGINS:
        return await asyncio.to_thread(dispatch, payload, user_id)
    if not _requires_acoustic_process(plugin_name):
        return await asyncio.to_thread(dispatch, payload, user_id)

    loop = asyncio.get_running_loop()
    signal_excess_slice = _requires_signal_excess_slice_pool(payload)
    for attempt in range(2):
        pool = (
            _get_signal_excess_slice_process_pool()
            if signal_excess_slice
            else _get_acoustic_process_pool()
        )
        try:
            worker = _dispatch_signal_excess_slice if signal_excess_slice else dispatch
            return await loop.run_in_executor(pool, worker, payload, user_id)
        except BrokenProcessPool:
            # 原生求解器异常退出只淘汰子进程池，不再带崩主后端；重建后重试一次。
            if signal_excess_slice:
                _discard_signal_excess_slice_process_pool(pool)
            else:
                _discard_acoustic_process_pool(pool)
            if attempt:
                raise
    raise RuntimeError("声场计算进程池不可用。")


def payload_plugin_name(payload: Any) -> str:
    return _payload_plugin_name(payload)


def payload_execution_profile(payload: Any) -> str:
    return _payload_execution_profile(payload)


def requires_acoustic_process(plugin_name: str) -> bool:
    return _requires_acoustic_process(plugin_name)


def create_router():
    router = APIRouter()

    @router.post("/", summary="当前前端统一门户接口")
    async def unified_portal_endpoint(request: Request):
        from .. import backend_worker as core

        payload = await core._request_payload(request)
        user = getattr(request.state, "user", None)
        return await dispatch_async(payload, int(user["id"]) if user else None)

    return router

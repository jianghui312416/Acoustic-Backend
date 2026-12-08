"""三维连续声场（动态分析）传播损失接口。

本接口本质是对多个 ``Analyse3DTLRD`` 计算的编排：按时间、频率或声源深度
维度把请求拆成多个单点位三维传播损失任务，提交到后端声学进程池并发执行，
再按点位顺序把每一帧的标准三维 TL 结果放入 ``frames`` 数组一次性返回。

并发规模由后端配置文件决定：
- 帧间并发受 ``ACOUSTIC_PROCESS_COUNT``（声学进程池进程数）限制；
- 每个进程内部的方位线程数受 ``BEARING_THREADS_PER_SOURCE`` 限制。
因此多个动态分析请求即使同时到达，也不会超过配置的进程/线程上限。

前端据此在「动态分析」菜单里用滑杆切换渲染的声场体，渲染方式与普通三维
声场完全一致。
"""

from __future__ import annotations

from concurrent.futures.process import BrokenProcessPool

from .common import (
    apply_fixed_acoustic_model,
    create_portal_router,
    handle_portal_payload,
    prune_3d_tl_job_artifacts,
)


PLUGIN_NAME = "Analyse3DTLRDDynamic"
ROUTE_PATH = "/Analyse3DTLRDDynamic"

VALID_DYNAMIC_AXES = frozenset({"time", "frequency", "sourceDepth"})
VALID_ACOUSTIC_MODELS = frozenset({"bellhop", "ram", "kraken"})
# 单次动态分析最多允许的点位数，避免一次请求计算过多声场拖垮进程池。
MAX_DYNAMIC_FRAMES = 60

_DYNAMIC_REQUEST_KEYS = ("dynamicAxis", "dynamicValues", "acousticModel", "ice")


def _dynamic_axis_and_values(request_payload):
    from .. import backend_worker as core

    axis = str(request_payload.get("dynamicAxis") or "").strip()
    if axis not in VALID_DYNAMIC_AXES:
        raise core.PortalRequestError(
            "dynamicAxis 仅支持 time、frequency、sourceDepth 三种取值。"
        )
    raw_values = request_payload.get("dynamicValues")
    if not isinstance(raw_values, (list, tuple)) or not raw_values:
        raise core.PortalRequestError("dynamicValues 必须是非空数组。")
    if len(raw_values) > MAX_DYNAMIC_FRAMES:
        raise core.PortalRequestError(
            f"动态分析点位数不能超过 {MAX_DYNAMIC_FRAMES} 个。"
        )
    return axis, list(raw_values)


def _dynamic_axis_label(axis, value):
    if axis == "time":
        return str(value).replace("T", " ")[:16]
    if axis == "frequency":
        return f"{value} Hz"
    return f"{value} m"


def _frame_request(base_request, axis, value):
    from .. import backend_worker as core

    request = dict(base_request)
    for key in _DYNAMIC_REQUEST_KEYS:
        request.pop(key, None)
    if axis == "time":
        time_text = str(value).strip()
        if not time_text:
            raise core.PortalRequestError("动态分析时间点不能为空。")
        # 门户要求环境场时间与重构时间保持一致。
        request["time"] = time_text
        request["rtime"] = time_text
    elif axis == "frequency":
        try:
            frequency = float(value)
        except (TypeError, ValueError) as exc:
            raise core.PortalRequestError("动态分析频率点必须是数值。") from exc
        if frequency <= 0:
            raise core.PortalRequestError("动态分析频率点必须为正数。")
        request["minFreq"] = frequency
        request["maxFreq"] = frequency
    else:
        try:
            depth = float(value)
        except (TypeError, ValueError) as exc:
            raise core.PortalRequestError("动态分析声源深度必须是数值。") from exc
        if depth <= 0:
            raise core.PortalRequestError("动态分析声源深度必须为正数。")
        request["srcDepth"] = depth
    return request


def _run_dynamic_frame(request_payload, axis, value, model, ice):
    """在声学进程池 worker 中计算单个点位的一帧三维传播损失。

    该函数必须是模块级可 pickle 函数，才能交给 ``ProcessPoolExecutor``。
    """
    from .. import backend_worker as core

    # 吸收磁盘配置更新，使本帧采用的并行线程数与当前配置一致。
    core._reload_config_if_changed()
    frame_request = _frame_request(request_payload, axis, value)
    params, row, col, sector = core._portal_3d_params(frame_request, model)
    apply_fixed_acoustic_model(params, model)
    params["compute_rays"] = False
    if ice:
        # 冰区按固定冰下协议构造：移除普通波束参数并附加冰层数据。
        for key in ("grazingAngle", "beamWidth"):
            frame_request.pop(key, None)
        params["ice_reflection_enabled"] = True
        params["ice_data"] = core._portal_ice_data_path(frame_request)
    job_id, job_dir, _ = core._run_portal_job(params)
    if ice:
        response_payload = core._build_ice_3d_transmission_loss_response(
            job_dir, row, col, sector, params.get("freq_hz"), params
        )
    else:
        response_payload = core._build_3d_transmission_loss_response(
            job_dir, row, col, sector, params.get("freq_hz")
        )
    prune_3d_tl_job_artifacts(job_dir)
    return {
        "value": value,
        "label": _dynamic_axis_label(axis, value),
        "jobId": job_id,
        "response": response_payload,
    }


def _run_frames_in_parallel(request_payload, axis, values, model, ice):
    """把全部点位提交到声学进程池并发执行，按提交顺序收集结果。

    并发进程数由 ``ACOUSTIC_PROCESS_COUNT`` 决定；本函数只负责编排，不再
    额外创建进程池，避免超过后端配置的进程/线程上限。
    """
    from . import dispatcher as portal_dispatcher

    def submit_all(pool):
        return [
            pool.submit(_run_dynamic_frame, request_payload, axis, value, model, ice)
            for value in values
        ]

    pool = portal_dispatcher._get_acoustic_process_pool()
    futures = submit_all(pool)
    try:
        frames = [future.result() for future in futures]
    except BrokenProcessPool:
        # 原生求解器异常退出只淘汰该进程池，重建后再重试一次。
        for future in futures:
            future.cancel()
        portal_dispatcher._discard_acoustic_process_pool(pool)
        pool = portal_dispatcher._get_acoustic_process_pool()
        frames = [future.result() for future in submit_all(pool)]
    except Exception:
        for future in futures:
            future.cancel()
        raise
    return frames


def handle(payload):
    def build_response(request_payload, core, meta):
        core._reject_unsupported_request_fields(
            request_payload,
            core.PORTAL_3D_TL_DYNAMIC_REQUEST_FIELDS,
            meta.get("plugin", PLUGIN_NAME),
        )
        axis, values = _dynamic_axis_and_values(request_payload)
        model = str(request_payload.get("acousticModel") or "bellhop").strip().lower()
        if model not in VALID_ACOUSTIC_MODELS:
            raise core.PortalRequestError(
                "acousticModel 仅支持 bellhop、ram、kraken。"
            )
        ice = bool(request_payload.get("ice"))

        frames = _run_frames_in_parallel(request_payload, axis, values, model, ice)
        first_job_id = frames[0]["jobId"] if frames else None
        return {
            "dynamicAxis": axis,
            "dynamicValues": values,
            "dynamicLabels": [frame["label"] for frame in frames],
            "frameCount": len(frames),
            "frames": frames,
        }, first_job_id

    return handle_portal_payload(
        payload, PLUGIN_NAME, build_response, persist_response=False
    )


def create_router(openapi_extra):
    return create_portal_router(ROUTE_PATH, handle, openapi_extra)

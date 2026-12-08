"""二维连续声场（动态分析）传播损失接口。

本接口本质是对多个 ``Analyse2DTLRD`` 计算的编排：按时间、频率或声源深度
维度把请求拆成多个单点位的二维传播损失任务，提交到后端声学进程池并发执行，
再按点位顺序把每一帧的标准二维 TL 结果放入 ``frames`` 数组一次性返回。

并发规模由后端配置文件决定（``ACOUSTIC_PROCESS_COUNT`` /
``BEARING_THREADS_PER_SOURCE``）。本接口不涉及声线显示。
"""

from __future__ import annotations

from concurrent.futures.process import BrokenProcessPool

from .analyse_3d_tl_rd_dynamic import (
    VALID_ACOUSTIC_MODELS,
    _dynamic_axis_and_values,
    _dynamic_axis_label,
    _frame_request,
)
from .common import (
    apply_fixed_acoustic_model,
    create_portal_router,
    handle_portal_payload,
)


PLUGIN_NAME = "Analyse2DTLRDDynamic"
ROUTE_PATH = "/Analyse2DTLRDDynamic"


def _run_dynamic_2d_frame(request_payload, axis, value, model, ice):
    """在声学进程池 worker 中计算单个点位的一帧二维传播损失。"""
    from .. import backend_worker as core

    core._reload_config_if_changed()
    frame_request = _frame_request(request_payload, axis, value)
    params, row, col = core._portal_2d_tl_params(frame_request, model)
    apply_fixed_acoustic_model(params, model)
    params["compute_rays"] = False
    if ice:
        for key in ("grazingAngle", "beamWidth"):
            frame_request.pop(key, None)
        params["ice_reflection_enabled"] = True
        params["ice_data"] = core._portal_ice_data_path(frame_request)
    job_id, job_dir, _ = core._run_portal_job(params)
    if ice:
        response_payload = core._build_ice_2d_transmission_loss_response(
            job_dir, row, col, params.get("freq_hz"), params
        )
    else:
        response_payload = core._build_2d_transmission_loss_response(
            job_dir, row, col, params.get("freq_hz")
        )
    return {
        "value": value,
        "label": _dynamic_axis_label(axis, value),
        "jobId": job_id,
        "response": response_payload,
    }


def _run_frames_in_parallel(request_payload, axis, values, model, ice):
    from . import dispatcher as portal_dispatcher

    def submit_all(pool):
        return [
            pool.submit(_run_dynamic_2d_frame, request_payload, axis, value, model, ice)
            for value in values
        ]

    pool = portal_dispatcher._get_acoustic_process_pool()
    futures = submit_all(pool)
    try:
        frames = [future.result() for future in futures]
    except BrokenProcessPool:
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
            core.PORTAL_2D_TL_DYNAMIC_REQUEST_FIELDS,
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

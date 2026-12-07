"""门户接口共用工具。

这里放门户接口重复使用的协议适配代码：创建 FastAPI 路由、统一捕获错误、
统一包装门户响应。模型计算和任务编排放在 ``backworker.services``。
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Request

from ..netcdf_access_lock import locked as netcdf_locked

logger = logging.getLogger(__name__)


_TL_TEMPLATE_FILENAMES = {
    "Point2D_TL.env",
    "Point2D_TL.ssp",
    "Point2D_TL.bty",
    "Point2D_TL.ati",
    "Point2D_TL.trc",
}


def prune_3d_tl_job_artifacts(job_dir: str | os.PathLike[str]) -> int:
    """删除三维 TL 已汇总后不再使用的 Bellhop 中间产物。

    根目录的二维/三维 TL NetCDF 会继续用于工作区、下载和阵列声场；每个
    方位的 TL ENV 及其外部 SSP/边界文件也会保留，以便后续生成原生 arrivals。
    """
    root = Path(job_dir)
    candidates = [
        root / "ray2d_section.nc",
        root / "ray3d_wgs84.nc",
        root / "interactive_panels.json",
        root / "multisource_manifest.json",
        root / "multisource_results.json",
    ]
    sources_dir = root / "sources"
    if sources_dir.is_dir():
        candidates.extend(
            path
            for path in sources_dir.rglob("*")
            if path.is_file() and path.name not in _TL_TEMPLATE_FILENAMES
        )

    removed = 0
    for path in candidates:
        try:
            path.unlink(missing_ok=True)
            removed += 1
        except OSError as exc:
            logger.warning("清理三维传播损失中间文件失败 path=%s: %s", path, exc)
    return removed


PortalBusiness = Callable[[dict[str, Any], Any, dict[str, Any]], tuple[dict[str, Any], str | None]]


def apply_fixed_acoustic_model(params: dict[str, Any], model: str) -> None:
    
    fixed_model = str(model).strip().lower()
    if fixed_model not in {"bellhop", "kraken", "ram"}:
        raise ValueError(f"未知的固定声学模型：{model}")
    params["acoustic_model"] = fixed_model


def handle_portal_payload(
    payload: Any,
    plugin_name: str,
    build_response: PortalBusiness,
    *,
    persist_response: bool = True,
):
    """按统一门户格式处理一次请求。

    build_response 只负责本接口自己的业务逻辑，并返回：
    - response_payload：放入门户响应 Response 字段的业务结果；
    - job_id：如果该接口会启动计算任务，就返回任务号；否则返回 None。
    """
    from .. import auth_context
    from .. import backend_worker as core

    meta = None
    job_id = None
    try:
        core._reload_config_if_changed()
        request_payload, meta = core._portal_unit_request(payload, plugin_name)
        response_payload, job_id = build_response(request_payload, core, meta)
        # 归档到已有声场主目录的二维切面沿用主任务号，但不能把数据库中
        # 主任务的 Analyse3DTLRD 插件类型覆盖成某个二维方位插件。
        if not request_payload.get("fieldTaskId"):
            auth_context.register_job(job_id, plugin_name, "completed")
        # 只有明确需要 JSON 快照的接口才保存响应；声场/TL 接口依赖保留的
        # NetCDF 与按方位过程文件恢复，避免重复保存大响应体。
        if job_id and persist_response and not request_payload.get("fieldTaskId"):
            try:
                job_dir = os.path.join(core.JOBS_DIR, str(job_id))
                if os.path.isdir(job_dir):
                    core._write_json(
                        os.path.join(job_dir, f"response_{plugin_name}.json"),
                        response_payload,
                    )
            except Exception as exc:
                logger.warning("保存接口响应失败 job=%s plugin=%s: %s", job_id, plugin_name, exc)
        wrapped = core._wrap_portal_response(response_payload, meta, plugin_name, job_id)
        return core._api_json_response(wrapped)
    except core.PortalRequestError as exc:
        return core._portal_failure(exc, 400, meta, plugin_name)
    except Exception as exc:
        return core._portal_failure(exc, 500, meta, plugin_name)


def create_portal_router(route_path: str, handle: Callable[[Any], Any], openapi_extra):
    """创建只有一个 POST 接口的路由。

    每个接口文件只需要提供路径、OpenAPI 示例和 handle 函数即可。
    """
    router = APIRouter()

    @router.post(route_path, openapi_extra=openapi_extra)
    async def api_endpoint(request: Request):
        from .. import backend_worker as core

        payload = await core._request_payload(request)

        def run_serialized():
            # 独立路由不经过 dispatcher；在工作线程入口使用同一把锁。
            with netcdf_locked():
                return handle(payload)

        return await asyncio.to_thread(run_serialized)

    return router

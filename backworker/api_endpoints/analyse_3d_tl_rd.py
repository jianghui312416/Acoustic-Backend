"""三维传播损失接口。"""

from .common import (
    apply_fixed_acoustic_model,
    create_portal_router,
    handle_portal_payload,
    prune_3d_tl_job_artifacts,
)


PLUGIN_NAME = "Analyse3DTLRD"
ROUTE_PATH = "/Analyse3DTLRD"


def handle(payload):
    def build_response(request_payload, core, meta):
        core._reject_unsupported_request_fields(
            request_payload,
            core.PORTAL_3D_TL_REQUEST_FIELDS,
            meta.get("plugin", PLUGIN_NAME),
        )

        params, row, col, sector = core._portal_3d_params(request_payload)
        apply_fixed_acoustic_model(params, "bellhop")
        params["compute_rays"] = False
        job_id, job_dir, _ = core._run_portal_job(params)
        response_payload = core._build_3d_transmission_loss_response(
            job_dir, row, col, sector, params.get("freq_hz")
        )
        prune_3d_tl_job_artifacts(job_dir)
        return response_payload, job_id

    return handle_portal_payload(payload, PLUGIN_NAME, build_response, persist_response=False)


def create_router(openapi_extra):
    return create_portal_router(ROUTE_PATH, handle, openapi_extra)

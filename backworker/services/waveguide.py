"""波导分析计算、环境装配与 Kraken 模态搜索。

接口从环境再分析数据读取单点声速剖面，默认经 EMD/Hilbert 选阶和
VMD 慢变重构后，用 WKB 计算声道轴与理论模态截止频率，并用
KRAKENC 扫频得到工程有效截止频率。
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import database_source, ice_reflection_trc
from ..waveguide_dispersion import analyse_sound_channel, calculate_cutoff_frequencies
from . import sound_speed_profile_emd_vmd

# 网页版“波导模块”聊天给出的示例工程判据。复水平波数的虚部会换算为
# dB/km；至少一个模态不超过此阈值时，该频率视为可有效传播。
EFFECTIVE_ATTENUATION_THRESHOLD_DB_PER_KM = 0.1
EFFECTIVE_COARSE_SCAN_COUNT = 17
EFFECTIVE_REFINEMENT_STEPS = 7
MAX_OUTPUT_MODES = 100
NEPERS_TO_DB = 20.0 / math.log(10.0)
ICE_WAVEGUIDE_DOMAIN_RADIUS_KM = 5.0

PROJECT_DIR = Path(__file__).resolve().parents[2]
KRAKENC_EXECUTABLE = PROJECT_DIR / "krakenc.exe"

def load_profile(data: Mapping[str, Any], core: Any) -> tuple[np.ndarray, np.ndarray, float]:
    """读取环境声速并默认返回 EMD/Hilbert 选阶后的 VMD 重构剖面。"""
    lon = np.asarray([data["coordX"]], dtype=np.float64)
    lat = np.asarray([data["coordY"]], dtype=np.float64)
    bottom = float(core._env_bottom_depths(
        lon, lat, data["dataSource"], data["time"]
    )[0])
    if not math.isfinite(bottom) or bottom <= 0.0:
        raise core.PortalRequestError("查询位置位于陆地或缺少有效水深数据。")
    if float(data["srcDepth"]) >= bottom:
        raise core.PortalRequestError(
            f"srcDepth={data['srcDepth']} m 必须小于当前位置水深 {bottom:.3f} m。"
        )

    depth, values = core._env_read_profiles(
        lon,
        lat,
        "DT_ENV_SOUND",
        data["time"],
        data_source=data["dataSource"],
    )
    speed = np.asarray(values, dtype=np.float64)
    speed = speed[:, 0] if speed.ndim == 2 else speed.reshape(-1)
    depth = np.asarray(depth, dtype=np.float64).reshape(-1)
    valid = (
        np.isfinite(depth) & np.isfinite(speed)
        & (depth >= 0.0) & (speed >= 1300.0) & (speed <= 1800.0)
    )
    depth, speed = depth[valid], speed[valid]
    if depth.size < 2:
        raise core.PortalRequestError("环境数据中没有足够的有效声速剖面点。")
    order = np.argsort(depth)
    depth, speed = depth[order], speed[order]
    unique_depth, unique_index = np.unique(depth, return_index=True)
    depth, speed = unique_depth, speed[unique_index]

    bottom_speed = float(np.interp(bottom, depth, speed))
    inside = depth < bottom
    depth, speed = depth[inside], speed[inside]
    if not depth.size or depth[0] > 0.0:
        surface_speed = float(speed[0]) if speed.size else bottom_speed
        depth = np.r_[0.0, depth]
        speed = np.r_[surface_speed, speed]
    depth = np.r_[depth, bottom]
    speed = np.r_[speed, bottom_speed]

    # 浅海或稀疏环境剖面不足 5 点时补足分析网格；不改变原剖面的端点和形状。
    if depth.size < 5:
        analysis_depth = np.linspace(0.0, bottom, 5)
        speed = np.interp(analysis_depth, depth, speed)
        depth = analysis_depth
    try:
        reconstructed = sound_speed_profile_emd_vmd.reconstruct_sound_speed_profile(
            depth,
            speed,
        )
    except ValueError as exc:
        raise core.PortalRequestError(f"声速剖面 VMD 重构失败：{exc}") from exc
    reconstructed_depth = np.asarray(
        reconstructed["uniform_depth_grid_m"], dtype=np.float64
    )
    reconstructed_speed = np.asarray(
        reconstructed["uniform_reconstructed_sound_speed_mps"], dtype=np.float64
    )
    return reconstructed_depth, reconstructed_speed, bottom


def ice_boundary_parameters(data: Mapping[str, Any], core: Any) -> dict[str, float | str]:
    """按冰反射宏选取文件，提取当前请求的局部冰面反射参数。"""
    source = ice_reflection_trc._normalise_ice_data_source()
    ice_path = ice_reflection_trc.selected_ice_data_path(None, source)
    if ice_path is None:
        kind = ice_reflection_trc.reflection_data_kind(source)
        if kind is None:
            raise core.PortalRequestError(
                "ICESAT2 反射入口需要在 ice_reflection_trc.py 设置 ICESAT2_ICE_DATA_FILE"
            )
        if kind == "ice":
            ice_path = Path(core._portal_ice_data_path(data))
        else:
            try:
                mode = database_source.data_source_mode(core.CONFIG, kind, "file")
                if mode == "file":
                    path = Path(database_source.data_source_file(core.CONFIG, kind))
                    ice_path = path if path.is_absolute() else PROJECT_DIR / path
                else:
                    ice_path = Path(database_source.resolve_data_file(
                        core.CONFIG,
                        mode,
                        kind,
                        data_source=str(data.get("dataSource") or "EnvReanalysis"),
                        time_value=str(data.get("time") or ""),
                    ))
            except (FileNotFoundError, ValueError) as exc:
                raise core.PortalRequestError(f"{source} 海冰文件定位失败：{exc}") from exc
    if not Path(ice_path).is_file():
        raise core.PortalRequestError(f"{source} 海冰数据文件不存在：{ice_path}")

    portal_ice = core._portal_ice_config()
    # IS2SITMOGR4 为约 25 km 月度格网；原来的 5 km 波导域常无有效网格。
    default_radius_km = 100.0 if source == "ICESAT2" else ICE_WAVEGUIDE_DOMAIN_RADIUS_KM
    radius_km = float(portal_ice.get("DOMAIN_RADIUS_KM", default_radius_km))
    try:
        result = ice_reflection_trc.resolve_bumden_domain(
            ice_path,
            float(data["coordY"]),
            float(data["coordX"]),
            radius_km,
            aggregate=str(portal_ice.get("DOMAIN_AGGREGATE", "median")),
            min_domain_cells=int(portal_ice.get("MIN_DOMAIN_CELLS", 3)),
            data_source=source,
        )
        ice_reflection_trc.validate_reflection_data_time(result, str(data["time"]))
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise core.PortalRequestError(f"冰区波导无法生成局部冰面反射参数：{exc}") from exc

    kraken_ice = core.CONFIG.get("KRAKEN_CONFIG", {}).get("ICE", {})
    bumden = float(result["BUMDEN_domain"])
    return {
        # 冰区波导使用独立生成的 .trc，避免依赖当前二进制中
        # 可能未编译启用的内置 Twersky 分支。
        "TOP_BOUNDARY": "F",
        "DATA_SOURCE": source,
        "BUMDEN": max(bumden, 0.0),
        "ETA_M": float(kraken_ice.get("ETA_M", 8.2)),
        "XI_M": float(kraken_ice.get("XI_M", 5.1)),
    }


def kraken_modes_at_frequency(
    frequency_hz: float,
    depth_m: Sequence[float],
    speed_mps: Sequence[float],
    water_depth_m: float,
    source_depth_m: float,
    output_dir: str | Path,
    ice_boundary: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    # Kraken 结果读取依赖 netCDF4；延迟导入可让纯协议校验和 WKB 单元测试
    # 在没有完整模型运行依赖的轻量环境中正常执行。
    from ..kraken_model.config import load_config as load_kraken_config
    from ..kraken_model.runner import KrakenRunner

    executable_override = (
        {"KRAKEN": str(KRAKENC_EXECUTABLE)} if KRAKENC_EXECUTABLE.is_file() else {}
    )
    overrides = {
        # 这里只计算模态，不运行 FIELD；用最小合法网格绕开声场网格配置，
        # 同时减少无关的配置和内存开销。
        "TL_N_RANGE": 2,
        "TL_N_RD": 2,
        "EXECUTABLES": executable_override,
        "ENVIRONMENT": {
            "FREQUENCY_HZ": float(frequency_hz),
            "WATER_DEPTH_M": float(water_depth_m),
            "SOUND_SPEED_PROFILE": [
                [float(z), float(c)] for z, c in zip(depth_m, speed_mps)
            ],
            "PHASE_SPEED_MAX_MPS": max(1700.0, float(np.max(speed_mps)) + 100.0),
        },
        "FIELD": {
            "SOURCE_DEPTHS_M": [float(source_depth_m)],
            "RECEIVER_DEPTHS_M": [float(source_depth_m)],
        },
        "RUNTIME": {"RUN_FIELD": False},
        "OUTPUT": {"WRITE_NETCDF": False},
    }
    if ice_boundary is not None:
        trc_file = Path(output_dir) / (
            f"ice_waveguide_{ice_reflection_trc.freq_tag(frequency_hz)}Hz.trc"
        )
        ice_reflection_trc.generate_ice_reflection_trc(
            trc_file,
            float(frequency_hz),
            bumden_domain_ridges_per_km=float(ice_boundary["BUMDEN"]),
            data_source=str(ice_boundary.get("DATA_SOURCE") or "HYCOM"),
            geometry=ice_reflection_trc.GeometryParams(
                eta_m=float(ice_boundary["ETA_M"]),
                xi_m=float(ice_boundary["XI_M"]),
            ),
            full_grazing_angle_domain=True,
        )
        overrides["ENVIRONMENT"].update({
            "TOP_BOUNDARY": "F",
            "TOP_REFLECTION_FILE": str(trc_file),
        })
    config = load_kraken_config(overrides=overrides)
    result = KrakenRunner(config).run(output_dir=output_dir, run_field=False)
    modes = result.get("mode_summary", {}).get("modes", [])
    return [dict(item) for item in modes if isinstance(item, Mapping)]


def _mode_attenuation_db_per_km(mode: Mapping[str, Any]) -> float:
    try:
        imaginary_wavenumber = abs(float(mode["wavenumber_imag"]))
    except (KeyError, TypeError, ValueError):
        return math.inf
    if not math.isfinite(imaginary_wavenumber):
        return math.inf
    return NEPERS_TO_DB * 1000.0 * imaginary_wavenumber


def _has_effective_mode(
    modes: Sequence[Mapping[str, Any]],
    threshold_db_per_km: float = EFFECTIVE_ATTENUATION_THRESHOLD_DB_PER_KM,
) -> bool:
    return any(
        _mode_attenuation_db_per_km(mode) <= threshold_db_per_km
        for mode in modes
    )


def find_effective_cutoff_frequency(
    theoretical_cutoff_hz: float,
    min_scan_hz: float,
    max_scan_hz: float,
    solve_modes: Callable[[float], Sequence[Mapping[str, Any]]],
) -> tuple[float, list[dict[str, Any]]]:
    """按“模态存在且衰减不超过阈值”的定义搜索有效截止频率。"""
    lower = max(float(theoretical_cutoff_hz), float(min_scan_hz))
    upper = float(max_scan_hz)
    if lower > upper:
        raise ValueError(
            f"理论截止频率 {theoretical_cutoff_hz:.6g} Hz 超出扫描上界 {upper:.6g} Hz。"
        )

    cache: dict[float, list[dict[str, Any]]] = {}

    def modes_at(frequency: float) -> list[dict[str, Any]]:
        key = round(float(frequency), 9)
        if key not in cache:
            cache[key] = [dict(item) for item in solve_modes(float(frequency))]
        return cache[key]

    lower_modes = modes_at(lower)
    if _has_effective_mode(lower_modes):
        return lower, lower_modes
    if math.isclose(lower, upper, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError("扫描频率点没有满足衰减阈值的有效 Kraken 模态。")

    previous = lower
    bracket: tuple[float, float] | None = None
    for frequency in np.linspace(lower, upper, EFFECTIVE_COARSE_SCAN_COUNT)[1:]:
        current = float(frequency)
        if _has_effective_mode(modes_at(current)):
            bracket = previous, current
            break
        previous = current
    if bracket is None:
        raise ValueError(
            "在扫描频率范围内没有找到满足衰减阈值 "
            f"{EFFECTIVE_ATTENUATION_THRESHOLD_DB_PER_KM:g} dB/km 的 Kraken 模态。"
        )

    invalid_frequency, valid_frequency = bracket
    for _ in range(EFFECTIVE_REFINEMENT_STEPS):
        middle = 0.5 * (invalid_frequency + valid_frequency)
        if _has_effective_mode(modes_at(middle)):
            valid_frequency = middle
        else:
            invalid_frequency = middle
    effective = max(float(theoretical_cutoff_hz), valid_frequency)
    return effective, modes_at(valid_frequency)


def _crossings(depth: np.ndarray, speed: np.ndarray, level: float) -> list[float]:
    crossings: list[float] = []
    for index in range(depth.size - 1):
        y0 = float(speed[index] - level)
        y1 = float(speed[index + 1] - level)
        if math.isclose(y0, 0.0, abs_tol=1.0e-10):
            crossings.append(float(depth[index]))
        if y0 * y1 < 0.0:
            fraction = -y0 / (y1 - y0)
            crossings.append(float(depth[index] + fraction * (depth[index + 1] - depth[index])))
    return sorted(set(round(item, 9) for item in crossings))


def _turning_list(
    modes: Sequence[Mapping[str, Any]],
    depth: np.ndarray,
    speed: np.ndarray,
    axis_depth: float,
) -> dict[str, list[Any]]:
    model_numbers: list[int] = []
    down_depths: list[float] = []
    up_depths: list[float] = []
    all_have_upper = True
    for mode in sorted(modes, key=lambda item: int(item.get("mode", 0))):
        if len(model_numbers) >= MAX_OUTPUT_MODES:
            break
        try:
            model = int(mode["mode"])
            phase_speed = float(mode["phase_speed_mps"])
        except (KeyError, TypeError, ValueError):
            continue
        if model <= 0 or model > MAX_OUTPUT_MODES or not math.isfinite(phase_speed):
            continue
        crossings = _crossings(depth, speed, phase_speed)
        upper = [item for item in crossings if item < axis_depth]
        lower = [item for item in crossings if item > axis_depth]
        if not lower:
            continue
        model_numbers.append(model)
        down_depths.append(round(min(lower), 6))
        if upper:
            up_depths.append(round(max(upper), 6))
        else:
            # 海面是物理边界，不是 c(z) = 模态相速定义的折射
            # 反转点。表面声道没有上折射反转深度时应返回空数组，
            # 不能用 0 m 代替。
            all_have_upper = False
    return {
        "models": model_numbers,
        "turnDownDepth": down_depths,
        "turnUpDepth": up_depths if all_have_upper else [],
    }


def calculate(
    data: Mapping[str, Any],
    core: Any,
    mode_solver: Callable[[float], Sequence[Mapping[str, Any]]] | None = None,
    ice_boundary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    depth, speed, water_depth = load_profile(data, core)
    # load_profile 已统一返回 VMD 重构剖面；声道轴、截止频率、
    # Kraken 模态和反转深度都基于同一重构结果，避免前端剖面
    # 与声道轴使用不同数据定义。
    channel = analyse_sound_channel(
        depth, speed, axis_method="vmd_reconstructed_profile"
    )
    cutoffs = calculate_cutoff_frequencies(
        channel["analysis_depth_m"],
        channel["analysis_speed_mps"],
        reference_speed_mps=channel["reference_speed_mps"],
        max_mode=MAX_OUTPUT_MODES,
    )
    if not cutoffs:
        raise core.PortalRequestError("当前声速剖面没有识别出可计算截止频率的波导声道。")
    waveguide_cutoff = float(cutoffs[0]["cutoff_frequency_hz"])

    with tempfile.TemporaryDirectory(prefix="waveguide_kraken_") as temporary_dir:
        raw_solver = mode_solver
        if raw_solver is None:
            raw_solver = lambda frequency: kraken_modes_at_frequency(
                frequency,
                depth,
                speed,
                water_depth,
                float(data["srcDepth"]),
                temporary_dir,
                ice_boundary,
            )
        mode_cache: dict[float, list[dict[str, Any]]] = {}

        def solver(frequency: float) -> list[dict[str, Any]]:
            key = round(float(frequency), 9)
            if key not in mode_cache:
                mode_cache[key] = [dict(item) for item in raw_solver(float(frequency))]
            return mode_cache[key]

        try:
            effective_cutoff, effective_modes = find_effective_cutoff_frequency(
                waveguide_cutoff,
                float(data["minScanFreq"]),
                float(data["maxScanFreq"]),
                solver,
            )
            operating_frequency = max(
                effective_cutoff,
                0.5 * (float(data["minFreq"]) + float(data["maxFreq"])),
            )
            operating_modes = [dict(item) for item in solver(operating_frequency)]
        except ValueError as exc:
            raise core.PortalRequestError(str(exc)) from exc

    models = [int(item["mode"]) for item in cutoffs]
    cutoff_values = [round(float(item["cutoff_frequency_hz"]), 6) for item in cutoffs]
    turning = _turning_list(
        operating_modes or effective_modes,
        np.asarray(channel["analysis_depth_m"], dtype=np.float64),
        np.asarray(channel["analysis_speed_mps"], dtype=np.float64),
        float(channel["axis_depth_m"]),
    )
    return {
        "speedChannelAxis": round(float(channel["axis_depth_m"]), 6),
        "speedProfile": {
            "size": int(depth.size),
            "depths": [round(float(item), 6) for item in depth],
            "speeds": [round(float(item), 6) for item in speed],
        },
        "waveguideCutoffFreq": round(waveguide_cutoff, 6),
        "effectiveCutoffFreq": round(float(effective_cutoff), 6),
        "channelList": [{"models": models, "cutoffFreq": cutoff_values}],
        "turningList": [turning],
    }

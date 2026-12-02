"""Bellhop/Kraken 波导频散与声道参数分析。

Bellhop 多频到达时间用于提取模态群速度；Kraken 模态水平波数或
相速度用于锚定相速曲线。声速剖面则通过改进 IEVMD 分离慢变趋势。
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks, savgol_filter

EPS = np.finfo(float).eps


class WaveguideInputError(ValueError):
    """波导分析输入错误。"""


@dataclass(frozen=True)
class IEVMDResult:
    depth_m: np.ndarray
    original_speed_mps: np.ndarray
    cleaned_speed_mps: np.ndarray
    trend_speed_mps: np.ndarray
    imfs: np.ndarray
    residual: np.ndarray
    center_frequencies_cycles_per_m: np.ndarray
    iterations: int
    converged: bool


def _finite_1d(values: Sequence[float], name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float).reshape(-1)
    if not result.size or not np.all(np.isfinite(result)):
        raise WaveguideInputError(f"{name} 必须是非空有限数值数组。")
    return result


def _prepare_profile(depth_m, speed_mps):
    depth = _finite_1d(depth_m, "depth_m")
    speed = _finite_1d(speed_mps, "speed_mps")
    if depth.size != speed.size or depth.size < 5:
        raise WaveguideInputError("声速剖面至少需要 5 个深度-声速点。")
    order = np.argsort(depth)
    depth, speed = depth[order], speed[order]
    unique, inverse = np.unique(depth, return_inverse=True)
    if unique.size != depth.size:
        speed = np.bincount(inverse, weights=speed) / np.bincount(inverse)
        depth = unique
    if depth[0] < 0 or np.any(np.diff(depth) <= 0):
        raise WaveguideInputError("深度必须从海面向下严格递增。")
    if np.any((speed < 1300) | (speed > 1800)):
        raise WaveguideInputError("声速必须位于 1300~1800 m/s。")
    return depth, speed


def _hampel_clean(values, radius=2, sigma=3.5):
    cleaned = values.copy()
    for i in range(values.size):
        window = values[max(0, i-radius):min(values.size, i+radius+1)]
        median = float(np.median(window))
        mad = float(np.median(np.abs(window-median)))
        if abs(values[i]-median) > sigma*1.4826*max(mad, 0.02):
            cleaned[i] = median
    return cleaned


def _estimate_mode_count(signal, maximum):
    window = min(signal.size//2*2-1, 31)
    residual = signal - savgol_filter(signal, window, 2, mode="interp")
    spectrum = np.abs(np.fft.rfft(residual*np.hanning(signal.size)))
    if spectrum.size <= 3 or np.max(spectrum[1:]) <= EPS:
        return 2
    peaks, _ = find_peaks(spectrum[1:], prominence=np.max(spectrum[1:])*0.08, distance=2)
    return int(np.clip(peaks.size+1, 2, maximum))


def _vmd(signal, mode_count, alpha, tolerance, max_iterations):
    """带镜像端点延拓的变分模态分解。"""
    n = signal.size
    half = n//2
    mirrored = np.concatenate((signal[:half][::-1], signal, signal[-half:][::-1]))
    frequency = np.fft.fftshift(np.fft.fftfreq(mirrored.size))
    target = np.fft.fftshift(np.fft.fft(mirrored))
    target[frequency < 0] = 0
    modes_hat = np.zeros((mode_count, mirrored.size), complex)
    omega = np.linspace(0, 0.45, mode_count)
    multiplier = np.zeros(mirrored.size, complex)
    converged = False
    for iteration in range(1, max_iterations+1):
        previous = modes_hat.copy()
        running_sum = modes_hat.sum(axis=0)
        for k in range(mode_count):
            running_sum -= modes_hat[k]
            modes_hat[k] = (target-running_sum-0.5*multiplier)/(1+alpha*(frequency-omega[k])**2)
            running_sum += modes_hat[k]
            if k:
                mask = frequency >= 0
                energy = np.abs(modes_hat[k, mask])**2
                omega[k] = np.sum(frequency[mask]*energy)/max(np.sum(energy), EPS)
        multiplier += 0.25*(modes_hat.sum(axis=0)-target)
        change = np.sum(np.abs(modes_hat-previous)**2)/max(np.sum(np.abs(previous)**2), EPS)
        if change < tolerance:
            converged = True
            break
    modes = np.empty((mode_count, n))
    for k in range(mode_count):
        positive = modes_hat[k]
        # IFFT 后取实部即对应解析信号的实模态。
        recovered = 2*np.real(np.fft.ifft(np.fft.ifftshift(positive)))
        modes[k] = recovered[half:half+n]
    return modes, omega, iteration, converged


def improved_ievmd(depth_m, speed_mps, *, max_modes=6, alpha=1800.0,
                   tolerance=1e-7, max_iterations=500, grid_size=None):
    """改进 IEVMD：稳健去异常、PCHIP 重采样、谱峰自选 K 和镜像 VMD。"""
    depth, speed = _prepare_profile(depth_m, speed_mps)
    if not 2 <= max_modes <= 12:
        raise WaveguideInputError("max_modes 必须位于 2~12。")
    cleaned = _hampel_clean(speed)
    size = grid_size or max(128, min(1024, 2**math.ceil(math.log2(depth.size*4))))
    size += size % 2
    uniform_depth = np.linspace(depth[0], depth[-1], size)
    uniform_speed = PchipInterpolator(depth, cleaned)(uniform_depth)
    mean_speed = float(np.mean(uniform_speed))
    centred = uniform_speed-mean_speed
    count = _estimate_mode_count(centred, max_modes)
    modes, omega, iterations, converged = _vmd(centred, count, alpha, tolerance, max_iterations)
    order = np.argsort(omega)
    modes, omega = modes[order], omega[order]
    # 非平稳剖面的慢变趋势通常不只占据严格 DC 模态。将中心频率
    # 低于 1.5/剖面深度跨度的 IMF 合成，且至少取前两个模态，可保留
    # U 形声道骨架，同时排除短周期测量扰动。
    cycles_per_m = omega/max(uniform_depth[1]-uniform_depth[0], EPS)
    slow_count = max(2, int(np.count_nonzero(cycles_per_m <= 1.5/max(np.ptp(depth), EPS))))
    slow_count = min(slow_count, modes.shape[0])
    trend = mean_speed+modes[:slow_count].sum(axis=0)
    window = min(31, size//4*2-1)
    if window >= 5:
        trend = savgol_filter(trend, window, 3, mode="interp")
    residual = uniform_speed-mean_speed-modes.sum(axis=0)
    back = lambda v: PchipInterpolator(uniform_depth, v)(depth)
    return IEVMDResult(depth, speed, cleaned, back(trend),
                       np.vstack([back(m) for m in modes]), back(residual),
                       cycles_per_m,
                       iterations, converged)


def _quadratic_minimum(depth, values):
    i = int(np.argmin(values))
    if i == 0 or i == values.size-1:
        return float(depth[i]), float(values[i])
    coefficients = np.polyfit(depth[i-1:i+2], values[i-1:i+2], 2)
    if coefficients[0] <= 0:
        return float(depth[i]), float(values[i])
    location = float(np.clip(-coefficients[1]/(2*coefficients[0]), depth[i-1], depth[i+1]))
    return location, float(np.polyval(coefficients, location))


def _crossings(depth, values, level):
    result = []
    for i in range(values.size-1):
        y0, y1 = values[i]-level, values[i+1]-level
        if y0 == 0:
            result.append(float(depth[i]))
        if y0*y1 < 0:
            result.append(float(depth[i]-y0*(depth[i+1]-depth[i])/(y1-y0)))
    return result


def _axis_resolution(depth, location):
    """估计声道轴附近的垂向分辨率，用于判断两个轴候选是否一致。"""
    index = int(np.searchsorted(depth, location))
    start = max(0, index-3)
    stop = min(depth.size, index+3)
    spacing = np.diff(depth[start:stop])
    spacing = spacing[spacing > 0]
    if not spacing.size:
        spacing = np.diff(depth)
    return float(np.median(spacing))


def analyse_sound_channel(depth_m, speed_mps, **ievmd_options):
    axis_method = str(ievmd_options.pop("axis_method", "cleaned_profile")).lower()
    if axis_method not in {
        "auto", "ievmd_trend", "cleaned_profile", "original_profile",
        "vmd_reconstructed_profile",
    }:
        raise WaveguideInputError(
            "axis_method 必须是 auto、ievmd_trend、cleaned_profile "
            "、original_profile 或 vmd_reconstructed_profile。"
        )
    tolerance_override = ievmd_options.pop("axis_consistency_tolerance_m", None)
    decomposition = improved_ievmd(depth_m, speed_mps, **ievmd_options)
    depth, trend = decomposition.depth_m, decomposition.trend_speed_mps
    original = decomposition.original_speed_mps
    cleaned = decomposition.cleaned_speed_mps
    trend_axis_depth, trend_axis_speed = _quadratic_minimum(depth, trend)
    original_axis_depth, original_axis_speed = _quadratic_minimum(depth, original)
    cleaned_axis_depth, cleaned_axis_speed = _quadratic_minimum(depth, cleaned)
    local_resolution = _axis_resolution(depth, cleaned_axis_depth)
    # 超过约一个局部采样间隔的偏移已经足以改变声道轴所在水层。
    # 深水稀疏剖面再用总深度的 2.5% 作为下限，避免对小数值抖动过敏。
    automatic_tolerance = max(1.25*local_resolution, 0.025*float(np.ptp(depth)))
    consistency_tolerance = (
        automatic_tolerance if tolerance_override is None else float(tolerance_override)
    )
    if consistency_tolerance <= 0:
        raise WaveguideInputError("axis_consistency_tolerance_m 必须大于 0。")
    trend_cleaned_difference = abs(trend_axis_depth-cleaned_axis_depth)
    if axis_method in {"original_profile", "vmd_reconstructed_profile"}:
        selected_method = (
            "vmd_reconstructed_profile_minimum"
            if axis_method == "vmd_reconstructed_profile"
            else "original_profile_minimum"
        )
        axis_depth = original_axis_depth
        axis_speed = original_axis_speed
        analysis_speed = original
        candidate_difference = abs(original_axis_depth-cleaned_axis_depth)
    elif axis_method == "cleaned_profile":
        selected_method = "cleaned_profile_minimum"
        axis_depth = cleaned_axis_depth
        axis_speed = cleaned_axis_speed
        analysis_speed = cleaned
        candidate_difference = trend_cleaned_difference
    elif axis_method == "ievmd_trend":
        selected_method = "ievmd_slow_trend_minimum"
        axis_depth = trend_axis_depth
        axis_speed = float(PchipInterpolator(depth, cleaned)(axis_depth))
        analysis_speed = cleaned
        candidate_difference = trend_cleaned_difference
    elif trend_cleaned_difference > consistency_tolerance:
        # 稀疏或强梯度剖面可能使慢趋势发生明显相位偏移。Hampel 去异常后的
        # 宽低速核心在这种情况下更稳定，避免输出看似精确但物理位置错误的轴。
        selected_method = "cleaned_profile_fallback"
        axis_depth = cleaned_axis_depth
        axis_speed = cleaned_axis_speed
        analysis_speed = cleaned
        candidate_difference = trend_cleaned_difference
    else:
        selected_method = "ievmd_slow_trend_minimum"
        axis_depth = trend_axis_depth
        axis_speed = float(PchipInterpolator(depth, cleaned)(axis_depth))
        analysis_speed = cleaned
        candidate_difference = trend_cleaned_difference
    axis_consistent = candidate_difference <= consistency_tolerance

    # 声道强度和边界必须与选定声道轴的剖面保持一致，
    # 否则前端显示的剖面极小值与轴位置会互相矛盾。
    maxima, _ = find_peaks(
        analysis_speed,
        prominence=max(0.05, np.ptp(analysis_speed)*0.01),
    )
    valid = maxima[analysis_speed[maxima] > axis_speed]
    if valid.size:
        reference_index = int(valid[np.argmax(analysis_speed[valid])])
        reference_kind = "profile_local_maximum"
    else:
        # 没有内部局部极大值时，剖面可能是边界声道：
        # - 深度方向单调增速，最小值在海面，是表面声道；
        # - 深度方向单调减速，最小值在海底，是近底声道。
        # 固定使用海面会让表面声道的参考速度等于全局最小值，进而错误地
        # 得到零 WKB 积分。改为选择两个边界中声速较高的一端。
        reference_index = (
            0 if analysis_speed[0] >= analysis_speed[-1]
            else analysis_speed.size - 1
        )
        reference_kind = "sea_surface" if reference_index == 0 else "profile_bottom"
    reference_speed = float(analysis_speed[reference_index])
    crossings = sorted(_crossings(depth, analysis_speed, reference_speed))
    upper = max((x for x in crossings if x <= axis_depth), default=float(depth[0]))
    lower = min((x for x in crossings if x >= axis_depth), default=float(depth[-1]))
    return {
        "axis_depth_m": axis_depth, "axis_speed_mps": axis_speed,
        "axis_method": selected_method,
        "axis_confidence": "high" if axis_consistent else "corrected",
        "axis_uncertainty_m": 0.5*local_resolution,
        "channel_strength_mps": max(0.0, reference_speed-axis_speed),
        "strength_reference": reference_kind,
        "reference_depth_m": float(depth[reference_index]),
        "reference_speed_mps": reference_speed,
        "upper_boundary_depth_m": upper, "lower_boundary_depth_m": lower,
        "effective_thickness_m": max(0.0, lower-upper),
        "raw_min_depth_m": original_axis_depth,
        "raw_min_speed_mps": original_axis_speed,
        "cleaned_min_depth_m": cleaned_axis_depth,
        "cleaned_min_speed_mps": cleaned_axis_speed,
        "ievmd_trend_axis_depth_m": trend_axis_depth,
        "ievmd_trend_axis_speed_mps": trend_axis_speed,
        "axis_candidate_difference_m": candidate_difference,
        "axis_consistency_tolerance_m": consistency_tolerance,
        "axis_candidates_consistent": axis_consistent,
        "axis_raw_min_depth_difference_m": float(axis_depth-original_axis_depth),
        "analysis_depth_m": depth.tolist(),
        "analysis_speed_mps": analysis_speed.tolist(),
        "trend_depth_m": depth.tolist(), "trend_speed_mps": trend.tolist(),
        "ievmd": {"mode_count": int(decomposition.imfs.shape[0]),
            "center_frequencies_cycles_per_m": decomposition.center_frequencies_cycles_per_m.tolist(),
            "iterations": decomposition.iterations, "converged": decomposition.converged,
            "imfs_mps": decomposition.imfs.tolist(), "residual_mps": decomposition.residual.tolist()},
    }


def calculate_cutoff_frequencies(depth_m, speed_mps, *, reference_speed_mps,
                                 max_mode=8, phase_offset=0.5):
    """WKB 量子化：fc=(m-phase_offset)/(2∫ sqrt(1/c(z)^2-1/cref^2) dz)。"""
    depth, speed = _prepare_profile(depth_m, speed_mps)
    if reference_speed_mps <= np.min(speed):
        return []
    fine_depth = np.linspace(depth[0], depth[-1], max(512, depth.size*8))
    fine_speed = PchipInterpolator(depth, speed)(fine_depth)
    vertical_slowness = np.sqrt(np.maximum(0, 1/fine_speed**2-1/reference_speed_mps**2))
    integral = float(np.trapezoid(vertical_slowness, fine_depth))
    if integral <= EPS:
        return []
    return [{"mode": m, "cutoff_frequency_hz": float((m-phase_offset)/(2*integral))}
            for m in range(1, max_mode+1)]


def _number(record: Mapping[str, Any], names: Iterable[str], required=True):
    for name in names:
        if name in record and record[name] is not None:
            value = float(record[name])
            if math.isfinite(value):
                return value
    if required:
        raise WaveguideInputError(f"记录缺少有效字段：{', '.join(names)}")
    return None


def _group_arrivals(arrivals, range_m, gap_mps, max_mode=None):
    labelled, unlabelled = {}, {}
    for record in arrivals:
        f = _number(record, ("frequency_hz", "freq_hz", "frequency"))
        t = _number(record, ("travel_time_s", "arrival_time_s", "time_s", "delay_s"))
        if f <= 0 or t <= 0:
            raise WaveguideInputError("到达频率和时间必须大于 0。")
        velocity = range_m/t
        db = _number(record, ("amplitude_db", "level_db"), False)
        amplitude = _number(record, ("amplitude", "amplitude_linear"), False)
        weight = amplitude**2 if amplitude is not None else 10**((db or 0)/10)
        if record.get("mode") is None:
            unlabelled.setdefault(f, []).append((velocity, weight))
        else:
            labelled.setdefault((f, int(record["mode"])), []).append((velocity, weight))
    observations = {}
    for (f, mode), values in labelled.items():
        v, w = np.asarray(values).T
        observations.setdefault(mode, []).append((f, float(np.average(v, weights=w))))
    for f, values in unlabelled.items():
        clusters = []
        for item in sorted(values, reverse=True):
            if not clusters:
                clusters.append([item])
                continue
            v, w = np.asarray(clusters[-1]).T
            if abs(item[0]-np.average(v, weights=w)) > gap_mps:
                clusters.append([item])
            else:
                clusters[-1].append(item)
        if max_mode is not None:
            clusters = clusters[:max_mode]
        for mode, cluster in enumerate(clusters, 1):
            v, w = np.asarray(cluster).T
            observations.setdefault(mode, []).append((f, float(np.average(v, weights=w))))
    result = {}
    for mode, pairs in observations.items():
        by_frequency = {}
        for f, v in pairs:
            by_frequency.setdefault(f, []).append(v)
        frequencies = np.asarray(sorted(by_frequency))
        result[mode] = frequencies, np.asarray([np.median(by_frequency[f]) for f in frequencies])
    return result


def _kraken_anchors(records):
    grouped = {}
    for record in records:
        f = _number(record, ("frequency_hz", "freq_hz", "frequency"))
        mode = int(_number(record, ("mode",)))
        speed = _number(record, ("phase_velocity_mps", "phase_speed_mps"), False)
        if speed is None:
            wavenumber = _number(record, ("horizontal_wavenumber_rad_m", "wavenumber_rad_m", "kr_m"))
            if wavenumber <= 0:
                raise WaveguideInputError("Kraken 水平波数必须大于 0。")
            speed = 2*math.pi*f/wavenumber
        grouped.setdefault(mode, []).append((f, speed))
    return {mode: (np.asarray([x[0] for x in sorted(pairs)]),
                   np.asarray([x[1] for x in sorted(pairs)]))
            for mode, pairs in grouped.items()}


def _phase_from_group(frequency, group_speed, anchor_frequency, anchor_speed):
    augmented = np.unique(np.append(frequency, anchor_frequency))
    group = np.interp(augmented, frequency, group_speed)
    integral = cumulative_trapezoid(2*math.pi/group, augmented, initial=0)
    anchor_index = int(np.argmin(np.abs(augmented-anchor_frequency)))
    wavenumber = 2*math.pi*anchor_frequency/anchor_speed + integral-integral[anchor_index]
    return np.interp(frequency, augmented, 2*math.pi*augmented/wavenumber)


def ray_paths_to_arrivals(rays, depth_m, speed_mps):
    """对 Bellhop 射线折线积分 dt=ds/c(z)，生成到达时间记录。

    每条射线接受 ``range_m``/``depth_m`` 数组，或 ``points`` 记录数组。
    这个适配器用于当 Bellhop 结果只有射线几何、没有直接输出 delay 时。
    """
    profile_depth, profile_speed = _prepare_profile(depth_m, speed_mps)
    arrivals = []
    for ray in rays:
        if ray.get("points") is not None:
            points = ray["points"]
            ranges = np.asarray([_number(p, ("range_m", "x_m", "range")) for p in points])
            depths = np.asarray([_number(p, ("depth_m", "depth", "z_m")) for p in points])
        else:
            ranges = _finite_1d(ray.get("range_m", ray.get("x_m", [])), "ray.range_m")
            depths = _finite_1d(ray.get("depth_m", ray.get("z_m", [])), "ray.depth_m")
        if ranges.size != depths.size or ranges.size < 2:
            raise WaveguideInputError("每条 Bellhop 射线至少需要 2 个距离-深度点。")
        if np.any(depths < profile_depth[0]) or np.any(depths > profile_depth[-1]):
            raise WaveguideInputError("Bellhop 射线深度超出声速剖面范围。")
        segment_length = np.hypot(np.diff(ranges), np.diff(depths))
        midpoint_depth = 0.5*(depths[:-1]+depths[1:])
        segment_speed = PchipInterpolator(profile_depth, profile_speed)(midpoint_depth)
        travel_time = float(np.sum(segment_length/segment_speed))
        record = {
            "frequency_hz": _number(ray, ("frequency_hz", "freq_hz", "frequency")),
            "travel_time_s": travel_time,
        }
        for name in ("mode", "amplitude", "amplitude_db"):
            if ray.get(name) is not None:
                record[name] = ray[name]
        arrivals.append(record)
    return arrivals


def extract_dispersion_curves(arrivals, kraken_modes, *, range_m,
                              fallback_phase_speed_mps=None, arrival_cluster_gap_mps=3.0,
                              max_mode=None):
    if range_m <= 0:
        raise WaveguideInputError("range_m 必须大于 0。")
    grouped = _group_arrivals(arrivals, range_m, arrival_cluster_gap_mps, max_mode)
    anchors = _kraken_anchors(kraken_modes)
    curves = []
    for mode in sorted(grouped):
        frequency, group_speed = grouped[mode]
        if frequency.size < 2:
            continue
        if mode in anchors:
            af, av = anchors[mode]
            i = int(np.argmin(np.abs(af-np.mean(frequency))))
            anchor_f, anchor_v, source = float(af[i]), float(av[i]), "kraken_anchor"
        elif fallback_phase_speed_mps is not None:
            anchor_f, anchor_v, source = float(frequency[-1]), float(fallback_phase_speed_mps), "sound_channel_fallback_anchor"
        else:
            continue
        phase_speed = _phase_from_group(frequency, group_speed, anchor_f, anchor_v)
        curves.append({"mode": mode, "frequency_hz": frequency.tolist(),
                       "group_velocity_mps": group_speed.tolist(),
                       "phase_velocity_mps": phase_speed.tolist(),
                       "phase_anchor_source": source, "anchor_frequency_hz": anchor_f,
                       "anchor_phase_velocity_mps": anchor_v})
    return curves


def _dispersion_diagnostics(curves, has_kraken):
    spans = [float(np.ptp(curve["group_velocity_mps"])) for curve in curves]
    varying_count = sum(span > 0.05 for span in spans)
    if has_kraken:
        quality = "kraken_phase_anchored"
        phase_reliability = "anchored"
    elif curves and varying_count == 0:
        quality = "bellhop_frequency_invariant_ray_proxy"
        phase_reliability = "assumption_based_low"
    else:
        quality = "bellhop_ray_cluster_proxy"
        phase_reliability = "assumption_based_low"
    return {
        "dispersion_quality": quality,
        "group_velocity_interpretation": "ray_cluster_effective_velocity",
        "phase_velocity_reliability": phase_reliability,
        "frequency_dependent_curve_count": varying_count,
        "group_velocity_span_mps_by_mode": spans,
    }


def analyse_waveguide(payload: Mapping[str, Any]):
    profile = payload.get("sound_speed_profile")
    if not isinstance(profile, Sequence) or isinstance(profile, (str, bytes)):
        raise WaveguideInputError("sound_speed_profile 必须是深度-声速记录数组。")
    depth = [_number(x, ("depth_m", "depth")) for x in profile]
    speed = [_number(x, ("speed_mps", "sound_speed_mps", "speed")) for x in profile]
    max_mode = int(payload.get("max_mode", 8))
    channel = analyse_sound_channel(depth, speed, **dict(payload.get("ievmd", {})))
    cutoffs = calculate_cutoff_frequencies(channel["analysis_depth_m"], channel["analysis_speed_mps"],
        reference_speed_mps=channel["reference_speed_mps"], max_mode=max_mode,
        phase_offset=float(payload.get("cutoff_phase_offset", 0.5)))
    arrivals, kraken = payload.get("bellhop_arrivals", []), payload.get("kraken_modes", [])
    if not arrivals and payload.get("bellhop_rays"):
        arrivals = ray_paths_to_arrivals(payload["bellhop_rays"], depth, speed)
    curves = extract_dispersion_curves(arrivals, kraken, range_m=float(payload.get("range_m", 0)),
        fallback_phase_speed_mps=channel["axis_speed_mps"],
        arrival_cluster_gap_mps=float(payload.get("arrival_cluster_gap_mps", 3)),
        max_mode=max_mode) if arrivals else []
    dispersion_diagnostics = _dispersion_diagnostics(curves, bool(kraken))
    return {"model": "bellhop-waveguide-dispersion-v1", "sound_channel": channel,
            "cutoff_frequencies": cutoffs, "dispersion_curves": curves,
            "diagnostics": {"bellhop_arrival_count": len(arrivals),
                "dispersion_curve_count": len(curves),
                "kraken_mode_sample_count": len(kraken),
                "phase_velocity_note": "Kraken 锚定 + Bellhop 群时延积分" if kraken else
                    "未提供 Kraken 锚点，使用声道轴速作近似锚点",
                **dispersion_diagnostics}}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Bellhop/Kraken 波导频散分析")
    parser.add_argument("input", type=Path, help="输入 JSON 文件")
    parser.add_argument("--output", type=Path, help="输出 JSON 文件")
    args = parser.parse_args(argv)
    text = json.dumps(analyse_waveguide(json.loads(args.input.read_text(encoding="utf-8"))),
                      ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text+"\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

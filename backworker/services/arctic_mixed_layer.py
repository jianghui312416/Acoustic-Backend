"""Density-threshold mixed-layer extraction for ``AnalyseArcticMixedLayer``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


DEPTH_RESOLUTION_M = 1.0


def potential_density_eos80(
    temperature_c: Sequence[float], salinity_psu: Sequence[float]
) -> np.ndarray:
    """Return UNESCO EOS-80 density at atmospheric pressure in kg/m³."""
    t = np.asarray(temperature_c, dtype=np.float64)
    s = np.maximum(np.asarray(salinity_psu, dtype=np.float64), 0.0)
    rho_w = (
        999.842594 + 6.793952e-2 * t - 9.095290e-3 * t**2
        + 1.001685e-4 * t**3 - 1.120083e-6 * t**4 + 6.536332e-9 * t**5
    )
    a = (
        0.824493 - 4.0899e-3 * t + 7.6438e-5 * t**2
        - 8.2467e-7 * t**3 + 5.3875e-9 * t**4
    )
    b = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * t**2
    return rho_w + a * s + b * s**1.5 + 4.8314e-4 * s**2


def sound_speed_mackenzie(
    temperature_c: Sequence[float],
    salinity_psu: Sequence[float],
    depth_m: Sequence[float],
) -> np.ndarray:
    """Return Mackenzie sound speed in m/s."""
    t = np.asarray(temperature_c, dtype=np.float64)
    s = np.asarray(salinity_psu, dtype=np.float64)
    d = np.asarray(depth_m, dtype=np.float64)
    return (
        1448.96 + 4.591 * t - 5.304e-2 * t**2 + 2.374e-4 * t**3
        + 1.340 * (s - 35.0) + 1.630e-2 * d + 1.675e-7 * d**2
        - 1.025e-2 * t * (s - 35.0) - 7.139e-13 * t * d**3
    )


def analyse_profile(
    source_depths: Sequence[float],
    source_temperature: Sequence[float],
    source_salinity: Sequence[float],
    analysis_depth: float,
    density_threshold: float,
) -> dict[str, Any]:
    """Extract one point using the density-threshold mixed-layer method."""
    depth = np.asarray(source_depths, dtype=np.float64).ravel()
    temperature = np.asarray(source_temperature, dtype=np.float64).ravel()
    salinity = np.asarray(source_salinity, dtype=np.float64).ravel()
    if not (depth.size == temperature.size == salinity.size):
        raise ValueError("深度、温度和盐度数组长度必须相同。")

    valid = (
        np.isfinite(depth) & np.isfinite(temperature) & np.isfinite(salinity)
        & (depth >= 0.0) & (temperature >= -3.0) & (temperature <= 45.0)
        & (salinity >= 0.0) & (salinity <= 50.0)
    )
    depth, temperature, salinity = depth[valid], temperature[valid], salinity[valid]
    if depth.size < 2:
        raise ValueError("分析深度内至少需要 2 个有效温盐采样点。")

    order = np.argsort(depth)
    depth, temperature, salinity = depth[order], temperature[order], salinity[order]
    depth, unique_index = np.unique(depth, return_index=True)
    temperature, salinity = temperature[unique_index], salinity[unique_index]
    upper = min(float(analysis_depth), float(depth[-1]))
    if upper <= float(depth[0]):
        raise ValueError("分析深度内至少需要 2 个有效温盐采样点。")

    # 接口绘图协议使用固定 1 m 深度分辨率。整数分析深度包含上下边界，
    # 因此 analysisDepth=200 时 Depths 为 0, 1, ..., 200（共 201 点）。
    out_depth = np.arange(
        0.0, upper + DEPTH_RESOLUTION_M * 0.5,
        DEPTH_RESOLUTION_M, dtype=np.float64,
    )
    out_depth = out_depth[out_depth <= upper]
    if not out_depth.size or not np.isclose(out_depth[-1], upper):
        out_depth = np.append(out_depth, upper)
    out_temperature = np.interp(out_depth, depth, temperature)
    out_salinity = np.interp(out_depth, depth, salinity)

    density = potential_density_eos80(out_temperature, out_salinity)
    density_difference = density - density[0]
    sound_speed = sound_speed_mackenzie(out_temperature, out_salinity, out_depth)

    reached = np.flatnonzero(density_difference >= density_threshold)
    if reached.size:
        right = int(reached[0])
        if right == 0:
            mixed_layer_depth = float(out_depth[0])
        else:
            left = right - 1
            delta = density_difference[right] - density_difference[left]
            fraction = 0.0 if delta == 0.0 else (
                density_threshold - density_difference[left]
            ) / delta
            mixed_layer_depth = float(
                out_depth[left] + fraction * (out_depth[right] - out_depth[left])
            )
    else:
        mixed_layer_depth = float(out_depth[-1])

    # 将阈值插值点加入混合层平均值，避免 MLD 位于两个整数深度间时系统性
    # 少算最底部的部分层厚。
    layer_depth = out_depth[out_depth <= mixed_layer_depth]
    if not layer_depth.size or not np.isclose(layer_depth[-1], mixed_layer_depth):
        layer_depth = np.append(layer_depth, mixed_layer_depth)
    layer_temperature = np.interp(layer_depth, out_depth, out_temperature)
    layer_salinity = np.interp(layer_depth, out_depth, out_salinity)
    layer_density = np.interp(layer_depth, out_depth, density)
    layer_sound_speed = np.interp(layer_depth, out_depth, sound_speed)

    def layer_mean(values: np.ndarray) -> float:
        if layer_depth.size == 1 or mixed_layer_depth <= 0.0:
            return float(values[0])
        return float(np.trapezoid(values, layer_depth) / mixed_layer_depth)

    return {
        "mldM": round(mixed_layer_depth, 6),
        "meanSoundSpeedMS": round(layer_mean(layer_sound_speed), 6),
        "depthM": np.round(out_depth, 6).tolist(),
        "soundSpeedMS": np.round(sound_speed, 6).tolist(),
        "_meanTemperatureC": layer_mean(layer_temperature),
        "_meanSalinityPSU": layer_mean(layer_salinity),
        "_meanPotentialDensityKgm3": layer_mean(layer_density),
    }


def point_response(result: dict[str, Any]) -> dict[str, Any]:
    """Remove regional intermediate values from a single-point response."""
    return {name: value for name, value in result.items() if not name.startswith("_")}

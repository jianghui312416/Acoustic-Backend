"""Sound-speed layer detection for the ``AnalyseSoundLayer`` endpoint."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


INTERPOLATION_STEP_M = 1.0
DEFAULT_GRADIENT_THRESHOLD_MPSPM = 0.04


def _depth_grid(min_depth: float, max_depth: float) -> np.ndarray:
    """Return a 1 m grid that always contains the requested upper boundary."""
    grid = np.arange(min_depth, max_depth + INTERPOLATION_STEP_M * 0.5,
                     INTERPOLATION_STEP_M, dtype=np.float64)
    grid = grid[grid <= max_depth]
    if not grid.size or not np.isclose(grid[-1], max_depth):
        grid = np.append(grid, max_depth)
    return grid


def _layer_ranges(
    depths: np.ndarray,
    absolute_gradient: np.ndarray,
    threshold: float,
) -> list[tuple[int, int]]:
    """Find inclusive runs whose absolute sound-speed gradient reaches threshold."""
    selected = np.isfinite(absolute_gradient) & (absolute_gradient >= threshold)
    indices = np.flatnonzero(selected)
    if not indices.size:
        return []

    split_at = np.flatnonzero(np.diff(indices) > 1) + 1
    groups = np.split(indices, split_at)
    return [(int(group[0]), int(group[-1])) for group in groups if group.size]


def analyse_profile(
    source_depths: Sequence[float],
    source_sound_speed: Sequence[float],
    min_depth: float = 0.0,
    max_depth: float | None = None,
    threshold: float = DEFAULT_GRADIENT_THRESHOLD_MPSPM,
) -> dict[str, Any]:
    """Interpolate an SSP and return its high-gradient sound-speed layers."""
    depth = np.asarray(source_depths, dtype=np.float64).ravel()
    speed = np.asarray(source_sound_speed, dtype=np.float64).ravel()
    valid = np.isfinite(depth) & np.isfinite(speed)
    depth = depth[valid]
    speed = speed[valid]
    if depth.size < 2:
        raise ValueError("声速剖面的有效采样点少于 2 个。")

    order = np.argsort(depth)
    depth = depth[order]
    speed = speed[order]
    depth, unique_index = np.unique(depth, return_index=True)
    speed = speed[unique_index]
    if depth.size < 2:
        raise ValueError("声速剖面的有效深度层少于 2 层。")

    lower = max(float(min_depth), float(depth[0]))
    requested_upper = float(depth[-1]) if max_depth is None else float(max_depth)
    upper = min(requested_upper, float(depth[-1]))
    if upper <= lower:
        raise ValueError("请求深度范围内没有足够的声速剖面数据。")

    depths = _depth_grid(lower, upper)
    interpolated = np.interp(depths, depth, speed)

    # DealSoundSpeed is the finite, ordered profile actually used by the
    # detector.  It is kept separate from the interpolation output so the API
    # can add denoising later without changing its response contract.
    dealt = interpolated.copy()
    absolute_gradient = np.abs(np.gradient(dealt, depths))

    sound_layers: list[dict[str, float | int]] = []
    for layer_number, (start, end) in enumerate(
        _layer_ranges(depths, absolute_gradient, threshold), start=1
    ):
        local = absolute_gradient[start:end + 1]
        max_gradient_index = start + int(np.argmax(local))

        # A gradient sample represents the cell around that depth.  Mid-cell
        # bounds avoid reporting a zero-thickness layer for a one-point peak.
        top_depth = (
            float(depths[0])
            if start == 0
            else float((depths[start - 1] + depths[start]) * 0.5)
        )
        bottom_depth = (
            float(depths[-1])
            if end == len(depths) - 1
            else float((depths[end] + depths[end + 1]) * 0.5)
        )
        top_sound_speed = float(np.interp(top_depth, depths, dealt))
        bottom_sound_speed = float(np.interp(bottom_depth, depths, dealt))
        delta_depth = bottom_depth - top_depth
        delta_sound_speed = abs(bottom_sound_speed - top_sound_speed)
        sound_layers.append({
            "layerIndex": layer_number,
            "topDepthM": round(top_depth, 3),
            "topSoundSpeedMS": round(top_sound_speed, 4),
            "bottomDepthM": round(bottom_depth, 3),
            "bottomSoundSpeedMS": round(bottom_sound_speed, 4),
            "deltaDepthM": round(delta_depth, 3),
            "deltaSoundSpeedMS": round(delta_sound_speed, 4),
            "strengthSoundSpeedMpspm": round(
                delta_sound_speed / delta_depth if delta_depth > 0.0 else 0.0, 6
            ),
            "maxGradientSoundSpeedMpspm": round(
                float(absolute_gradient[max_gradient_index]), 6
            ),
            "maxGradientDepthSoundSpeedM": round(
                float(depths[max_gradient_index]), 3
            ),
        })

    return {
        "depthM": np.round(depths, 3).tolist(),
        "soundSpeedMS": np.round(dealt, 4).tolist(),
        "layers": sound_layers,
    }

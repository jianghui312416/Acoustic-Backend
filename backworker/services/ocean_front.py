"""SWTA ocean-front extraction and response formatting.

The detector follows the delivered sliding-window-threshold algorithm: physical-
scale filtering, the improved Sobel operator, a 1.5 degree local threshold,
morphological cleanup, four-direction non-maximum selection, and Zhang-Suen
thinning.  It is field-agnostic so the same workflow can be used for surface
temperature, salinity, and potential-density anomaly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_opening,
    label,
    median_filter,
    uniform_filter,
)


@dataclass(frozen=True)
class SWTAConfig:
    median_filter_deg: float = 0.15
    mean_filter_deg: float = 0.25
    threshold_window_deg: float = 1.5
    morph_kernel_deg: float = 0.15
    morph_gap_deg: float = 0.10
    min_zone_size_deg: float = 0.50
    min_front_length_deg: float = 0.50
    earth_radius_km: float = 6371.0088


def _odd_pixels(degrees: float, resolution: float) -> int:
    pixels = int(round(degrees / resolution))
    return max(1, pixels if pixels % 2 else pixels + 1)


def _shift2(values: np.ndarray, row_offset: int, col_offset: int) -> np.ndarray:
    """平移二维场，边缘使用最近像元延拓，避免矩形外缘产生零值伪影。"""
    height, width = values.shape
    rows = np.clip(np.arange(height) + int(row_offset), 0, height - 1)
    cols = np.clip(np.arange(width) + int(col_offset), 0, width - 1)
    return np.asarray(values, dtype=np.float64)[np.ix_(rows, cols)]


def _remove_small_objects(binary: np.ndarray, minimum_size: int) -> np.ndarray:
    components, count = label(binary, structure=np.ones((3, 3), dtype=np.int8))
    if count == 0:
        return np.zeros_like(binary, dtype=bool)
    sizes = np.bincount(components.ravel())
    keep = sizes >= int(minimum_size)
    keep[0] = False
    return keep[components]


def _fill_small_holes(
    binary: np.ndarray,
    resolution_deg: float,
    maximum_span_deg: float,
    allowed_mask: np.ndarray,
) -> np.ndarray:
    result = np.asarray(binary, dtype=bool).copy()
    background, count = label(~result, structure=np.ones((3, 3), dtype=np.int8))
    if count == 0:
        return result
    exterior = set(np.unique(np.concatenate((
        background[0], background[-1], background[:, 0], background[:, -1]
    ))).tolist())
    for component_id in range(1, count + 1):
        if component_id in exterior:
            continue
        rows, cols = np.where(background == component_id)
        span = max(np.ptp(rows) + 1, np.ptp(cols) + 1) * resolution_deg
        if span < maximum_span_deg:
            result |= (background == component_id) & allowed_mask
    return result


def _zhang_suen_thin(binary: np.ndarray) -> np.ndarray:
    image = np.asarray(binary, dtype=np.uint8).copy()
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            padded = np.pad(image, 1, mode="constant")
            p2, p3 = padded[:-2, 1:-1], padded[:-2, 2:]
            p4, p5 = padded[1:-1, 2:], padded[2:, 2:]
            p6, p7 = padded[2:, 1:-1], padded[2:, :-2]
            p8, p9 = padded[1:-1, :-2], padded[:-2, :-2]
            neighbours = [p2, p3, p4, p5, p6, p7, p8, p9]
            neighbour_count = sum(neighbours)
            transitions = np.zeros_like(image, dtype=np.int8)
            sequence = neighbours + [p2]
            for index in range(8):
                transitions += (
                    (sequence[index] == 0) & (sequence[index + 1] == 1)
                ).astype(np.int8)
            remove = (
                (image == 1)
                & (transitions == 1)
                & (neighbour_count >= 2)
                & (neighbour_count <= 6)
            )
            if step == 0:
                remove &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                remove &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if np.any(remove):
                image[remove] = 0
                changed = True
    return image.astype(bool)


def _prune_spurs(binary: np.ndarray, maximum_length: int) -> np.ndarray:
    image = np.asarray(binary, dtype=bool).copy()
    height, width = image.shape
    offsets = [
        (dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
        if dr != 0 or dc != 0
    ]

    def neighbours(pixel: tuple[int, int]) -> list[tuple[int, int]]:
        row, col = pixel
        return [
            (row + dr, col + dc) for dr, dc in offsets
            if 0 <= row + dr < height and 0 <= col + dc < width
            and image[row + dr, col + dc]
        ]

    for _ in range(2):
        endpoints = [tuple(pixel) for pixel in np.argwhere(image)
                     if len(neighbours(tuple(pixel))) == 1]
        remove = np.zeros_like(image)
        for endpoint in endpoints:
            previous = None
            current = endpoint
            path: list[tuple[int, int]] = []
            is_spur = False
            while True:
                following = [point for point in neighbours(current) if point != previous]
                if len(following) >= 2:
                    is_spur = True
                    break
                path.append(current)
                if len(path) > maximum_length or not following:
                    break
                previous, current = current, following[0]
                if len(neighbours(current)) == 1:
                    break
            if is_spur and len(path) <= maximum_length:
                for row, col in path:
                    remove[row, col] = True
        if not np.any(remove):
            break
        image &= ~remove
    return image


def detect_fronts(
    field: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
    config: SWTAConfig | None = None,
) -> dict[str, np.ndarray | float | int]:
    """Extract a one-pixel SWTA front skeleton from a 2-D surface field."""
    cfg = config or SWTAConfig()
    values = np.asarray(field, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64).ravel()
    lat = np.asarray(latitude, dtype=np.float64).ravel()
    if values.ndim != 2 or values.shape != (lat.size, lon.size):
        raise ValueError("表层场形状必须为 latitude×longitude 的二维数组。")
    if lon.size < 3 or lat.size < 3 or not np.all(np.diff(lon) > 0) or not np.all(np.diff(lat) > 0):
        raise ValueError("经纬度轴必须严格递增且各至少包含 3 个点。")
    if lon[-1] - lon[0] < cfg.min_zone_size_deg or lat[-1] - lat[0] < cfg.min_zone_size_deg:
        raise ValueError("查询区域经纬度跨度均须不小于 0.5°。")

    lon_res = float(np.median(np.diff(lon)))
    lat_res = float(np.median(np.diff(lat)))
    resolution = math.sqrt(lon_res * lat_res)
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("环境数据网格分辨率无效。")
    valid = np.isfinite(values)
    if np.count_nonzero(valid) < 9:
        raise ValueError("查询区域的有效海洋场数据不足。")
    work = values.copy()
    work[~valid] = float(np.nanmedian(work))

    median_pixels = max(3, _odd_pixels(cfg.median_filter_deg, resolution))
    mean_pixels = max(3, _odd_pixels(cfg.mean_filter_deg, resolution))
    filtered = median_filter(work, size=median_pixels, mode="nearest")
    filtered = uniform_filter(filtered, size=mean_pixels, mode="nearest")

    sobel_half = max(1, int(round(0.25 / resolution)))
    a = _shift2(filtered, -sobel_half, -sobel_half)
    b = _shift2(filtered, -sobel_half, 0)
    c = _shift2(filtered, -sobel_half, sobel_half)
    d = _shift2(filtered, 0, -sobel_half)
    f = _shift2(filtered, 0, sobel_half)
    g = _shift2(filtered, sobel_half, -sobel_half)
    h = _shift2(filtered, sobel_half, 0)
    i = _shift2(filtered, sobel_half, sobel_half)
    km_per_degree = cfg.earth_radius_km * math.pi / 180.0
    dx_km = lon_res * km_per_degree * max(math.cos(math.radians(float(np.mean(lat)))), 0.05)
    dy_km = lat_res * km_per_degree
    gradient_x = 100.0 * ((c - a) + 2.0 * (f - d) + (i - g)) / (
        8.0 * sobel_half * dx_km
    )
    gradient_y = 100.0 * ((g - a) + 2.0 * (h - b) + (i - c)) / (
        8.0 * sobel_half * dy_km
    )
    gradient_per_100km = np.nan_to_num(np.hypot(gradient_x, gradient_y), nan=0.0)

    threshold_pixels = _odd_pixels(cfg.threshold_window_deg, resolution)
    local_mean = uniform_filter(gradient_per_100km, size=threshold_pixels, mode="nearest")
    local_variance = uniform_filter(
        (gradient_per_100km - local_mean) ** 2,
        size=threshold_pixels,
        mode="nearest",
    )
    local_std = np.sqrt(np.maximum(local_variance, 0.0))
    candidate_zone = gradient_per_100km > (
        local_mean + local_std / np.exp(np.clip(local_mean, None, 700.0))
    )

    kernel_pixels = max(3, _odd_pixels(cfg.morph_kernel_deg, resolution))
    kernel = np.ones((kernel_pixels, kernel_pixels), dtype=bool)
    zone = binary_closing(candidate_zone, structure=kernel)
    gap_pixels = max(3, int(round(cfg.morph_gap_deg / resolution)))
    zone = binary_opening(zone, structure=np.ones((gap_pixels, gap_pixels), dtype=bool))
    minimum_zone_pixels = max(3, int(round(cfg.min_zone_size_deg / resolution)))
    zone = _remove_small_objects(zone, minimum_zone_pixels ** 2)

    missing_buffer = ~valid
    missing_components, missing_count = label(~valid)
    large_missing = np.zeros_like(valid)
    for component_id in range(1, missing_count + 1):
        component = missing_components == component_id
        if np.count_nonzero(component) > mean_pixels:
            large_missing |= component
    if np.any(large_missing):
        missing_buffer |= binary_dilation(
            large_missing,
            structure=np.ones((2 * sobel_half + 1, 2 * sobel_half + 1), dtype=bool),
        )
    # 子集边缘没有框外邻域，不能把数据截断边界误识别成海洋锋轴线。
    boundary_safe = np.ones_like(valid, dtype=bool)
    edge_guard = max(1, sobel_half)
    boundary_safe[:edge_guard, :] = False
    boundary_safe[-edge_guard:, :] = False
    boundary_safe[:, :edge_guard] = False
    boundary_safe[:, -edge_guard:] = False
    allowed = valid & ~missing_buffer & boundary_safe
    zone &= allowed
    zone = _fill_small_holes(zone, resolution, cfg.min_zone_size_deg, allowed)

    local_maximum = np.zeros_like(zone)
    for row_offset, col_offset in ((0, 1), (1, 0), (1, 1), (1, -1)):
        first = np.nan_to_num(_shift2(gradient_per_100km, row_offset, col_offset))
        second = np.nan_to_num(_shift2(gradient_per_100km, -row_offset, -col_offset))
        local_maximum |= (gradient_per_100km >= first) & (gradient_per_100km >= second)
    line = binary_closing(local_maximum & zone, structure=kernel)
    line = _zhang_suen_thin(line) & zone & valid
    minimum_line_pixels = max(3, int(round(cfg.min_front_length_deg / resolution)))
    line = _prune_spurs(line, minimum_line_pixels)
    line = _remove_small_objects(line, minimum_line_pixels)
    return {
        "frontal_zone": zone,
        "front_line": line,
        "strength_per_km": gradient_per_100km / 100.0,
        "resolution_deg": resolution,
        "sobel_half_n": sobel_half,
    }


def sigma0(
    temperature: np.ndarray,
    salinity: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
) -> np.ndarray:
    """Return surface potential-density anomaly (kg/m3), with EOS-80 fallback."""
    temperature = np.asarray(temperature, dtype=np.float64)
    salinity = np.asarray(salinity, dtype=np.float64)
    try:
        import gsw  # type: ignore

        lon2d, lat2d = np.meshgrid(longitude, latitude)
        pressure = gsw.p_from_z(np.zeros_like(lat2d), lat2d)
        absolute_salinity = gsw.SA_from_SP(salinity, pressure, lon2d, lat2d)
        conservative_temperature = gsw.CT_from_t(
            absolute_salinity, temperature, pressure
        )
        return np.asarray(gsw.sigma0(absolute_salinity, conservative_temperature))
    except ImportError:
        t = temperature
        s = np.maximum(salinity, 0.0)
        rho_w = (
            999.842594 + 6.793952e-2 * t - 9.095290e-3 * t**2
            + 1.001685e-4 * t**3 - 1.120083e-6 * t**4 + 6.536332e-9 * t**5
        )
        a = 0.824493 - 4.0899e-3 * t + 7.6438e-5 * t**2 - 8.2467e-7 * t**3 + 5.3875e-9 * t**4
        b = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * t**2
        return rho_w + a * s + b * s**1.5 + 4.8314e-4 * s**2 - 1000.0


def _neighbours(pixel: tuple[int, int], pixels: set[tuple[int, int]]) -> list[tuple[int, int]]:
    row, col = pixel
    result = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            candidate = (row + dr, col + dc)
            if not (dr or dc) or candidate not in pixels:
                continue
            # A staircase contains both an orthogonal and a diagonal contact.
            # Keeping both turns a simple line into an artificial graph branch.
            if dr and dc and (
                (row + dr, col) in pixels or (row, col + dc) in pixels
            ):
                continue
            result.append(candidate)
    return sorted(result)


def _edge(first: tuple[int, int], second: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (first, second) if first <= second else (second, first)


def _trace_axes(
    line: np.ndarray,
) -> list[tuple[list[tuple[int, int]], set[tuple[int, int]]]]:
    pixels = {tuple(value) for value in np.argwhere(line)}
    if not pixels:
        return []
    neighbours = {pixel: _neighbours(pixel, pixels) for pixel in pixels}
    remaining = set(pixels)
    components: list[set[tuple[int, int]]] = []
    while remaining:
        seed = min(remaining)
        component = {seed}
        pending = [seed]
        remaining.remove(seed)
        while pending:
            current = pending.pop()
            for adjacent in neighbours[current]:
                if adjacent in remaining:
                    remaining.remove(adjacent)
                    component.add(adjacent)
                    pending.append(adjacent)
        components.append(component)

    axes: list[tuple[list[tuple[int, int]], set[tuple[int, int]]]] = []
    for component in sorted(components, key=min):
        endpoints = sorted(
            pixel for pixel in component
            if len([point for point in neighbours[pixel] if point in component]) == 1
        )
        start = endpoints[0] if endpoints else min(component)
        maximum_degree = max(
            len([point for point in neighbours[pixel] if point in component])
            for pixel in component
        )
        visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        path = [start]
        if maximum_degree <= 2:
            previous = None
            current = start
            while True:
                candidates = [
                    point for point in neighbours[current]
                    if point in component and point != previous
                    and _edge(current, point) not in visited_edges
                ]
                if not candidates:
                    break
                next_pixel = candidates[0]
                visited_edges.add(_edge(current, next_pixel))
                path.append(next_pixel)
                previous, current = current, next_pixel
        else:
            # A branched skeleton is emitted as one continuous drawing path.
            # Returning to a junction repeats coordinates but never creates a
            # spurious straight segment between disconnected branches.
            stack: list[tuple[tuple[int, int], Any]] = [
                (start, iter(neighbours[start]))
            ]
            while stack:
                current, iterator = stack[-1]
                for adjacent in iterator:
                    edge = _edge(current, adjacent)
                    if adjacent not in component or edge in visited_edges:
                        continue
                    visited_edges.add(edge)
                    path.append(adjacent)
                    stack.append((adjacent, iter(neighbours[adjacent])))
                    break
                else:
                    stack.pop()
                    if stack:
                        path.append(stack[-1][0])
        if len(path) >= 2:
            axes.append((path, component))
    return axes


def _segment_length_km(longitude: np.ndarray, latitude: np.ndarray) -> float:
    if longitude.size < 2:
        return 0.0
    lon1, lon2 = np.deg2rad(longitude[:-1]), np.deg2rad(longitude[1:])
    lat1, lat2 = np.deg2rad(latitude[:-1]), np.deg2rad(latitude[1:])
    a = np.sin((lat2 - lat1) / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    return float(np.sum(2.0 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))))


def _component_length_km(
    component: set[tuple[int, int]],
    longitude: np.ndarray,
    latitude: np.ndarray,
) -> float:
    total = 0.0
    for first in component:
        for second in _neighbours(first, component):
            if first >= second:
                continue
            lon = np.asarray([longitude[first[1]], longitude[second[1]]])
            lat = np.asarray([latitude[first[0]], latitude[second[0]]])
            total += _segment_length_km(lon, lat)
    return total


def _orientation_deg(longitude: np.ndarray, latitude: np.ndarray) -> float:
    mean_lat = math.radians(float(np.mean(latitude)))
    x = (longitude - np.mean(longitude)) * math.cos(mean_lat)
    y = latitude - np.mean(latitude)
    covariance = np.cov(np.vstack((x, y)))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    return float(math.degrees(math.atan2(direction[0], direction[1])) % 180.0)


def build_response(
    field: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
) -> dict[str, Any]:
    result = detect_fronts(field, longitude, latitude)
    line = np.asarray(result["front_line"], dtype=bool)
    strength = np.asarray(result["strength_per_km"], dtype=np.float64)
    axes = []
    for line_id, (pixels, component) in enumerate(_trace_axes(line), start=1):
        rows = np.asarray([pixel[0] for pixel in pixels], dtype=np.int64)
        cols = np.asarray([pixel[1] for pixel in pixels], dtype=np.int64)
        axis_lon = np.asarray(longitude, dtype=np.float64)[cols]
        axis_lat = np.asarray(latitude, dtype=np.float64)[rows]
        axes.append({
            "lineId": int(line_id),
            "size": int(len(pixels)),
            "longitude": np.round(axis_lon, 6).tolist(),
            "latitude": np.round(axis_lat, 6).tolist(),
            "strengthPerKm": np.round(strength[rows, cols], 8).tolist(),
            "lengthKm": round(_component_length_km(
                component,
                np.asarray(longitude, dtype=np.float64),
                np.asarray(latitude, dtype=np.float64),
            ), 3),
            "orientationDeg": round(_orientation_deg(
                np.asarray([longitude[pixel[1]] for pixel in component]),
                np.asarray([latitude[pixel[0]] for pixel in component]),
            ), 3),
        })

    serialised_strength = np.where(np.isfinite(field), strength, 9999.0)
    rows, cols = np.asarray(field).shape
    return {
        "rows": int(rows),
        "cols": int(cols),
        "longitude": np.round(np.asarray(longitude, dtype=np.float64), 6).tolist(),
        "latitude": np.round(np.asarray(latitude, dtype=np.float64), 6).tolist(),
        "size": int(rows * cols),
        "strengthPerKm": np.round(serialised_strength, 8).ravel().tolist(),
        "frontAxes": axes,
    }

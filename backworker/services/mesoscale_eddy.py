"""Mesoscale-eddy OW product orchestration and portal response formatting."""

from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from netCDF4 import Dataset, num2date

from .mesoscale_eddy_algorithm import EddyConfig, detect_and_track


MAX_CONTOUR_POINTS = 240
MIN_EDDY_RADIUS_KM = 10.0
MIN_EDDY_AREA_PIXELS = 4
MAX_HORIZONTAL_POINTS = 120_000
_HYCOM_TIME_NAME = re.compile(
    r"_(?P<cycle>\d{10})_t(?P<lead>\d{4})_(?:ssh|u3z|v3z)\.nc$",
    re.IGNORECASE,
)


def _detection_ocean_mask(data: Any, fields: Any) -> np.ndarray:
    """构造 SSH/U/V 共同有效且不在 GEBCO 陆地上的逐帧海洋掩码。"""
    mask = (
        np.isfinite(np.asarray(data.ssh, dtype=np.float64))
        & np.isfinite(np.asarray(fields.sla_proxy, dtype=np.float64))
        & np.isfinite(np.asarray(fields.u_surface, dtype=np.float64))
        & np.isfinite(np.asarray(fields.v_surface, dtype=np.float64))
    )
    try:
        from .ais_land_filter import get_land_mask

        lon2d, lat2d = np.meshgrid(data.longitude, data.latitude)
        elevation = get_land_mask().sample(lon2d.ravel(), lat2d.ravel())
        gebco_land = np.asarray(elevation, dtype=np.float64).reshape(lon2d.shape) >= 0.0
        mask &= ~gebco_land[None, :, :]
    except (FileNotFoundError, OSError, ValueError):
        # GEBCO 是交叉校验；文件不可用时仍严格采用 HYCOM 三变量共同掩码。
        pass
    return mask


@dataclass(frozen=True)
class HycomRecord:
    valid_time: datetime
    kind: str
    path: Path
    source: str = "directory"


def file_valid_time(path: Path) -> datetime:
    """Infer a HYCOM file's valid time from its name, then its NetCDF axis."""
    match = _HYCOM_TIME_NAME.search(Path(path).name)
    if match is not None:
        cycle = datetime.strptime(match.group("cycle"), "%Y%m%d%H")
        return cycle + timedelta(hours=int(match.group("lead")))

    with Dataset(str(path)) as dataset:
        name = next(
            (candidate for candidate in ("time", "valid_time") if candidate in dataset.variables),
            None,
        )
        if name is None:
            raise ValueError(f"文件 {Path(path).name} 缺少 time/valid_time 时间坐标。")
        variable = dataset.variables[name]
        values = np.asarray(variable[:]).reshape(-1)
        units = getattr(variable, "units", "")
        if not values.size or not units:
            raise ValueError(f"文件 {Path(path).name} 的时间坐标为空或缺少 units。")
        value = num2date(
            values[0], units, getattr(variable, "calendar", "standard"),
            only_use_cftime_datetimes=False,
        )
    return datetime(
        value.year, value.month, value.day,
        value.hour, value.minute, value.second,
    )


def configured_file_records(paths: Sequence[str], kind: str) -> list[HycomRecord]:
    """Build time-labelled records from configured ``file`` mode paths."""
    records = []
    for raw_path in paths:
        path = Path(raw_path)
        safe_path = netcdf_safe_data_directory(path.parent) / path.name
        records.append(HycomRecord(
            valid_time=file_valid_time(safe_path),
            kind=kind,
            path=safe_path,
            source="file",
        ))
    return sorted(records, key=lambda item: item.valid_time)


def netcdf_safe_data_directory(path: Path) -> Path:
    """Return an ASCII path to a data directory for netCDF-C on Windows."""
    root = Path(path).resolve()
    if os.name != "nt" or str(root).isascii():
        return root
    try:
        relative = root.relative_to(Path.cwd().resolve())
        if str(relative).isascii():
            return relative
    except ValueError:
        pass

    digest = hashlib.sha1(str(root).encode("utf-8")).hexdigest()[:12]
    junction = Path(tempfile.gettempdir()) / f"mesoscale_eddy_data_{digest}"
    if junction.exists() and Path(os.path.realpath(junction)).resolve() == root:
        return junction
    if not junction.exists():
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(junction), str(root)],
            check=True,
            capture_output=True,
            text=True,
        )
    if not junction.exists():
        raise OSError(f"无法为 NetCDF 数据目录创建 ASCII 路径映射：{root}")
    return junction


def select_daily_records(
    records: Iterable[Any], start: datetime, day_count: int,
    tolerance_hours: float = 18.0,
) -> list[Any]:
    """Select one SSH frame per requested day and matching complete U/V frames."""
    records = list(records)
    ssh_records = [item for item in records if item.kind == "ssh"]
    if not ssh_records:
        raise FileNotFoundError("未找到 HYCOM SSH 文件。")

    selected_ssh: list[Any] = []
    used_paths: set[Path] = set()
    tolerance = tolerance_hours * 3600.0
    for offset in range(day_count):
        target = start + timedelta(days=offset)
        record = min(
            ssh_records,
            key=lambda item: abs((item.valid_time - target).total_seconds()),
        )
        difference = abs((record.valid_time - target).total_seconds())
        if difference > tolerance or record.path in used_paths:
            raise FileNotFoundError(
                f"缺少 {target:%Y-%m-%d %H:%M:%S} 附近的逐日 SSH 数据。"
            )
        selected_ssh.append(record)
        used_paths.add(record.path)

    current_by_time: dict[datetime, dict[str, Any]] = defaultdict(dict)
    for item in records:
        if item.kind in {"current_u", "current_v"}:
            current_by_time[item.valid_time][item.kind] = item
    complete = [
        (time_value, values)
        for time_value, values in current_by_time.items()
        if {"current_u", "current_v"} <= values.keys()
    ]
    if not complete:
        raise FileNotFoundError("未找到时间配对的 HYCOM U/V 流速文件。")

    selected_current: dict[tuple[datetime, str], Any] = {}
    for ssh in selected_ssh:
        time_value, pair = min(
            complete, key=lambda item: abs((item[0] - ssh.valid_time).total_seconds())
        )
        if abs((time_value - ssh.valid_time).total_seconds()) > tolerance:
            raise FileNotFoundError(
                f"缺少 {ssh.valid_time:%Y-%m-%d %H:%M:%S} 附近配对的 U/V 流速数据。"
            )
        for kind in ("current_u", "current_v"):
            selected_current[(time_value, kind)] = pair[kind]
    return sorted(
        [*selected_ssh, *selected_current.values()],
        key=lambda item: (item.valid_time, item.kind),
    )


def run_ow_product(
    records: Sequence[Any], bbox: Sequence[float], start: datetime,
    day_count: int, max_horizontal_points: int = MAX_HORIZONTAL_POINTS,
) -> dict[str, Any]:
    """Load selected HYCOM frames and run the delivered OW-enabled detector."""
    # Imported lazily: the legacy analysis module also contains optional plotting code.
    from backworker.mesoscale_eddy_analysis import calculate_fields, load_data

    selected = select_daily_records(records, start, day_count)
    data = load_data(selected, bbox, max_horizontal_points)
    fields = calculate_fields(data, smooth_km=20.0, background_km=180.0)
    config = EddyConfig(
        sla_unit="m",
        # 10 km 门槛需要配合更小的最小连通域；否则原默认
        # 9 像素会在 0.08° HYCOM 网格上将实际下限抬高到约 14 km。
        min_radius_km=MIN_EDDY_RADIUS_KM,
        min_area_pixels=MIN_EDDY_AREA_PIXELS,
        ow_enabled=True,
        lnam_enabled=True,
        quality_enabled=True,
    )
    labels = [value.isoformat(sep=" ", timespec="seconds") for value in data.times]
    ocean_mask = _detection_ocean_mask(data, fields)
    sla_sequence = np.where(ocean_mask, fields.sla_proxy, np.nan)
    u_sequence = np.where(ocean_mask, fields.u_surface, np.nan)
    v_sequence = np.where(ocean_mask, fields.v_surface, np.nan)
    result = detect_and_track(
        sla_sequence,
        data.longitude,
        data.latitude,
        times=labels,
        config=config,
        return_raster=True,
        u_sequence=u_sequence,
        v_sequence=v_sequence,
    )
    return format_response(
        result,
        data.longitude,
        data.latitude,
        sea_level_anomaly=fields.sla_proxy[-1],
        valid_time=data.times[-1] if data.times else None,
    )


def _contour_coordinates(
    raster: np.ndarray, eddy_id: int, longitude: np.ndarray, latitude: np.ndarray,
) -> tuple[list[float], list[float]]:
    """沿涡旋栅格单元外缘追踪真实闭合边界，不使用凸包。"""
    region = np.asarray(raster) == int(eddy_id)
    rows, cols = np.where(region)
    if not rows.size:
        return [], []

    height, width = region.shape
    edges = set()
    for row, col in zip(rows.tolist(), cols.tolist()):
        if row == 0 or not region[row - 1, col]:
            edges.add(((row, col), (row, col + 1)))
        if col == width - 1 or not region[row, col + 1]:
            edges.add(((row, col + 1), (row + 1, col + 1)))
        if row == height - 1 or not region[row + 1, col]:
            edges.add(((row + 1, col + 1), (row + 1, col)))
        if col == 0 or not region[row, col - 1]:
            edges.add(((row + 1, col), (row, col)))

    adjacency: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for start, end in edges:
        adjacency[start].append(end)
    unused = set(edges)
    loops: list[list[tuple[int, int]]] = []
    while unused:
        first = min(unused)
        start, current = first
        unused.remove(first)
        loop = [start, current]
        while current != start:
            candidates = [
                endpoint for endpoint in adjacency.get(current, ())
                if (current, endpoint) in unused
            ]
            if not candidates:
                break
            endpoint = min(candidates)
            unused.remove((current, endpoint))
            loop.append(endpoint)
            current = endpoint
        if len(loop) >= 4 and loop[-1] == loop[0]:
            loops.append(loop)
    if not loops:
        return [], []

    def signed_area(loop):
        points = np.asarray(loop, dtype=np.float64)
        return 0.5 * float(np.sum(
            points[:-1, 1] * points[1:, 0]
            - points[1:, 1] * points[:-1, 0]
        ))

    loop = max(loops, key=lambda item: abs(signed_area(item)))
    longitude = np.asarray(longitude, dtype=np.float64)
    latitude = np.asarray(latitude, dtype=np.float64)
    loop_array = np.asarray(loop, dtype=np.int64)
    # 每条顺时针边的右侧就是涡旋内部单元。响应输出该内部边界格点中心，
    # 避免单元角点因半格偏移落入 GEBCO 陆地，同时保持真实非凸外形。
    boundary_cells = []
    for start, end in zip(loop_array[:-1], loop_array[1:]):
        delta_row = int(end[0] - start[0])
        delta_col = int(end[1] - start[1])
        row = int(round((start[0] + end[0]) * 0.5 + delta_col * 0.5 - 0.5))
        col = int(round((start[1] + end[1]) * 0.5 - delta_row * 0.5 - 0.5))
        cell = (row, col)
        if 0 <= row < height and 0 <= col < width and region[row, col]:
            if not boundary_cells or boundary_cells[-1] != cell:
                boundary_cells.append(cell)
    if len(boundary_cells) < 3:
        return [], []
    if boundary_cells[0] != boundary_cells[-1]:
        boundary_cells.append(boundary_cells[0])
    boundary_array = np.asarray(boundary_cells, dtype=np.int64)
    if boundary_array.shape[0] > MAX_CONTOUR_POINTS:
        indexes = np.linspace(
            0, boundary_array.shape[0] - 2, MAX_CONTOUR_POINTS - 1
        ).round().astype(np.int64)
        boundary_array = np.vstack((boundary_array[indexes], boundary_array[0]))
    lon_values = longitude[boundary_array[:, 1]].tolist()
    lat_values = latitude[boundary_array[:, 0]].tolist()
    return lon_values, lat_values


def _polarity_product(
    frame: Mapping[str, Any], polarity: str,
    longitude: np.ndarray, latitude: np.ndarray,
) -> dict[str, Any]:
    selected = [item for item in frame.get("eddies", []) if item["polarity"] == polarity]
    contours = []
    raster = np.asarray(frame.get("eddy_raster"))
    for eddy in selected:
        contour_lon, contour_lat = _contour_coordinates(
            raster, eddy["eddy_id"], longitude, latitude
        )
        contours.append({
            "equivalentRadiusM": float(eddy["radius_km"]) * 1000.0,
            "longitude": contour_lon,
            "latitude": contour_lat,
        })
    mean_radius = (
        float(np.mean([float(item["radius_km"]) for item in selected])) * 1000.0
        if selected else 0.0
    )
    return {
        "size": len(selected),
        "contour": contours,
        "equivalentRadiusM": mean_radius,
        "longitude": [float(item["center_lon"]) for item in selected],
        "latitude": [float(item["center_lat"]) for item in selected],
    }


def format_response(
    result: Mapping[str, Any], longitude: np.ndarray, latitude: np.ndarray,
    sea_level_anomaly: np.ndarray | None = None,
    valid_time: datetime | None = None,
) -> dict[str, Any]:
    """Convert algorithm output to the product contract shown in the response table."""
    detections = list(result.get("detections") or [])
    if not detections:
        raise ValueError("中尺度涡算法未返回任何时次。")
    frame = detections[-1]
    tracks = {"cyclonic": [], "anticyclonic": []}
    for item in (result.get("tracking") or {}).get("tracks", []):
        path = list(item.get("path") or [])
        polarity = str(item.get("polarity") or "").strip().lower()
        if polarity not in tracks:
            raise ValueError(f"轨迹极性无效：{polarity or '空值'}。")
        tracks[polarity].append({
            "size": len(path),
            "frame": [int(point.get("frame", index)) for index, point in enumerate(path)],
            "longitude": [float(point["lon"]) for point in path],
            "latitude": [float(point["lat"]) for point in path],
        })
    response = {
        "eddies": {
            "cyclonic": _polarity_product(frame, "cyclonic", longitude, latitude),
            "anticyclonic": _polarity_product(
                frame, "anticyclonic", longitude, latitude
            ),
        },
        "tracks": {
            polarity: {"size": len(items), "track": items}
            for polarity, items in tracks.items()
        },
    }
    if sea_level_anomaly is not None:
        anomaly = np.asarray(sea_level_anomaly, dtype=np.float64)
        expected = (len(latitude), len(longitude))
        if anomaly.shape != expected:
            raise ValueError(
                f"海面高度异常网格尺寸 {anomaly.shape} 与经纬网格 {expected} 不一致。"
            )
        response["seaLevelAnomaly"] = {
            "rows": int(anomaly.shape[0]),
            "cols": int(anomaly.shape[1]),
            "longitude": [float(value) for value in longitude],
            "latitude": [float(value) for value in latitude],
            "valuesM": [
                round(float(value), 8) if np.isfinite(value) else None
                for value in anomaly.ravel()
            ],
            "unit": "m",
            "time": valid_time.isoformat(sep=" ", timespec="seconds") if valid_time else "",
        }
    return response


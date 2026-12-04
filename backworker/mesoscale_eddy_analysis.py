# -*- coding: utf-8 -*-
"""HYCOM 中尺度涡识别、跟踪、统计与制图模块。

该模块不修改现有 FastAPI 接口，既可作为新功能被后续接口调用，也可
独立运行。输入为 HYCOM 海表高度和表层东/北向流速，当前短时序数据使用
空间大尺度背景估计 SLA 和 EKE 代理量；当后续扩展为长时序时，可直接
将背景场替换为月/季节气候态，识别、跟踪和输出结构不变。

主要入口
--------
``analyse_mesoscale_eddies(options)`` 返回可 JSON 序列化的摘要。

默认研究区为南海（东经 105°—125°、北纬 5°—25°），避免将全球大文件
一次读入内存。示例：

    python backworker/mesoscale_eddy_analysis.py --source auto \
        --bbox 105 5 125 25 --output-dir mesoscale_eddy_output

输出产品
--------
* mesoscale_eddy_spatial_distribution.png：涡旋空间分布图；
* mesoscale_eddy_intensity_distribution.png：SLA、EKE、涡度强度图；
* mesoscale_eddy_tracks_timeseries.png：移动轨迹和强度时序图；
* mesoscale_eddy_seasonal_statistics.png：四季发生频次图；
* mesoscale_eddy_observations.csv：逐时涡对象清单；
* mesoscale_eddy_tracks.csv：轨迹汇总表；
* mesoscale_eddy_fields.npz：可复用诊断场；
* mesoscale_eddy_summary.json：分析摘要。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from netCDF4 import Dataset, num2date
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    binary_opening,
    gaussian_filter,
    label as connected_label,
)
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull


KIND_TO_CATALOG_TYPE = {
    "ssh": "DT_ENV_SSH",
    "current_u": "DT_ENV_CURRENT_U",
    "current_v": "DT_ENV_CURRENT_V",
}
CATALOG_TYPE_TO_KIND = {value: key for key, value in KIND_TO_CATALOG_TYPE.items()}
KIND_TO_SUFFIX = {"ssh": "ssh", "current_u": "u3z", "current_v": "v3z"}
KIND_TO_VARIABLES = {
    "ssh": ("surf_el", "sea_surface_elevation", "ssh"),
    "current_u": ("water_u", "eastward_sea_water_velocity", "u3z"),
    "current_v": ("water_v", "northward_sea_water_velocity", "v3z"),
}
LON_NAMES = ("lon", "longitude", "x")
LAT_NAMES = ("lat", "latitude", "y")
DEPTH_NAMES = ("depth", "depth_m", "lev", "level", "z")
TIME_NAMES = ("time", "valid_time")
SEASONS = (
    ("spring", "春季（3—5月）", (3, 4, 5)),
    ("summer", "夏季（6—8月）", (6, 7, 8)),
    ("autumn", "秋季（9—11月）", (9, 10, 11)),
    ("winter", "冬季（12—2月）", (12, 1, 2)),
)
DEFAULT_BBOX = (105.0, 5.0, 125.0, 25.0)
EARTH_RADIUS_M = 6_371_000.0


def _configure_chinese_font() -> str:
    candidates = (
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
        "WenQuanYi Micro Hei", "Arial Unicode MS",
    )
    available = {font.name for font in font_manager.fontManager.ttflist}
    selected = next((name for name in candidates if name in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [selected, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return selected


CHINESE_FONT = _configure_chinese_font()


@dataclass(frozen=True)
class FileRecord:
    valid_time: datetime
    kind: str
    path: Path
    source: str


@dataclass
class EddyData:
    longitude: np.ndarray
    latitude: np.ndarray
    times: list[datetime]
    current_times: list[datetime]
    ssh: np.ndarray
    current_u: np.ndarray
    current_v: np.ndarray
    source_files: dict[str, list[str]]


@dataclass
class EddyFields:
    sla_proxy: np.ndarray
    u_surface: np.ndarray
    v_surface: np.ndarray
    eke_proxy: np.ndarray
    relative_vorticity: np.ndarray
    okubo_weiss: np.ndarray
    occurrence_count: np.ndarray


def _json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"无法将 {type(value)!r} 编码为 JSON")


def _safe_nanmean(values: np.ndarray, axis: Any = None) -> np.ndarray:
    """对海陆掩膜中的全 NaN 单元求平均，且不产生无意义运行告警。"""
    finite = np.isfinite(values)
    count = np.sum(finite, axis=axis)
    total = np.sum(np.where(finite, values, 0.0), axis=axis)
    return np.divide(
        total, count, out=np.full(np.shape(total), np.nan, dtype=np.float64), where=count > 0
    )


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    text = str(value).strip().replace("T", " ").replace("Z", "")
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None)
    except ValueError as exc:
        raise ValueError(f"不支持的时间值：{value!r}") from exc


def _find_variable(dataset: Dataset, candidates: Iterable[str]) -> str:
    by_lower = {name.lower(): name for name in dataset.variables}
    for candidate in candidates:
        if candidate.lower() in by_lower:
            return by_lower[candidate.lower()]
    raise KeyError(f"文件 {dataset.filepath()} 中不存在候选变量 {tuple(candidates)!r}")


def _coordinate(dataset: Dataset, candidates: Sequence[str]) -> tuple[str, np.ndarray]:
    name = _find_variable(dataset, candidates)
    values = np.asarray(dataset.variables[name][:], dtype=np.float64).squeeze()
    if values.ndim != 1:
        raise ValueError(f"坐标 {name!r} 必须是一维数组")
    return name, values


def _nc_time(path: Path) -> datetime:
    with Dataset(path) as dataset:
        name = _find_variable(dataset, TIME_NAMES)
        variable = dataset.variables[name]
        raw = np.asarray(variable[:]).reshape(-1)
        if not raw.size:
            raise ValueError(f"文件 {path} 的时间坐标为空")
        converted = num2date(
            raw[0], variable.units, getattr(variable, "calendar", "standard"),
            only_use_cftime_datetimes=False,
        )
        return datetime(
            converted.year, converted.month, converted.day,
            converted.hour, converted.minute, converted.second,
        )


def _resolve_catalog_path(raw_path: Any, file_name: Any, data_dir: Path) -> Path | None:
    candidates: list[Path] = []
    if file_name:
        candidates.append(data_dir / Path(str(file_name)).name)
    if raw_path:
        candidates.append(data_dir / Path(str(raw_path)).name)
        candidates.append(Path(str(raw_path)))
    # Windows 上部分 netCDF-C 组合不能正确处理含中文的绝对路径。
    # 优先保留 data_dir/file_name 形式的相对路径，让底层库仅接收
    # ASCII 目录段；这不改变文件的实际位置。
    return next((path for path in candidates if path.is_file()), None)


def discover_catalog_records(
    config: Mapping[str, Any], data_dir: Path, data_source: str,
) -> list[FileRecord]:
    """从 PostgreSQL 文件目录只读查询 SSH 和流速文件。"""
    from backworker.postgres_compat import connect_utf8, raise_query_encoding_error

    service = dict((config.get("DATA_SERVICES") or {}).get("api1") or {})
    if not service:
        raise ValueError("data_config.json 缺少 DATA_SERVICES.api1 配置")
    connection_options = {
        "host": service.get("host", "127.0.0.1"),
        "port": int(service.get("port", 5432)),
        "dbname": service.get("dbname", "Ocean_meta"),
        "user": service.get("user", "postgres"),
        "password": service.get("password", ""),
        "connect_timeout": int(service.get("connect_timeout", 5)),
    }
    query = '''SELECT "time", "dataType", "fileName", "filePath"
               FROM "datasetFileCatalog"
               WHERE "dataSource" = %s AND "isEnv" = TRUE
                 AND "dataType" = ANY(%s)
               ORDER BY "time", "dataType"'''
    records: list[FileRecord] = []
    try:
        with connect_utf8(connection_options) as connection:
            connection.set_session(readonly=True)
            with connection.cursor() as cursor:
                cursor.execute(query, (data_source, list(CATALOG_TYPE_TO_KIND)))
                for raw_time, data_type, file_name, file_path in cursor.fetchall():
                    path = _resolve_catalog_path(file_path, file_name, data_dir)
                    if path is None:
                        warnings.warn(f"目录表中的文件在本地不存在：{file_path or file_name}")
                        continue
                    records.append(FileRecord(
                        _as_datetime(raw_time), CATALOG_TYPE_TO_KIND[data_type], path, "catalog"
                    ))
    except UnicodeDecodeError as exc:
        raise_query_encoding_error(exc, connection_options)
    return records


def discover_directory_records(data_dir: Path) -> list[FileRecord]:
    pattern = re.compile(r"_t\d{4}_(u3z|v3z|ssh)\.nc$", re.IGNORECASE)
    suffix_to_kind = {value.lower(): key for key, value in KIND_TO_SUFFIX.items()}
    records: list[FileRecord] = []
    for path in data_dir.rglob("*.nc"):
        match = pattern.search(path.name)
        if match:
            records.append(FileRecord(
                _nc_time(path), suffix_to_kind[match.group(1).lower()], path, "directory"
            ))
    return records


def discover_records(
    source: str, config_path: Path, data_dir: Path, data_source: str,
) -> list[FileRecord]:
    config = _load_config(config_path)
    merged: dict[tuple[datetime, str], FileRecord] = {}
    if source in {"auto", "catalog"}:
        try:
            for record in discover_catalog_records(config, data_dir, data_source):
                merged[(record.valid_time, record.kind)] = record
        except Exception as exc:
            if source == "catalog":
                raise
            warnings.warn(f"数据库目录查询失败，改用数据目录扫描：{exc}")
    if source in {"auto", "directory"}:
        for record in discover_directory_records(data_dir):
            merged.setdefault((record.valid_time, record.kind), record)
    if not merged:
        raise FileNotFoundError("未发现可用的 HYCOM SSH/U/V 文件")
    return sorted(merged.values(), key=lambda item: (item.valid_time, item.kind))


def _bounded_slice(axis: np.ndarray, lower: float, upper: float) -> slice:
    if axis.size < 2 or np.any(np.diff(axis) <= 0):
        raise ValueError("当前仅支持严格递增的坐标轴")
    start = max(0, int(np.searchsorted(axis, lower, side="left")))
    stop = min(axis.size, int(np.searchsorted(axis, upper, side="right")))
    if stop <= start:
        raise ValueError(f"请求范围 [{lower}, {upper}] 与数据范围没有交集")
    return slice(start, stop)


def _normalise_bbox(
    bbox: Sequence[float], source_lon: np.ndarray,
) -> tuple[float, float, float, float]:
    west, south, east, north = map(float, bbox)
    if south >= north:
        raise ValueError("bbox 必须满足南界小于北界")
    if np.nanmin(source_lon) >= 0.0:
        west %= 360.0
        east %= 360.0
    if west >= east:
        raise ValueError("当前版本的 bbox 不支持跨越国际日期变更线")
    return west, south, east, north


def _read_surface_yx(
    dataset: Dataset, variable_name: str, lat_name: str, lon_name: str,
    lat_slice: slice, lon_slice: slice, stride: int,
) -> np.ndarray:
    variable = dataset.variables[variable_name]
    selections: list[Any] = []
    remaining: list[str] = []
    for dimension in variable.dimensions:
        if dimension == lat_name:
            selections.append(slice(lat_slice.start, lat_slice.stop, stride))
            remaining.append("lat")
        elif dimension == lon_name:
            selections.append(slice(lon_slice.start, lon_slice.stop, stride))
            remaining.append("lon")
        elif dimension.lower() in TIME_NAMES or len(dataset.dimensions[dimension]) == 1:
            selections.append(0)
        elif dimension.lower() in DEPTH_NAMES:
            selections.append(0)
        else:
            raise ValueError(f"变量 {variable_name!r} 中存在不支持的维度 {dimension!r}")
    if set(remaining) != {"lat", "lon"}:
        raise ValueError(f"变量 {variable_name!r} 不包含纬度和经度维度")
    raw = variable[tuple(selections)]
    values = np.asarray(np.ma.filled(raw, np.nan), dtype=np.float64)
    values = np.transpose(values, [remaining.index(name) for name in ("lat", "lon")])
    values[~np.isfinite(values)] = np.nan
    return values


def _assert_same_axis(actual: np.ndarray, expected: np.ndarray, label: str, path: Path) -> None:
    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=0.0, atol=1e-8):
        raise ValueError(f"文件 {path.name} 的{label}网格与基准网格不一致")


def _complete_current_groups(records: Sequence[FileRecord]) -> list[tuple[datetime, dict[str, Path]]]:
    grouped: dict[datetime, dict[str, Path]] = defaultdict(dict)
    for record in records:
        if record.kind in {"current_u", "current_v"}:
            grouped[record.valid_time][record.kind] = record.path
    complete = [
        (time, paths) for time, paths in sorted(grouped.items())
        if "current_u" in paths and "current_v" in paths
    ]
    if not complete:
        raise FileNotFoundError("未找到时间配对的 HYCOM U/V 流速文件")
    return complete


def load_data(
    records: Sequence[FileRecord], bbox: Sequence[float], max_horizontal_points: int,
) -> EddyData:
    ssh_records = [record for record in records if record.kind == "ssh"]
    current_groups = _complete_current_groups(records)
    if not ssh_records:
        raise FileNotFoundError("未找到 HYCOM SSH 文件")

    with Dataset(ssh_records[0].path) as dataset:
        lon_name, source_lon = _coordinate(dataset, LON_NAMES)
        lat_name, source_lat = _coordinate(dataset, LAT_NAMES)
    west, south, east, north = _normalise_bbox(bbox, source_lon)
    lon_slice = _bounded_slice(source_lon, west, east)
    lat_slice = _bounded_slice(source_lat, south, north)
    horizontal_count = (lon_slice.stop - lon_slice.start) * (lat_slice.stop - lat_slice.start)
    stride = max(1, int(math.ceil(math.sqrt(horizontal_count / max_horizontal_points))))
    source_longitude = source_lon[lon_slice][::stride]
    # 跨 180° 的切片在源坐标轴上是连续的（0~360），保持展开经度即可；
    # 其余情况仍换算到 -180~180，维持既有响应习惯。
    spans_dateline = (
        source_longitude.size >= 2
        and float(source_longitude[0]) < 180.0 < float(source_longitude[-1])
    )
    longitude = (
        source_longitude
        if spans_dateline
        else np.where(source_longitude > 180.0, source_longitude - 360.0, source_longitude)
    )
    latitude = source_lat[lat_slice][::stride]

    ssh_values: list[np.ndarray] = []
    source_files: dict[str, list[str]] = {kind: [] for kind in KIND_TO_SUFFIX}
    for record in ssh_records:
        with Dataset(record.path) as dataset:
            file_lon_name, file_lon = _coordinate(dataset, LON_NAMES)
            file_lat_name, file_lat = _coordinate(dataset, LAT_NAMES)
            _assert_same_axis(file_lon[lon_slice][::stride], source_longitude, "经度", record.path)
            _assert_same_axis(file_lat[lat_slice][::stride], latitude, "纬度", record.path)
            variable_name = _find_variable(dataset, KIND_TO_VARIABLES["ssh"])
            ssh_values.append(_read_surface_yx(
                dataset, variable_name, file_lat_name, file_lon_name,
                lat_slice, lon_slice, stride,
            ))
        source_files["ssh"].append(record.path.name)

    current_values: dict[str, list[np.ndarray]] = {"current_u": [], "current_v": []}
    for _, paths in current_groups:
        for kind in ("current_u", "current_v"):
            path = paths[kind]
            with Dataset(path) as dataset:
                file_lon_name, file_lon = _coordinate(dataset, LON_NAMES)
                file_lat_name, file_lat = _coordinate(dataset, LAT_NAMES)
                _assert_same_axis(file_lon[lon_slice][::stride], source_longitude, "经度", path)
                _assert_same_axis(file_lat[lat_slice][::stride], latitude, "纬度", path)
                variable_name = _find_variable(dataset, KIND_TO_VARIABLES[kind])
                current_values[kind].append(_read_surface_yx(
                    dataset, variable_name, file_lat_name, file_lon_name,
                    lat_slice, lon_slice, stride,
                ))
            source_files[kind].append(path.name)

    return EddyData(
        longitude=longitude,
        latitude=latitude,
        times=[record.valid_time for record in ssh_records],
        current_times=[time for time, _ in current_groups],
        ssh=np.stack(ssh_values),
        current_u=np.stack(current_values["current_u"]),
        current_v=np.stack(current_values["current_v"]),
        source_files=source_files,
    )


def _grid_spacing_km(longitude: np.ndarray, latitude: np.ndarray) -> tuple[float, float]:
    dx = abs(float(np.nanmedian(np.diff(longitude)))) * 111.32 * max(
        0.05, math.cos(math.radians(float(np.nanmedian(latitude))))
    )
    dy = abs(float(np.nanmedian(np.diff(latitude)))) * 111.32
    return max(dx, 1e-6), max(dy, 1e-6)


def _nan_gaussian(field: np.ndarray, sigma_yx: tuple[float, float]) -> np.ndarray:
    """对海洋有效格点做归一化平滑，并严格保留原始缺测掩码。"""
    valid = np.isfinite(field)
    values = gaussian_filter(np.where(valid, field, 0.0), sigma_yx, mode="nearest")
    weights = gaussian_filter(valid.astype(float), sigma_yx, mode="nearest")
    result = np.divide(values, weights, out=np.full_like(values, np.nan), where=weights > 1e-6)
    # 归一化卷积只用于避免近岸海洋格点受 NaN 污染，不能反向填充陆地。
    # 否则近岸陆地会因周边海洋权重较高而重新变成有限值，并被误识别为涡旋。
    result[~valid] = np.nan
    return result


def _interpolate_time_fields(
    source_times: Sequence[datetime], values: np.ndarray, target_times: Sequence[datetime],
) -> np.ndarray:
    if len(source_times) != values.shape[0]:
        raise ValueError("流速时间轴与数组长度不一致")
    seconds = np.asarray([(time - source_times[0]).total_seconds() for time in source_times])
    result: list[np.ndarray] = []
    for target in target_times:
        value = (target - source_times[0]).total_seconds()
        if value <= seconds[0]:
            result.append(values[0])
            continue
        if value >= seconds[-1]:
            result.append(values[-1])
            continue
        upper = int(np.searchsorted(seconds, value, side="right"))
        lower = upper - 1
        fraction = (value - seconds[lower]) / (seconds[upper] - seconds[lower])
        result.append(values[lower] * (1.0 - fraction) + values[upper] * fraction)
    return np.stack(result)


def calculate_fields(
    data: EddyData, smooth_km: float, background_km: float,
) -> EddyFields:
    dx_km, dy_km = _grid_spacing_km(data.longitude, data.latitude)
    smooth_sigma = (max(0.5, smooth_km / dy_km), max(0.5, smooth_km / dx_km))
    background_sigma = (
        max(smooth_sigma[0] + 0.5, background_km / dy_km),
        max(smooth_sigma[1] + 0.5, background_km / dx_km),
    )
    sla_values: list[np.ndarray] = []
    for frame in data.ssh:
        fine = _nan_gaussian(frame, smooth_sigma)
        background = _nan_gaussian(frame, background_sigma)
        sla_values.append(fine - background)
    sla = np.stack(sla_values)

    u_surface = _interpolate_time_fields(data.current_times, data.current_u, data.times)
    v_surface = _interpolate_time_fields(data.current_times, data.current_v, data.times)
    eke_values: list[np.ndarray] = []
    vorticity_values: list[np.ndarray] = []
    ow_values: list[np.ndarray] = []
    dlat_rad = abs(float(np.nanmedian(np.diff(np.radians(data.latitude)))))
    dlon_rad = abs(float(np.nanmedian(np.diff(np.radians(data.longitude)))))
    dy_m = max(EARTH_RADIUS_M * dlat_rad, 1.0)
    dx_m = np.maximum(
        EARTH_RADIUS_M * np.cos(np.radians(data.latitude)) * dlon_rad, 1.0
    )[:, None]
    for u_frame, v_frame in zip(u_surface, v_surface):
        u_smooth = _nan_gaussian(u_frame, smooth_sigma)
        v_smooth = _nan_gaussian(v_frame, smooth_sigma)
        u_background = _nan_gaussian(u_frame, background_sigma)
        v_background = _nan_gaussian(v_frame, background_sigma)
        eke_values.append(0.5 * ((u_smooth - u_background) ** 2 + (v_smooth - v_background) ** 2))

        du_dx = np.gradient(u_smooth, axis=1) / dx_m
        dv_dx = np.gradient(v_smooth, axis=1) / dx_m
        du_dy = np.gradient(u_smooth, axis=0) / dy_m
        dv_dy = np.gradient(v_smooth, axis=0) / dy_m
        vorticity = dv_dx - du_dy
        normal_strain = du_dx - dv_dy
        shear_strain = dv_dx + du_dy
        vorticity_values.append(vorticity)
        ow_values.append(normal_strain**2 + shear_strain**2 - vorticity**2)
    return EddyFields(
        sla_proxy=sla,
        u_surface=u_surface,
        v_surface=v_surface,
        eke_proxy=np.stack(eke_values),
        relative_vorticity=np.stack(vorticity_values),
        okubo_weiss=np.stack(ow_values),
        occurrence_count=np.zeros(sla.shape[1:], dtype=np.int32),
    )


def _haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    lon1r, lat1r, lon2r, lat2r = map(math.radians, (lon1, lat1, lon2, lat2))
    dlon = lon2r - lon1r
    dlat = lat2r - lat1r
    value = math.sin(dlat / 2.0) ** 2 + math.cos(lat1r) * math.cos(lat2r) * math.sin(dlon / 2.0) ** 2
    return 2.0 * 6371.0 * math.asin(min(1.0, math.sqrt(value)))


def _boundary_wkt(longitude: np.ndarray, latitude: np.ndarray) -> tuple[str, np.ndarray, np.ndarray]:
    points = np.column_stack((longitude, latitude))
    if len(points) < 3:
        return "", longitude, latitude
    try:
        hull = ConvexHull(points)
        polygon = points[hull.vertices]
    except Exception:
        center = np.nanmean(points, axis=0)
        angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
        polygon = points[np.argsort(angles)]
    if len(polygon) > 80:
        polygon = polygon[:: int(math.ceil(len(polygon) / 80))]
    polygon = np.vstack((polygon, polygon[0]))
    wkt = "POLYGON((" + ",".join(f"{lon:.6f} {lat:.6f}" for lon, lat in polygon) + "))"
    return wkt, polygon[:, 0], polygon[:, 1]


def detect_eddies(
    data: EddyData,
    fields: EddyFields,
    min_amplitude_m: float,
    min_radius_km: float,
    max_radius_km: float,
    detection_percentile: float,
    minimum_circularity: float,
    require_negative_ow: bool,
) -> list[dict[str, Any]]:
    observations: list[dict[str, Any]] = []
    dx_km, dy_km = _grid_spacing_km(data.longitude, data.latitude)
    cell_area = (
        111.32 * abs(float(np.nanmedian(np.diff(data.latitude))))
        * 111.32 * abs(float(np.nanmedian(np.diff(data.longitude))))
        * np.maximum(np.cos(np.radians(data.latitude)), 0.02)
    )[:, None]
    structure = np.ones((3, 3), dtype=bool)

    for time_index, (valid_time, sla) in enumerate(zip(data.times, fields.sla_proxy)):
        finite = np.abs(sla[np.isfinite(sla)])
        if not finite.size:
            continue
        adaptive = float(np.nanpercentile(finite, detection_percentile)) * 0.55
        threshold = max(min_amplitude_m * 0.35, adaptive)
        frame_number = 0
        for anomaly_sign in (-1, 1):
            candidate_mask = np.isfinite(sla) & (anomaly_sign * sla >= threshold)
            candidate_mask = binary_closing(binary_opening(candidate_mask, structure), structure)
            labels, count = connected_label(candidate_mask, structure=structure)
            for component_id in range(1, count + 1):
                component = labels == component_id
                if np.count_nonzero(component) < 5:
                    continue
                y_indices, x_indices = np.where(component)
                if (
                    np.any(y_indices == 0) or np.any(y_indices == sla.shape[0] - 1)
                    or np.any(x_indices == 0) or np.any(x_indices == sla.shape[1] - 1)
                ):
                    continue
                area_km2 = float(np.sum(np.broadcast_to(cell_area, component.shape)[component]))
                radius_km = math.sqrt(max(area_km2, 0.0) / math.pi)
                if radius_km < min_radius_km or radius_km > max_radius_km:
                    continue

                signed_values = np.where(component, anomaly_sign * sla, -np.inf)
                center_y, center_x = map(int, np.unravel_index(np.argmax(signed_values), sla.shape))
                boundary = component & ~binary_erosion(component, structure=structure)
                boundary_reference = float(np.nanmedian(sla[boundary])) if np.any(boundary) else 0.0
                amplitude_m = abs(float(sla[center_y, center_x]) - boundary_reference)
                if not math.isfinite(amplitude_m) or amplitude_m < min_amplitude_m:
                    continue

                perimeter_km = max(1.0, float(np.count_nonzero(boundary)) * math.sqrt(dx_km * dy_km))
                circularity = min(1.0, 4.0 * math.pi * area_km2 / (perimeter_km**2))
                if circularity < minimum_circularity:
                    continue
                component_ow = fields.okubo_weiss[time_index][component]
                finite_ow = component_ow[np.isfinite(component_ow)]
                negative_ow_fraction = float(np.mean(finite_ow < 0.0)) if finite_ow.size else 0.0
                if require_negative_ow and negative_ow_fraction < 0.35:
                    continue

                weights = np.abs(sla[component])
                component_vorticity = fields.relative_vorticity[time_index][component]
                valid_vorticity = np.isfinite(component_vorticity)
                if np.any(valid_vorticity) and np.sum(weights[valid_vorticity]) > 0:
                    mean_vorticity = float(np.average(
                        component_vorticity[valid_vorticity], weights=weights[valid_vorticity]
                    ))
                else:
                    mean_vorticity = float("nan")
                center_lat = float(data.latitude[center_y])
                center_lon = float(data.longitude[center_x])
                rotation_direction = (
                    "counterclockwise" if mean_vorticity > 0 else "clockwise"
                    if mean_vorticity < 0 else "undetermined"
                )
                if abs(center_lat) < 2.0 or not math.isfinite(mean_vorticity):
                    polarity = "equatorial_or_undetermined"
                else:
                    polarity = "cyclonic" if mean_vorticity * math.sin(math.radians(center_lat)) > 0 else "anticyclonic"

                eke_values = fields.eke_proxy[time_index][component]
                speed_values = np.hypot(
                    fields.u_surface[time_index][component], fields.v_surface[time_index][component]
                )
                boundary_y, boundary_x = np.where(boundary)
                boundary_wkt, boundary_lon, boundary_lat = _boundary_wkt(
                    data.longitude[boundary_x], data.latitude[boundary_y]
                )
                fields.occurrence_count[component] += 1
                frame_number += 1
                quality_score = float(np.clip(
                    0.35 * min(1.0, amplitude_m / max(min_amplitude_m * 3.0, 1e-9))
                    + 0.35 * circularity + 0.30 * negative_ow_fraction,
                    0.0, 1.0,
                ))
                observations.append({
                    "observation_id": f"{valid_time:%Y%m%dT%H%M}_{frame_number:03d}",
                    "track_id": "",
                    "time": valid_time,
                    "center_lon": center_lon,
                    "center_lat": center_lat,
                    "polarity": polarity,
                    "rotation_direction": rotation_direction,
                    "radius_km": radius_km,
                    "area_km2": area_km2,
                    "amplitude_m": amplitude_m,
                    "mean_eke_m2_s2": float(np.nanmean(eke_values)) if np.any(np.isfinite(eke_values)) else None,
                    "max_eke_m2_s2": float(np.nanmax(eke_values)) if np.any(np.isfinite(eke_values)) else None,
                    "max_speed_m_s": float(np.nanmax(speed_values)) if np.any(np.isfinite(speed_values)) else None,
                    "mean_vorticity_s1": mean_vorticity if math.isfinite(mean_vorticity) else None,
                    "mean_okubo_weiss_s2": float(np.nanmean(finite_ow)) if finite_ow.size else None,
                    "negative_ow_fraction": negative_ow_fraction,
                    "circularity": circularity,
                    "quality_score": quality_score,
                    "boundary_wkt": boundary_wkt,
                    "_boundary_lon": boundary_lon,
                    "_boundary_lat": boundary_lat,
                    "_time_index": time_index,
                })
    return observations


def link_tracks(
    observations: list[dict[str, Any]], max_speed_km_day: float, max_gap_hours: float,
) -> list[dict[str, Any]]:
    grouped: dict[datetime, list[dict[str, Any]]] = defaultdict(list)
    for observation in observations:
        grouped[observation["time"]].append(observation)
    active: dict[str, dict[str, Any]] = {}
    members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    next_number = 1

    for valid_time in sorted(grouped):
        current = grouped[valid_time]
        eligible = [
            (track_id, previous) for track_id, previous in active.items()
            if 0.0 < (valid_time - previous["time"]).total_seconds() / 3600.0 <= max_gap_hours
        ]
        assigned_current: set[int] = set()
        assigned_tracks: set[str] = set()
        if eligible and current:
            costs = np.full((len(eligible), len(current)), 1e6, dtype=float)
            for row, (track_id, previous) in enumerate(eligible):
                dt_hours = (valid_time - previous["time"]).total_seconds() / 3600.0
                allowed_distance = max(
                    20.0,
                    max_speed_km_day * dt_hours / 24.0
                    + 0.35 * (previous["radius_km"] + np.nanmedian([item["radius_km"] for item in current])),
                )
                for column, item in enumerate(current):
                    if item["polarity"] != previous["polarity"]:
                        continue
                    distance = _haversine_km(
                        previous["center_lon"], previous["center_lat"],
                        item["center_lon"], item["center_lat"],
                    )
                    if distance > allowed_distance:
                        continue
                    radius_change = abs(item["radius_km"] - previous["radius_km"]) / max(
                        item["radius_km"], previous["radius_km"], 1.0
                    )
                    amplitude_change = abs(item["amplitude_m"] - previous["amplitude_m"]) / max(
                        item["amplitude_m"], previous["amplitude_m"], 1e-6
                    )
                    costs[row, column] = distance / allowed_distance + 0.30 * radius_change + 0.20 * amplitude_change
            rows, columns = linear_sum_assignment(costs)
            for row, column in zip(rows, columns):
                if costs[row, column] > 1.45:
                    continue
                track_id = eligible[row][0]
                current[column]["track_id"] = track_id
                active[track_id] = current[column]
                members[track_id].append(current[column])
                assigned_current.add(column)
                assigned_tracks.add(track_id)

        for index, item in enumerate(current):
            if index in assigned_current:
                continue
            track_id = f"E{item['time']:%Y%m%d}_{next_number:04d}"
            next_number += 1
            item["track_id"] = track_id
            active[track_id] = item
            members[track_id].append(item)

        active = {
            track_id: previous for track_id, previous in active.items()
            if (valid_time - previous["time"]).total_seconds() / 3600.0 <= max_gap_hours
        }

    summaries: list[dict[str, Any]] = []
    for track_id, values in sorted(members.items()):
        values.sort(key=lambda item: item["time"])
        distances = [
            _haversine_km(a["center_lon"], a["center_lat"], b["center_lon"], b["center_lat"])
            for a, b in zip(values[:-1], values[1:])
        ]
        lifetime_hours = (values[-1]["time"] - values[0]["time"]).total_seconds() / 3600.0
        summaries.append({
            "track_id": track_id,
            "polarity": values[0]["polarity"],
            "rotation_direction": values[0]["rotation_direction"],
            "start_time": values[0]["time"],
            "end_time": values[-1]["time"],
            "lifetime_hours_observed": lifetime_hours,
            "observation_count": len(values),
            "start_lon": values[0]["center_lon"],
            "start_lat": values[0]["center_lat"],
            "end_lon": values[-1]["center_lon"],
            "end_lat": values[-1]["center_lat"],
            "total_distance_km": float(sum(distances)),
            "mean_translation_km_day": float(sum(distances) / lifetime_hours * 24.0) if lifetime_hours > 0 else 0.0,
            "mean_radius_km": float(np.mean([item["radius_km"] for item in values])),
            "max_radius_km": float(np.max([item["radius_km"] for item in values])),
            "mean_amplitude_m": float(np.mean([item["amplitude_m"] for item in values])),
            "max_amplitude_m": float(np.max([item["amplitude_m"] for item in values])),
            "mean_quality_score": float(np.mean([item["quality_score"] for item in values])),
            "is_complete_lifecycle": False,
        })
    return summaries


def _plot_field(
    axis: plt.Axes, data: EddyData, values: np.ndarray, title: str,
    cmap: str, colorbar_label: str, symmetric: bool = False,
) -> Any:
    vmin = vmax = None
    finite = values[np.isfinite(values)]
    if symmetric and finite.size:
        limit = max(1e-12, float(np.nanpercentile(np.abs(finite), 98)))
        vmin, vmax = -limit, limit
    image = axis.pcolormesh(
        data.longitude, data.latitude, np.ma.masked_invalid(values), shading="auto",
        cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True,
    )
    axis.set_title(title)
    axis.set_xlabel("经度（°）")
    axis.set_ylabel("纬度（°）")
    axis.set_xlim(float(data.longitude[0]), float(data.longitude[-1]))
    axis.set_ylim(float(data.latitude[0]), float(data.latitude[-1]))
    axis.grid(alpha=0.16, linewidth=0.5)
    plt.colorbar(image, ax=axis, shrink=0.84, pad=0.025, label=colorbar_label)
    return image


def plot_spatial_distribution(
    data: EddyData, fields: EddyFields, observations: Sequence[dict[str, Any]], path: Path,
) -> datetime:
    by_time: dict[datetime, list[dict[str, Any]]] = defaultdict(list)
    for item in observations:
        by_time[item["time"]].append(item)
    selected_time = max(data.times, key=lambda time: len(by_time[time]))
    time_index = data.times.index(selected_time)
    figure, axis = plt.subplots(figsize=(12.5, 9.5), constrained_layout=True)
    _plot_field(
        axis, data, fields.sla_proxy[time_index] * 100.0,
        f"中尺度涡空间分布｜{selected_time:%Y-%m-%d %H:%M} UTC",
        "RdBu_r", "SLA 空间高通代理（厘米）", symmetric=True,
    )
    colors = {"cyclonic": "#1368ce", "anticyclonic": "#e63946", "equatorial_or_undetermined": "#6c757d"}
    labels_used: set[str] = set()
    for item in by_time[selected_time]:
        color = colors[item["polarity"]]
        label = {
            "cyclonic": "气旋涡", "anticyclonic": "反气旋涡",
            "equatorial_or_undetermined": "赤道/未定",
        }[item["polarity"]]
        axis.plot(item["_boundary_lon"], item["_boundary_lat"], color=color, lw=1.35, alpha=0.95)
        axis.scatter(
            item["center_lon"], item["center_lat"], s=42, color=color, edgecolor="white",
            linewidth=0.7, zorder=5, label=label if label not in labels_used else None,
        )
        labels_used.add(label)
    if labels_used:
        axis.legend(loc="lower left", framealpha=0.9)
    axis.text(
        0.99, 0.01,
        f"识别涡数：{len(by_time[selected_time])}\n蓝=气旋涡，红=反气旋涡",
        transform=axis.transAxes, ha="right", va="bottom",
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "0.7"}, fontsize=9,
    )
    figure.savefig(path, dpi=210, bbox_inches="tight")
    plt.close(figure)
    return selected_time


def plot_intensity_distribution(data: EddyData, fields: EddyFields, path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(19, 6.5), constrained_layout=True)
    mean_sla_amplitude = _safe_nanmean(np.abs(fields.sla_proxy), axis=0) * 100.0
    mean_eke = _safe_nanmean(fields.eke_proxy, axis=0)
    mean_vorticity = _safe_nanmean(np.abs(fields.relative_vorticity), axis=0) * 1e5
    _plot_field(axes[0], data, mean_sla_amplitude, "平均 SLA 异常幅度", "magma", "厘米")
    _plot_field(axes[1], data, mean_eke, "平均涡动能 EKE 代理", "viridis", "平方米/平方秒")
    _plot_field(axes[2], data, mean_vorticity, "平均相对涡度强度", "inferno", "10^-5 秒^-1")
    figure.suptitle("中尺度涡强度分布（基于现有 HYCOM 短时序）", fontsize=15)
    figure.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(figure)


def plot_tracks_timeseries(
    data: EddyData, observations: Sequence[dict[str, Any]], tracks: Sequence[dict[str, Any]], path: Path,
) -> None:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in observations:
        grouped[item["track_id"]].append(item)
    ranked = sorted(tracks, key=lambda item: (item["observation_count"], item["max_amplitude_m"]), reverse=True)
    selected = ranked[:6]
    figure, axes = plt.subplots(1, 2, figsize=(16, 7.5), constrained_layout=True)
    axes[0].set_title("中尺度涡移动轨迹")
    axes[0].set_xlim(float(data.longitude[0]), float(data.longitude[-1]))
    axes[0].set_ylim(float(data.latitude[0]), float(data.latitude[-1]))
    axes[0].set_xlabel("经度（°）")
    axes[0].set_ylabel("纬度（°）")
    axes[0].grid(alpha=0.2)
    colors = plt.cm.tab10(np.linspace(0.0, 1.0, max(1, len(selected))))
    for color, summary in zip(colors, selected):
        values = sorted(grouped[summary["track_id"]], key=lambda item: item["time"])
        longitudes = [item["center_lon"] for item in values]
        latitudes = [item["center_lat"] for item in values]
        axes[0].plot(longitudes, latitudes, "o-", color=color, lw=1.5, ms=3.5, label=summary["track_id"])
        axes[0].scatter(longitudes[0], latitudes[0], marker="s", s=42, color=color, edgecolor="black", linewidth=0.4)
        axes[0].scatter(longitudes[-1], latitudes[-1], marker="*", s=85, color=color, edgecolor="black", linewidth=0.4)
        axes[1].plot(
            [item["time"] for item in values], [item["amplitude_m"] * 100.0 for item in values],
            "o-", color=color, lw=1.4, ms=3.2, label=summary["track_id"],
        )
    if selected:
        axes[0].legend(fontsize=8, loc="best")
        axes[1].legend(fontsize=8, loc="best")
    else:
        axes[0].text(0.5, 0.5, "未形成可跟踪涡旋", transform=axes[0].transAxes, ha="center", va="center")
    axes[1].set_title("主要轨迹强度时序")
    axes[1].set_xlabel("时间（UTC）")
    axes[1].set_ylabel("SLA 振幅（厘米）")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    axes[1].grid(alpha=0.2)
    figure.suptitle("涡旋移动轨迹与时序演变（■起点，★末点）", fontsize=15)
    figure.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(figure)


def _season_name(month: int) -> str:
    return next(name for name, _, months in SEASONS if month in months)


def plot_seasonal_statistics(
    data: EddyData, observations: Sequence[dict[str, Any]], path: Path,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in SEASONS}
    for item in observations:
        grouped[_season_name(item["time"].month)].append(item)
    figure, axes = plt.subplots(2, 2, figsize=(13, 10.5), constrained_layout=True)
    stats: dict[str, Any] = {}
    maximum_count = max((len(values) for values in grouped.values()), default=1)
    for axis, (name, title, _) in zip(axes.ravel(), SEASONS):
        values = grouped[name]
        stats[name] = {
            "available": bool(values),
            "observation_count": len(values),
            "cyclonic_count": sum(item["polarity"] == "cyclonic" for item in values),
            "anticyclonic_count": sum(item["polarity"] == "anticyclonic" for item in values),
            "mean_radius_km": float(np.mean([item["radius_km"] for item in values])) if values else None,
            "mean_amplitude_m": float(np.mean([item["amplitude_m"] for item in values])) if values else None,
        }
        if not values:
            axis.set_facecolor("#f1f3f5")
            axis.text(0.5, 0.55, "暂无数据", transform=axis.transAxes, ha="center", va="center", fontsize=19, color="0.45")
            axis.text(0.5, 0.43, "扩展长时序后自动统计", transform=axis.transAxes, ha="center", va="center", fontsize=10, color="0.45")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(title)
            continue
        lon = np.asarray([item["center_lon"] for item in values])
        lat = np.asarray([item["center_lat"] for item in values])
        bins_x = max(8, min(35, len(data.longitude) // 8))
        bins_y = max(8, min(35, len(data.latitude) // 8))
        histogram, x_edges, y_edges = np.histogram2d(
            lon, lat, bins=(bins_x, bins_y),
            range=((float(data.longitude[0]), float(data.longitude[-1])), (float(data.latitude[0]), float(data.latitude[-1]))),
        )
        image = axis.pcolormesh(x_edges, y_edges, histogram.T, shading="auto", cmap="YlOrRd", vmin=0, vmax=max(1, np.nanmax(histogram)))
        axis.set_title(f"{title}｜涡对象数={len(values)}")
        axis.set_xlabel("经度（°）")
        axis.set_ylabel("纬度（°）")
        axis.grid(alpha=0.15)
        plt.colorbar(image, ax=axis, shrink=0.8, label="发生频次")
    figure.suptitle("中尺度涡季节统计（仅展示已有数据）", fontsize=15)
    figure.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(figure)
    return stats


def _public_observation(item: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in item.items() if not key.startswith("_")}


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: value.isoformat() if isinstance(value, datetime) else value
                for key, value in row.items()
            })


def analyse_mesoscale_eddies(options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """执行完整的 HYCOM 中尺度涡分析流程。"""
    options = dict(options or {})
    source = str(options.get("source", "auto"))
    # 相对路径可规避某些 Windows netCDF-C 版本的中文绝对路径问题。
    config_path = Path(options.get("config", "config/data_config.json"))
    data_dir = Path(options.get("data_dir", "HYdata"))
    data_source = str(options.get("data_source", "EnvReanalysis"))
    output_dir = Path(options.get("output_dir", "mesoscale_eddy_output"))
    bbox = tuple(map(float, options.get("bbox", DEFAULT_BBOX)))
    max_horizontal_points = int(options.get("max_horizontal_points", 250_000))
    smooth_km = float(options.get("smooth_km", 20.0))
    background_km = float(options.get("background_km", 250.0))
    min_amplitude_m = float(options.get("min_amplitude_m", 0.02))
    min_radius_km = float(options.get("min_radius_km", 20.0))
    max_radius_km = float(options.get("max_radius_km", 250.0))
    detection_percentile = float(options.get("detection_percentile", 82.0))
    minimum_circularity = float(options.get("minimum_circularity", 0.05))
    require_negative_ow = bool(options.get("require_negative_ow", False))
    max_speed_km_day = float(options.get("max_speed_km_day", 180.0))
    max_gap_hours = float(options.get("max_gap_hours", 6.0))

    if not 0.0 < min_amplitude_m:
        raise ValueError("min_amplitude_m 必须大于 0")
    if not 0.0 < min_radius_km < max_radius_km:
        raise ValueError("必须满足 0 < min_radius_km < max_radius_km")
    if not 50.0 <= detection_percentile < 100.0:
        raise ValueError("detection_percentile 必须在 [50, 100) 范围")
    output_dir.mkdir(parents=True, exist_ok=True)

    records = discover_records(source, config_path, data_dir, data_source)
    data = load_data(records, bbox, max_horizontal_points)
    fields = calculate_fields(data, smooth_km, background_km)
    observations = detect_eddies(
        data, fields, min_amplitude_m, min_radius_km, max_radius_km,
        detection_percentile, minimum_circularity, require_negative_ow,
    )
    tracks = link_tracks(observations, max_speed_km_day, max_gap_hours)

    spatial_path = output_dir / "mesoscale_eddy_spatial_distribution.png"
    intensity_path = output_dir / "mesoscale_eddy_intensity_distribution.png"
    track_plot_path = output_dir / "mesoscale_eddy_tracks_timeseries.png"
    seasonal_path = output_dir / "mesoscale_eddy_seasonal_statistics.png"
    observation_path = output_dir / "mesoscale_eddy_observations.csv"
    track_path = output_dir / "mesoscale_eddy_tracks.csv"
    fields_path = output_dir / "mesoscale_eddy_fields.npz"
    summary_path = output_dir / "mesoscale_eddy_summary.json"

    selected_map_time = plot_spatial_distribution(data, fields, observations, spatial_path)
    plot_intensity_distribution(data, fields, intensity_path)
    plot_tracks_timeseries(data, observations, tracks, track_plot_path)
    seasonal_stats = plot_seasonal_statistics(data, observations, seasonal_path)
    public_observations = [_public_observation(item) for item in observations]
    _write_csv(observation_path, public_observations)
    _write_csv(track_path, tracks)
    np.savez_compressed(
        fields_path,
        longitude=data.longitude,
        latitude=data.latitude,
        times=np.asarray([time.isoformat() for time in data.times]),
        sla_proxy_m=fields.sla_proxy.astype(np.float32),
        mean_eke_proxy_m2_s2=_safe_nanmean(fields.eke_proxy, axis=0).astype(np.float32),
        mean_relative_vorticity_s1=_safe_nanmean(fields.relative_vorticity, axis=0).astype(np.float32),
        occurrence_count=fields.occurrence_count,
    )

    duration_hours = (
        (data.times[-1] - data.times[0]).total_seconds() / 3600.0 if len(data.times) > 1 else 0.0
    )
    reliable_tracks = [track for track in tracks if track["observation_count"] >= 2]
    summary: dict[str, Any] = {
        "module": "HYCOM mesoscale eddy analysis",
        "status": "prototype_short_series" if duration_hours < 24.0 * 90.0 else "long_series_analysis",
        "method": {
            "detection": "spatial high-pass SSH anomaly connected closed regions",
            "validation": "surface-current vorticity and Okubo-Weiss diagnostics",
            "tracking": "polarity-constrained Hungarian nearest-feature association",
            "eke": "spatial-background velocity anomaly proxy for short series",
        },
        "study_area_bbox": list(bbox),
        "grid_shape_yx": [len(data.latitude), len(data.longitude)],
        "time": {
            "start": data.times[0],
            "end": data.times[-1],
            "duration_hours": duration_hours,
            "ssh_frame_count": len(data.times),
            "current_frame_count": len(data.current_times),
        },
        "parameters": {
            "smooth_km": smooth_km,
            "background_km": background_km,
            "min_amplitude_m": min_amplitude_m,
            "min_radius_km": min_radius_km,
            "max_radius_km": max_radius_km,
            "detection_percentile": detection_percentile,
            "minimum_circularity": minimum_circularity,
            "require_negative_ow": require_negative_ow,
            "max_speed_km_day": max_speed_km_day,
            "max_gap_hours": max_gap_hours,
        },
        "results": {
            "eddy_observation_count": len(observations),
            "track_count": len(tracks),
            "multi_observation_track_count": len(reliable_tracks),
            "cyclonic_observation_count": sum(item["polarity"] == "cyclonic" for item in observations),
            "anticyclonic_observation_count": sum(item["polarity"] == "anticyclonic" for item in observations),
            "selected_spatial_map_time": selected_map_time,
            "seasonal_statistics": seasonal_stats,
        },
        "limitations": [
            "现有时序不足以判定完整生命周期，所有轨迹 is_complete_lifecycle 均为 false。",
            "SLA 和 EKE 使用空间大尺度背景；长时序接入后应替换为月/季节气候态。",
            "季节图仅对已有季节输出结果，缺测季节不伪造数据。",
            "本结果尚未与卫星高度计或实测浮标进行外部验证。",
        ],
        "source_files": data.source_files,
        "outputs": {
            "spatial_distribution": str(spatial_path),
            "intensity_distribution": str(intensity_path),
            "tracks_timeseries": str(track_plot_path),
            "seasonal_statistics": str(seasonal_path),
            "observations_csv": str(observation_path),
            "tracks_csv": str(track_path),
            "fields_npz": str(fields_path),
            "summary_json": str(summary_path),
        },
    }
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, default=_json_default)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HYCOM 中尺度涡识别、跟踪、统计与制图")
    parser.add_argument("--source", choices=("auto", "catalog", "directory"), default="auto")
    parser.add_argument("--config", default="config/data_config.json")
    parser.add_argument("--data-dir", default="HYdata")
    parser.add_argument("--data-source", default="EnvReanalysis")
    parser.add_argument("--output-dir", default="mesoscale_eddy_output")
    parser.add_argument("--bbox", nargs=4, type=float, metavar=("WEST", "SOUTH", "EAST", "NORTH"), default=DEFAULT_BBOX)
    parser.add_argument("--max-horizontal-points", type=int, default=250_000)
    parser.add_argument("--smooth-km", type=float, default=20.0)
    parser.add_argument("--background-km", type=float, default=250.0)
    parser.add_argument("--min-amplitude-m", type=float, default=0.02)
    parser.add_argument("--min-radius-km", type=float, default=20.0)
    parser.add_argument("--max-radius-km", type=float, default=250.0)
    parser.add_argument("--detection-percentile", type=float, default=82.0)
    parser.add_argument("--minimum-circularity", type=float, default=0.05)
    parser.add_argument("--require-negative-ow", action="store_true")
    parser.add_argument("--max-speed-km-day", type=float, default=180.0)
    parser.add_argument("--max-gap-hours", type=float, default=6.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = vars(_build_parser().parse_args(argv))
    summary = analyse_mesoscale_eddies(args)
    print(json.dumps({
        "status": summary["status"],
        "results": summary["results"],
        "outputs": summary["outputs"],
    }, ensure_ascii=False, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

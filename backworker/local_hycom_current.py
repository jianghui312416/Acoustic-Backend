"""读取本机 HYCOM GLBy0.08 表层海流 NetCDF，输出与 ERA5 风场同格式的 JSON 网格。

数据文件形如：
    D:/JD/HYdata/US058GCOM-OPSnce.espc-d-031-hycom_fcst_glby008_2025010212_t0000_u3z.nc
    D:/JD/HYdata/US058GCOM-OPSnce.espc-d-031-hycom_fcst_glby008_2025010212_t0000_v3z.nc

文件为 NetCDF3 classic，变量 water_u / water_v 维度 (time, depth, lat, lon)，
经度 0~360、纬度 -80~90、depth[0]=0 m。脚本只取表层，按目标分辨率降采样，
并把经度整理成 -180~180（补 180° 接缝列），供风场粒子引擎直接复用。
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import os
import re
import sys
from datetime import timedelta, timezone

import numpy as np

try:
    import netCDF4
except ImportError:  # pragma: no cover - 运行环境缺少依赖时给出明确错误
    netCDF4 = None

DEFAULT_DIR = r"D:\JD\HYdata"
U_PATTERN = "*_u3z.nc"
FILE_RE = re.compile(r"hycom_fcst_glby008_(\d{10})_([Mt])(\d{4})_u3z\.nc$", re.IGNORECASE)
NATIVE_LAT_STEP = 0.04
NATIVE_LON_STEP = 0.08


def _iso(moment: datetime.datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time_from_name(path: str) -> datetime.datetime | None:
    match = FILE_RE.search(os.path.basename(path))
    if not match:
        return None
    try:
        moment = datetime.datetime.strptime(match.group(1), "%Y%m%d%H")
    except ValueError:
        return None
    if match.group(2).lower() == "t":
        try:
            moment += timedelta(hours=int(match.group(3)))
        except ValueError:
            return None
    return moment.replace(tzinfo=timezone.utc)


def _dataset_time(path: str) -> datetime.datetime | None:
    if netCDF4 is None:
        return None
    try:
        with netCDF4.Dataset(path, "r") as handle:
            variable = handle.variables.get("time")
            if variable is None:
                return None
            raw = np.asarray(variable[:]).reshape(-1)
            if raw.size == 0:
                return None
            units = getattr(variable, "units", "hours since 2000-01-01 00:00:00")
            calendar = getattr(variable, "calendar", "standard")
            moment = netCDF4.num2date(raw[0], units, calendar=calendar)
            return datetime.datetime(
                moment.year, moment.month, moment.day,
                moment.hour, moment.minute, moment.second, tzinfo=timezone.utc,
            )
    except Exception:  # noqa: BLE001 - 时间只是辅助信息
        return None


def discover_pairs(directory: str) -> list[tuple[datetime.datetime, str, str]]:
    """返回 (valid_time, u_path, v_path)，同一时次优先使用逐时 t 文件。"""
    records: dict[datetime.datetime, tuple[int, str, str]] = {}
    for u_path in sorted(glob.glob(os.path.join(directory, U_PATTERN))):
        stem = u_path[: -len("_u3z.nc")]
        v_path = stem + "_v3z.nc"
        if not os.path.exists(v_path):
            continue
        moment = _parse_time_from_name(u_path) or _dataset_time(u_path)
        if moment is None:
            print(f"[hycom-current] 跳过无法解析时次的文件 {u_path}", file=sys.stderr)
            continue
        # t 文件（逐时）优先于 M 文件（月平均）。
        priority = 1 if re.search(r"_t\d{4}_u3z", u_path, re.IGNORECASE) else 0
        previous = records.get(moment)
        if previous is None or priority >= previous[0]:
            records[moment] = (priority, u_path, v_path)
    return sorted(((moment, u, v) for moment, (_p, u, v) in records.items()), key=lambda item: item[0])


def pick_pair(records, requested: str | None):
    if not records:
        raise FileNotFoundError(f"目录中没有成对的 {U_PATTERN} / *_v3z.nc 文件")
    if not requested:
        return records[-1]
    text = str(requested).strip()
    if not text:
        return records[-1]
    try:
        target = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"无法解析 HYCOM 时次 {requested!r}") from exc
    if target.tzinfo is None:
        target = target.replace(tzinfo=timezone.utc)
    target = target.astimezone(timezone.utc)
    return min(records, key=lambda item: abs((item[0] - target).total_seconds()))


def _axis_indices(values: np.ndarray, low: float, high: float, stride: int) -> np.ndarray:
    mask = (values >= low) & (values <= high)
    indices = np.nonzero(mask)[0]
    if indices.size == 0:
        center = (float(low) + float(high)) * 0.5
        indices = np.array([int(np.argmin(np.abs(values - center)))])
    selected = indices[:: max(1, int(stride))]
    if selected[-1] != indices[-1]:
        selected = np.append(selected, indices[-1])
    if selected.size < 2:
        start = int(selected[0])
        stop = min(len(values) - 1, start + 1)
        selected = np.array([start, stop])
    return selected.astype(np.int64)


def _surface(dataset, name: str) -> np.ndarray:
    variable = dataset.variables[name]
    depth = np.asarray(dataset.variables["depth"][:], dtype=np.float64)
    depth_index = int(np.argmin(np.abs(depth)))
    if variable.ndim == 4:
        values = variable[0, depth_index]
    elif variable.ndim == 3:
        values = variable[depth_index]
    else:
        values = variable
    if isinstance(values, np.ma.MaskedArray):
        values = np.ma.filled(values, np.nan)
    return np.asarray(values, dtype=np.float32)


def _speed_range(u: np.ndarray, v: np.ndarray) -> list[float]:
    speed = np.hypot(u, v)
    valid = speed[np.isfinite(speed) & (speed > 0)]
    if valid.size == 0:
        return [0.0, 1.0]
    return [round(float(np.min(valid)), 3), round(float(np.max(valid)), 3)]


def build_grid(u_path: str, v_path: str, resolution: float, bbox=None) -> dict:
    if netCDF4 is None:
        raise RuntimeError("读取 HYCOM 海流需要 netCDF4：请先 pip install netCDF4 numpy")
    with netCDF4.Dataset(u_path, "r") as u_ds, netCDF4.Dataset(v_path, "r") as v_ds:
        try:
            latitudes = np.asarray(u_ds.variables["lat"][:], dtype=np.float64)
            longitudes = np.asarray(u_ds.variables["lon"][:], dtype=np.float64)
            depths = np.asarray(u_ds.variables["depth"][:], dtype=np.float64)
            u_surface = _surface(u_ds, "water_u")
            v_surface = _surface(v_ds, "water_v")
            valid_time = _dataset_time(u_path)
        except KeyError as exc:
            raise ValueError(f"HYCOM 文件缺少 water_u/water_v/lat/lon/depth：{u_path}") from exc
    if u_surface.shape != v_surface.shape or u_surface.ndim != 2:
        raise ValueError(f"HYCOM 海流维度不正确：{u_surface.shape} / {v_surface.shape}")
    if u_surface.shape != (latitudes.size, longitudes.size):
        raise ValueError("HYCOM 海流维度与经纬度轴不一致")

    # 0~360 → -180~180，并补一列 180°，与 ERA5 风场接缝处理一致。
    normalized = ((longitudes + 180.0) % 360.0) - 180.0
    order = np.argsort(normalized, kind="stable")
    normalized = normalized[order]
    u_surface = u_surface[:, order]
    v_surface = v_surface[:, order]
    normalized[0] = -180.0
    normalized = np.append(normalized, 180.0)
    u_surface = np.concatenate([u_surface, u_surface[:, :1]], axis=1)
    v_surface = np.concatenate([v_surface, v_surface[:, :1]], axis=1)

    lat_step = float(np.median(np.diff(latitudes))) if latitudes.size > 1 else NATIVE_LAT_STEP
    lon_step = NATIVE_LON_STEP
    try:
        resolution = max(0.25, min(2.0, float(resolution)))
    except (TypeError, ValueError):
        resolution = 2.0
    lat_stride = max(1, int(round(resolution / lat_step)))
    lon_stride = max(1, int(round(resolution / lon_step)))

    regional = bbox is not None and (float(bbox[2]) - float(bbox[0])) < 350.0
    if regional:
        west, south, east, north = (float(item) for item in bbox)
        west = max(-180.0, min(180.0, west))
        east = max(-180.0, min(180.0, east))
        south = max(-90.0, min(90.0, south))
        north = max(-90.0, min(90.0, north))
        if east <= west:
            raise ValueError("区域经度必须满足 west < east")
        lat_indices = _axis_indices(latitudes, south, north, lat_stride)
        lon_indices = _axis_indices(normalized, west, east, lon_stride)
        u = u_surface[np.ix_(lat_indices, lon_indices)]
        v = v_surface[np.ix_(lat_indices, lon_indices)]
        bounds = {
            "west": float(normalized[lon_indices[0]]),
            "east": float(normalized[lon_indices[-1]]),
            "south": float(latitudes[lat_indices[0]]),
            "north": float(latitudes[lat_indices[-1]]),
        }
    else:
        lat_indices = np.arange(0, latitudes.size, lat_stride, dtype=np.int64)
        if lat_indices[-1] != latitudes.size - 1:
            lat_indices = np.append(lat_indices, latitudes.size - 1)
        lon_indices = np.arange(0, normalized.size, lon_stride, dtype=np.int64)
        if lon_indices[-1] != normalized.size - 1:
            lon_indices = np.append(lon_indices, normalized.size - 1)
        u = u_surface[np.ix_(lat_indices, lon_indices)]
        v = v_surface[np.ix_(lat_indices, lon_indices)]
        bounds = {"west": -180.0, "south": float(latitudes[lat_indices[0]]),
                  "east": 180.0, "north": float(latitudes[lat_indices[-1]])}

    u = np.round(np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64), 3)
    v = np.round(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64), 3)
    speed_range = _speed_range(u, v)

    try:
        resolution_deg = round(float(np.median(np.diff(normalized[lon_indices]))), 3)
    except (ValueError, IndexError):
        resolution_deg = round(0.08 * lon_stride, 3)

    return {
        "source": "HYCOM GLBy0.08 表层 (0 m)",
        "kind": "current",
        "demo": False,
        "width": int(u.shape[1]),
        "height": int(u.shape[0]),
        "bounds": bounds,
        "u": u.ravel().tolist(),
        "v": v.ravel().tolist(),
        "speedRange": speed_range,
        "uRange": [round(float(np.min(u)), 3), round(float(np.max(u)), 3)],
        "vRange": [round(float(np.min(v)), 3), round(float(np.max(v)), 3)],
        "resolutionDeg": resolution_deg,
        "regional": regional,
        "depthM": float(depths[0]) if depths.size else 0.0,
        "units": "m/s",
        "validTime": _iso(valid_time) if valid_time else None,
        "file": os.path.basename(u_path),
    }


def build_payload(directory: str, requested: str | None, resolution: float, bbox=None) -> dict:
    records = discover_pairs(directory)
    moment, u_path, v_path = pick_pair(records, requested)
    grid = build_grid(u_path, v_path, resolution, bbox)
    if not grid.get("validTime"):
        grid["validTime"] = _iso(moment)
    grid["availableTimes"] = [_iso(item[0]) for item in records]
    grid["fetchedAt"] = _iso(datetime.datetime.now(timezone.utc))
    return grid


def _parse_bbox(value: str):
    text = str(value or "").strip()
    if not text:
        return None
    parts = [float(item) for item in text.split(",")]
    if len(parts) != 4 or not all(math.isfinite(item) for item in parts):
        raise ValueError("bbox 必须是 west,south,east,north")
    return tuple(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Read local HYCOM surface current grid")
    parser.add_argument("--dir", default=os.environ.get("HYCOM_CURRENT_DIR", DEFAULT_DIR))
    parser.add_argument("--time", default="")
    parser.add_argument("--resolution", type=float, default=2.0)
    parser.add_argument("--bbox", default="", help="west,south,east,north")
    args = parser.parse_args()

    try:
        payload = build_payload(
            args.dir,
            args.time,
            args.resolution,
            _parse_bbox(args.bbox),
        )
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
        return 0
    except Exception as error:  # noqa: BLE001 - CLI 边界
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps({"error": f"{type(error).__name__}: {error}"}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

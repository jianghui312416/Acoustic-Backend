"""本机 GEBCO / ERA5 / HYCOM 数据读取器。

供 FastAPI 的公开只读接口使用：
- /api/gebco
- /api/era5/wind
- /api/hycom/current

读取逻辑与前端 scripts/serve_dist.py、scripts/hycom_current_server.py 保持一致，
但放在后端后可以复用统一的缓存、线程池和端口。
"""

from __future__ import annotations

import datetime
import glob
import os
import re
import threading

import numpy as np

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None

from backworker import local_hycom_current

DEFAULT_DIR = (
    os.environ.get("HYDATA_DIR")
    or os.environ.get("ERA5_WIND_DIR")
    or r"D:\JD\HYdata"
)
GEBCO_NC_PATH = os.environ.get("GEBCO_NC_PATH") or os.path.join(
    DEFAULT_DIR, "GEBCO_2026_sub_ice.nc"
)
ERA5_DIR = os.environ.get("ERA5_WIND_DIR") or DEFAULT_DIR
HYCOM_DIR = os.environ.get("HYCOM_CURRENT_DIR") or DEFAULT_DIR


# ── GEBCO ──────────────────────────────────────────────────────────────────
def _axis_window(axis, minimum, maximum, requested):
    first = int(np.searchsorted(axis, minimum, side="right")) - 1
    last = int(np.searchsorted(axis, maximum, side="left"))
    first = max(0, min(len(axis) - 1, first))
    last = max(first, min(len(axis) - 1, last))
    count = max(2, min(512, int(requested)))
    stride = max(1, int(np.ceil((last - first) / (count - 1))))
    start = max(0, last - stride * (count - 1))
    return slice(start, last + 1, stride), count, last


def _read_window(elevation, lat, lon, lat_window, lon_window, last_lat, last_lon):
    lat_base = np.arange(lat_window.start, lat_window.stop, lat_window.step, dtype=np.int64)
    lon_base = np.arange(lon_window.start, lon_window.stop, lon_window.step, dtype=np.int64)
    values = np.asarray(elevation[lat_window, lon_window], dtype=np.float32)
    src_lat = np.asarray(lat[lat_base], dtype=np.float64)
    src_lon = np.asarray(lon[lon_base], dtype=np.float64)
    if lon_base[-1] != last_lon:
        extra = np.asarray(elevation[lat_window, last_lon], dtype=np.float32)
        values = np.concatenate([values, extra.reshape(-1, 1)], axis=1)
        src_lon = np.append(src_lon, float(lon[last_lon]))
    if lat_base[-1] != last_lat:
        extra = np.asarray(elevation[last_lat, lon_base], dtype=np.float32)
        if lon_base[-1] != last_lon:
            extra = np.append(extra, float(elevation[last_lat, last_lon]))
        values = np.concatenate([values, extra.reshape(1, -1)], axis=0)
        src_lat = np.append(src_lat, float(lat[last_lat]))
    return values, src_lat, src_lon


class GebcoReader:
    def __init__(self, path):
        if h5py is None:
            raise RuntimeError("读取 GEBCO 需要 h5py：pip install h5py numpy")
        self.path = path
        self.dataset = h5py.File(path, "r")
        self.lon = self.dataset["lon"][:]
        self.lat = self.dataset["lat"][:]
        self.elevation = self.dataset["elevation"]
        self.fill_value = self.elevation.fillvalue
        self.lock = threading.Lock()

    def subset(self, west, east, south, north, resolution):
        lat_window, count, last_lat = _axis_window(self.lat, south, north, resolution)
        lon_window, _, last_lon = _axis_window(self.lon, west, east, resolution)
        with self.lock:
            values, src_lat, src_lon = _read_window(
                self.elevation, self.lat, self.lon,
                lat_window, lon_window, last_lat, last_lon,
            )
        values = values.astype(np.float64, copy=False)
        if self.fill_value is not None:
            values[values == float(self.fill_value)] = np.nan

        target_lat = np.linspace(south, north, count)
        target_lon = np.linspace(west, east, count)
        along_lon = np.empty((src_lat.size, count), dtype=np.float64)
        for row in range(src_lat.size):
            along_lon[row] = np.interp(target_lon, src_lon, values[row])
        result = np.empty((count, count), dtype=np.float64)
        for col in range(count):
            result[:, col] = np.interp(target_lat, src_lat, along_lon[:, col])
        rows = result[::-1]
        serialized = [
            None if not np.isfinite(value) else float(value)
            for value in rows.ravel()
        ]
        return {
            "width": int(count),
            "height": int(count),
            "values": serialized,
            "bounds": {"west": float(west), "east": float(east),
                       "south": float(south), "north": float(north)},
            "source": os.path.basename(self.path),
        }


_gebco = None
_gebco_lock = threading.Lock()


def gebco_payload(west, east, south, north, resolution):
    global _gebco
    with _gebco_lock:
        if _gebco is None:
            _gebco = GebcoReader(GEBCO_NC_PATH)
    return _gebco.subset(west, east, south, north, resolution)


# ── ERA5 ───────────────────────────────────────────────────────────────────
ERA5_FILE_PATTERN = "ERA5-10m-*_ws.nc"
ERA5_FILE_RE = re.compile(r"ERA5-10m-(\d{8})_(\d{2})_0000_ws\.nc$")


def _era5_axis_indices(values, low, high, stride):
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
        selected = np.array([start, min(len(values) - 1, start + 1)])
    return selected.astype(np.int64)


def _era5_file_time(path):
    match = ERA5_FILE_RE.search(os.path.basename(path))
    if match:
        return datetime.datetime.strptime(
            match.group(1) + match.group(2), "%Y%m%d%H"
        ).replace(tzinfo=datetime.timezone.utc)
    with h5py.File(path, "r") as handle:
        seconds = float(np.asarray(handle["valid_time"][()]).reshape(-1)[0])
    return datetime.datetime.fromtimestamp(seconds, tz=datetime.timezone.utc)


def era5_payload(requested, resolution, bbox=None):
    if h5py is None:
        raise RuntimeError("读取 ERA5 需要 h5py：pip install h5py numpy")
    paths = sorted(glob.glob(os.path.join(ERA5_DIR, ERA5_FILE_PATTERN)))
    if not paths:
        raise FileNotFoundError(f"{ERA5_DIR} 中没有 {ERA5_FILE_PATTERN} 文件")
    records = []
    for path in paths:
        try:
            records.append((_era5_file_time(path), path))
        except Exception as error:  # noqa: BLE001
            print(f"[local-fields] 跳过无法读取的 ERA5 文件 {path}: {error}", flush=True)
    if not records:
        raise FileNotFoundError("没有可用的 ERA5 风场文件")
    records.sort(key=lambda item: item[0])

    if requested:
        text = str(requested).strip()
        if text:
            try:
                target = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError as error:
                raise ValueError(f"无法解析 ERA5 时次 {requested!r}") from error
            if target.tzinfo is None:
                target = target.replace(tzinfo=datetime.timezone.utc)
            target = target.astimezone(datetime.timezone.utc)
            moment, path = min(records, key=lambda item: abs((item[0] - target).total_seconds()))
        else:
            moment, path = records[-1]
    else:
        moment, path = records[-1]

    try:
        resolution = max(0.25, min(2.0, float(resolution)))
    except (TypeError, ValueError):
        resolution = 2.0
    stride = max(1, min(40, int(round(resolution / 0.25))))
    with h5py.File(path, "r") as handle:
        u_full = np.asarray(handle["u10"][0], dtype=np.float64)
        v_full = np.asarray(handle["v10"][0], dtype=np.float64)
        latitudes = np.asarray(handle["latitude"][:], dtype=np.float64)
        longitudes = np.asarray(handle["longitude"][:], dtype=np.float64)
    if u_full.shape != v_full.shape or u_full.ndim != 2:
        raise ValueError(f"ERA5 风场维度不正确：{u_full.shape} / {v_full.shape}")
    if u_full.shape != (latitudes.size, longitudes.size):
        raise ValueError("ERA5 风场维度与经纬度轴不一致")

    regional = bbox is not None and (float(bbox[2]) - float(bbox[0])) < 350.0
    if regional:
        west, south, east, north = (float(item) for item in bbox)
        west = max(-180.0, min(180.0, west))
        east = max(-180.0, min(180.0, east))
        south = max(-90.0, min(90.0, south))
        north = max(-90.0, min(90.0, north))
        if east <= west:
            raise ValueError("区域经度必须满足 west < east")
        lat_indices = _era5_axis_indices(latitudes, south, north, stride)
        lon_indices = _era5_axis_indices(longitudes, west, east, stride)
        u = u_full[np.ix_(lat_indices, lon_indices)]
        v = v_full[np.ix_(lat_indices, lon_indices)]
        bounds = {
            "west": float(longitudes[lon_indices[0]]),
            "east": float(longitudes[lon_indices[-1]]),
            "south": float(min(latitudes[lat_indices[0]], latitudes[lat_indices[-1]])),
            "north": float(max(latitudes[lat_indices[0]], latitudes[lat_indices[-1]])),
        }
    else:
        u = u_full[::stride, ::stride]
        v = v_full[::stride, ::stride]
        bounds = {"west": -180.0, "south": -90.0, "east": 180.0, "north": 90.0}

    u = u[::-1]
    v = v[::-1]
    if not regional:
        u = np.concatenate([u, u[:, :1]], axis=1)
        v = np.concatenate([v, v[:, :1]], axis=1)
    u = np.round(np.nan_to_num(u, nan=0.0, posinf=0.0, neginf=0.0), 2)
    v = np.round(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0), 2)
    speed = np.hypot(u, v)
    valid = speed[np.isfinite(speed) & (speed > 0)]
    speed_range = (
        [round(float(np.min(valid)), 2), round(float(np.max(valid)), 2)]
        if valid.size else [0.0, 1.0]
    )
    return {
        "source": "ERA5 0.25° (10 m)",
        "demo": False,
        "validTime": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "availableTimes": [item[0].strftime("%Y-%m-%dT%H:%M:%SZ") for item in records],
        "file": os.path.basename(path),
        "width": int(u.shape[1]),
        "height": int(u.shape[0]),
        "bounds": bounds,
        "regional": regional,
        "u": u.ravel().tolist(),
        "v": v.ravel().tolist(),
        "speedRange": speed_range,
        "uRange": [round(float(np.min(u)), 2), round(float(np.max(u)), 2)],
        "vRange": [round(float(np.min(v)), 2), round(float(np.max(v)), 2)],
        "resolutionDeg": int(round(0.25 * stride * 100)) / 100,
        "units": "m/s",
        "fetchedAt": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


# ── HYCOM ──────────────────────────────────────────────────────────────────
def hycom_payload(requested, resolution, bbox=None):
    return local_hycom_current.build_payload(HYCOM_DIR, requested, resolution, bbox)

# -*- coding: utf-8 -*-
"""
几何与网格工具

集中处理经纬度网格的分辨率推断、像素物理尺寸/面积与球面距离，
供识别与追踪模块复用。仅依赖 numpy。
"""

import numpy as np
from scipy.ndimage import binary_erosion

_STRUCT8 = np.ones((3, 3), dtype=int)


def to_2d_coords(lon, lat, shape):
    """把一维经纬度向量扩展为与数据场同形状的二维坐标网格。

    返回 (lon2d, lat2d)；若输入已是二维则原样返回（仅校验形状）。
    约定数据场形状为 (n_lat, n_lon)，即行对应纬度、列对应经度。
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    h, w = shape

    if lon.ndim == 1 and lat.ndim == 1:
        lon2d, lat2d = np.meshgrid(lon, lat)
        return lon2d, lat2d
    if lon.shape == shape and lat.shape == shape:
        return lon, lat
    raise ValueError("经纬度坐标形状无法与数据场 %s 对齐" % (shape,))


def infer_resolution(lon, lat):
    """从规则网格推断 (经度分辨率, 纬度分辨率)，单位度。"""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    lon_1d = lon.ravel() if lon.ndim == 2 else lon
    lat_1d = lat.ravel() if lat.ndim == 2 else lat

    dlon = np.abs(np.diff(lon_1d))
    dlat = np.abs(np.diff(lat_1d))
    dlon = dlon[np.isfinite(dlon)]
    dlat = dlat[np.isfinite(dlat)]
    if dlon.size == 0 or dlat.size == 0:
        raise ValueError("坐标点数不足，无法推断网格分辨率")
    res_lon = float(np.median(dlon))
    res_lat = float(np.median(dlat))
    if res_lon <= 0 or res_lat <= 0:
        raise ValueError("网格分辨率必须为正，当前 dlon=%r dlat=%r"
                         % (res_lon, res_lat))
    return res_lon, res_lat


def pixel_area_km2(lon2d, lat2d, earth_radius_km):
    """计算每个像素的物理面积（km²）。

    规则网格下像素经向宽度随纬度变化：
        dx = R * cos(lat) * dlon（弧度）
        dy = R * dlat（弧度）
    返回与坐标网格同形状的面积数组。
    """
    n_lat, n_lon = lon2d.shape
    dlon_deg = float(np.median(np.abs(np.diff(lon2d[0, :]))))
    dlat_deg = float(np.median(np.abs(np.diff(lat2d[:, 0]))))
    dlon = np.deg2rad(dlon_deg)
    dlat = np.deg2rad(dlat_deg)

    lat_rad = np.deg2rad(lat2d)
    dx = earth_radius_km * np.cos(lat_rad) * dlon
    dy = earth_radius_km * dlat
    return dx * dy


def haversine_km(lon1, lat1, lon2, lat2, earth_radius_km):
    """单点球面距离（km），支持标量或同形状数组广播。"""
    lon1 = np.deg2rad(np.asarray(lon1, dtype=float))
    lat1 = np.deg2rad(np.asarray(lat1, dtype=float))
    lon2 = np.deg2rad(np.asarray(lon2, dtype=float))
    lat2 = np.deg2rad(np.asarray(lat2, dtype=float))

    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + \
        np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(a))


def equivalent_radius_km(area_km2):
    """由连通域物理面积反算等效圆半径 R = sqrt(A / pi)。"""
    return float(np.sqrt(max(area_km2, 0.0) / np.pi))


def core_mask(r0, c0, shape, half):
    """以 (r0,c0) 为中心的 (2half+1) 方形窗口（自动裁剪到边界）。"""
    h, w = shape
    rmin, rmax = max(0, r0 - half), min(h, r0 + half + 1)
    cmin, cmax = max(0, c0 - half), min(w, c0 + half + 1)
    mask = np.zeros(shape, dtype=bool)
    mask[rmin:rmax, cmin:cmax] = True
    return mask


def fit_circle(region, x, y):
    """对区域边界点做最小二乘圆拟合（Kasa 法）。

    参数
    ----
    region : 2-D bool 区域掩码
    x, y : 2-D 物理坐标（米），与 region 同形状

    返回
    ----
    dict（fit_radius_m、shape_error、n_boundary）；边界点不足 3、拟合奇异
    或结果非有限时返回 None，调用方据此跳过圆度输出（不影响主半径）。
    shape_error 为归一化径向 RMSE，越接近 0 越圆。
    """
    region = np.asarray(region, dtype=bool)
    interior = binary_erosion(region, structure=_STRUCT8)
    boundary = region & ~interior
    bx, by = np.asarray(x)[boundary], np.asarray(y)[boundary]
    if bx.size < 3:
        return None
    d = bx * bx + by * by
    design = np.column_stack([2.0 * bx, 2.0 * by, np.ones_like(bx)])
    try:
        sol, *_ = np.linalg.lstsq(design, d, rcond=None)
    except np.linalg.LinAlgError:
        return None
    a, b, c = sol
    r2 = c + a * a + b * b
    if not np.isfinite([a, b, c]).all() or r2 <= 0:
        return None
    r_fit = float(np.sqrt(r2))
    dist = np.sqrt((bx - a) ** 2 + (by - b) ** 2)
    shape_error = float(np.sqrt(np.mean((dist - r_fit) ** 2)) / r_fit)
    if not np.isfinite(shape_error):
        return None
    return {
        "fit_radius_m": r_fit,
        "shape_error": shape_error,
        "n_boundary": int(bx.size),
    }



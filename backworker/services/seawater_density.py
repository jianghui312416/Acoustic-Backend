"""由温度和盐度计算海水潜在密度的公共热力学工具。"""

from __future__ import annotations

import numpy as np


def _sigma0_eos80(temperature: np.ndarray, salinity: np.ndarray) -> np.ndarray:
    """使用 UNESCO EOS-80 计算位密异常，供未安装 GSW 时回退。"""
    t = np.asarray(temperature, dtype=np.float64)
    s = np.maximum(np.asarray(salinity, dtype=np.float64), 0.0)
    rho_w = (
        999.842594 + 6.793952e-2 * t - 9.095290e-3 * t**2
        + 1.001685e-4 * t**3 - 1.120083e-6 * t**4 + 6.536332e-9 * t**5
    )
    a = 0.824493 - 4.0899e-3 * t + 7.6438e-5 * t**2 - 8.2467e-7 * t**3 + 5.3875e-9 * t**4
    b = -5.72466e-3 + 1.0227e-4 * t - 1.6546e-6 * t**2
    return rho_w + a * s + b * s**1.5 + 4.8314e-4 * s**2 - 1000.0


def sigma0(
    temperature: np.ndarray,
    salinity: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
) -> np.ndarray:
    """计算海面二维场的位密异常 sigma0（kg/m³）。"""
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
        return _sigma0_eos80(temperature, salinity)


def sigma0_profiles(
    temperature: np.ndarray,
    salinity: np.ndarray,
    depth: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
) -> np.ndarray:
    """计算深度×查询点剖面的位密异常 sigma0（kg/m³）。"""
    temperature = np.asarray(temperature, dtype=np.float64)
    salinity = np.asarray(salinity, dtype=np.float64)
    depth = np.asarray(depth, dtype=np.float64).ravel()
    longitude = np.asarray(longitude, dtype=np.float64).ravel()
    latitude = np.asarray(latitude, dtype=np.float64).ravel()
    if temperature.shape != salinity.shape or temperature.ndim != 2:
        raise ValueError("温度和盐度剖面必须是形状一致的深度×查询点二维数组。")
    if temperature.shape != (depth.size, longitude.size) or longitude.size != latitude.size:
        raise ValueError("温盐剖面与深度、经纬度坐标数量不一致。")
    try:
        import gsw  # type: ignore

        depth_grid = np.broadcast_to(depth[:, None], temperature.shape)
        lon_grid = np.broadcast_to(longitude[None, :], temperature.shape)
        lat_grid = np.broadcast_to(latitude[None, :], temperature.shape)
        pressure = gsw.p_from_z(-depth_grid, lat_grid)
        absolute_salinity = gsw.SA_from_SP(salinity, pressure, lon_grid, lat_grid)
        conservative_temperature = gsw.CT_from_t(
            absolute_salinity, temperature, pressure
        )
        return np.asarray(gsw.sigma0(absolute_salinity, conservative_temperature))
    except ImportError:
        return _sigma0_eos80(temperature, salinity)


def potential_density_profiles(
    temperature: np.ndarray,
    salinity: np.ndarray,
    depth: np.ndarray,
    longitude: np.ndarray,
    latitude: np.ndarray,
) -> np.ndarray:
    """返回完整海水潜在密度（kg/m³），而非减去 1000 的位密异常。"""
    return 1000.0 + sigma0_profiles(
        temperature, salinity, depth, longitude, latitude
    )
